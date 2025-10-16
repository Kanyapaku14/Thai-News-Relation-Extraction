# -*- coding: utf-8 -*-
import os, json, math, random, argparse, sys, time, platform
from collections import Counter
from typing import Dict, List, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import datasets as hf_datasets
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments, DataCollatorWithPadding,
    EarlyStoppingCallback
)
import transformers

from torch.utils.data import WeightedRandomSampler, DataLoader
from sklearn.metrics import precision_recall_fscore_support, f1_score


# --------------------- Args ---------------------
def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True, type=str)
    p.add_argument("--stage1_ckpt", required=True, type=str, help="โฟลเดอร์เช็คพอยท์ที่ดีที่สุดจาก stage1 (ชี้ไปที่ checkpoint-XXXX)")
    p.add_argument("--out_dir", required=True, type=str)
    p.add_argument("--max_len", type=int, default=160)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--freeze_epochs", type=int, default=2, help="จำนวน epoch ช่วง freeze encoder")
    p.add_argument("--lr_head", type=float, default=1e-5)
    p.add_argument("--lr_enc", type=float, default=5e-6)
    p.add_argument("--seed", type=int, default=42)

    # NEW: specify file names under data_dir
    p.add_argument("--train_file", type=str, default="train_role.jsonl")
    p.add_argument("--valid_file", type=str, default="valid_role.jsonl")
    p.add_argument("--test_file",  type=str, default="test_role.jsonl")  
    p.add_argument("--rel2id_file", type=str, default="rel2id.json")

    # Imbalance controls
    p.add_argument("--use_focal", action="store_true")
    p.add_argument("--gamma", type=float, default=2.0)
    p.add_argument("--no_oversample", action="store_true", help="ปิด oversampling ของคลาสหายาก")
    p.add_argument("--no_class_weights", action="store_true", help="ปิด class weighting (ใช้ weight=1 ทุกคลาส)")

    # Regularization
    p.add_argument("--label_smoothing", type=float, default=0.0, help="0.0 = ปิด, เช่น 0.1 เพิ่อเบลอเลเบล")
    p.add_argument("--rdrop", action="store_true", help="เปิด R-Drop (ต้องเปิด dropout ของโมเดล)")
    p.add_argument("--kl_alpha", type=float, default=1.0, help="น้ำหนัก KL loss ของ R-Drop")

    p.add_argument("--eval_steps", type=int, default=None, help="ตั้งค่า eval เป็นราย steps; ถ้า None จะ eval ราย epoch")
    return p.parse_args()


# --------------------- Utils ---------------------
def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def read_jsonl(p: str) -> List[Dict[str, Any]]:
    rows = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            rows.append(json.loads(line))
    return rows

def load_rel2id(p: str) -> Dict[str, int]:
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def row_to_text(r: Dict[str, Any]) -> str:
    if "marked_text" in r and r["marked_text"]:
        return r["marked_text"]
    return r.get("text", "")

def get_base_model(model: AutoModelForSequenceClassification):
    for attr in ["base_model", "roberta", "bert", "xlm_roberta", "deberta", "deberta_v2", "electra", "albert"]:
        if hasattr(model, attr):
            return getattr(model, attr)
    if hasattr(model, "get_encoder"):
        return model.get_encoder()
    raise AttributeError("ไม่พบ encoder/base_model ในโมเดลนี้")

def get_classifier_head(model: AutoModelForSequenceClassification):
    for attr in ["classifier", "score", "pre_classifier", "classification_head"]:
        if hasattr(model, attr):
            return getattr(model, attr)
    return model

def build_class_weights(train_labels: List[int], num_labels: int, disable: bool) -> torch.Tensor:
    if disable:
        return torch.ones(num_labels, dtype=torch.float)
    from collections import Counter
    freq = Counter(train_labels)
    total = len(train_labels)
    weights = []
    for i in range(num_labels):
        w = total / (num_labels * (freq[i] if freq[i] > 0 else 1))
        w = min(w, 10.0)
        weights.append(w)
    return torch.tensor(weights, dtype=torch.float)

def compute_metrics_fn(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = (preds == labels).mean()
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    micro_f1 = f1_score(labels, preds, average="micro", zero_division=0)
    return {"accuracy": acc, "macro_p": macro_p, "macro_r": macro_r, "macro_f1": macro_f1, "micro_f1": micro_f1}

def softmax_np(x):
    x = x - x.max(axis=-1, keepdims=True)
    ex = np.exp(x)
    return ex / ex.sum(axis=-1, keepdims=True)

def scan_class_thresholds(logits: np.ndarray, y_true: np.ndarray, rel2id: Dict[str,int],
                          low: float=0.2, high: float=0.8, steps: int=25) -> Dict[str, float]:
    id2rel = {v:k for k,v in rel2id.items()}
    probs = softmax_np(logits)
    C = probs.shape[1]
    thresholds = {}
    grid = np.linspace(low, high, steps)
    from sklearn.metrics import precision_recall_fscore_support
    for c in range(C):
        best_t, best_f1 = 0.5, 0.0
        true_c = (y_true == c).astype(int)
        for t in grid:
            pred_c = (probs[:, c] >= t).astype(int)
            p, r, f1, _ = precision_recall_fscore_support(true_c, pred_c, average="binary", zero_division=0)
            if f1 > best_f1:
                best_f1, best_t = f1, t
        thresholds[id2rel[c]] = float(best_t)
    return thresholds

def save_json(p, obj):
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# --------------------- Loss helpers ---------------------
def label_smoothing_loss(logits, targets, smoothing: float, weight=None):
    if smoothing <= 0.0:
        ce = nn.CrossEntropyLoss(weight=weight)
        return ce(logits, targets)
    with torch.no_grad():
        n_classes = logits.size(-1)
        true_dist = torch.zeros_like(logits)
        true_dist.fill_(smoothing / (n_classes - 1))
        true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - smoothing)
    log_probs = F.log_softmax(logits, dim=-1)
    if weight is not None:
        w = weight.unsqueeze(0).to(logits.device)
        log_probs = log_probs * w
    loss = - (true_dist * log_probs).sum(dim=-1).mean()
    return loss

def focal_loss_fn(logits, targets, gamma=2.0, class_weights=None):
    log_probs = F.log_softmax(logits, dim=-1)
    probs = torch.exp(log_probs)
    modulating = (1 - probs) ** gamma
    focal_log = modulating * log_probs
    if class_weights is not None:
        w = class_weights.to(logits.device)
        focal_log = focal_log * w.unsqueeze(0)
    loss = F.nll_loss(focal_log, targets, reduction="mean")
    return loss

def kl_divergence_with_logits(p_logits, q_logits):
    p_logprob = F.log_softmax(p_logits, dim=-1)
    q_logprob = F.log_softmax(q_logits, dim=-1)
    p_prob = p_logprob.exp()
    q_prob = q_logprob.exp()
    kl1 = F.kl_div(p_logprob, q_prob, reduction='batchmean')
    kl2 = F.kl_div(q_logprob, p_prob, reduction='batchmean')
    return (kl1 + kl2) / 2.0


# --------------------- Trainer with custom loss ---------------------
class TrainerWithCustomLoss(Trainer):
    def __init__(self, *args, use_focal=False, gamma=2.0, class_weights=None,
                 label_smoothing=0.0, rdrop=False, kl_alpha=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_focal = use_focal
        self.gamma = gamma
        self.class_weights = class_weights
        self.label_smoothing = label_smoothing
        self.rdrop = rdrop
        self.kl_alpha = kl_alpha

    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        device = logits.device
        labels = labels.to(device)

        cw = None
        if self.class_weights is not None:
            cw = self.class_weights.to(device)

        if self.rdrop and model.training:
            outputs2 = model(**inputs)
            logits2 = outputs2.logits

            if self.use_focal:
                sup1 = focal_loss_fn(logits,  labels, gamma=self.gamma, class_weights=cw)
                sup2 = focal_loss_fn(logits2, labels, gamma=self.gamma, class_weights=cw)
            else:
                sup1 = label_smoothing_loss(logits,  labels, self.label_smoothing, cw)
                sup2 = label_smoothing_loss(logits2, labels, self.label_smoothing, cw)

            kl = kl_divergence_with_logits(logits, logits2)
            loss = 0.5 * (sup1 + sup2) + self.kl_alpha * kl
            merged = type(outputs)(logits=(logits + logits2) / 2, **{k: v for k, v in outputs.items() if k != "logits"})
            return (loss, merged) if return_outputs else loss

        if self.use_focal:
            loss = focal_loss_fn(logits, labels, gamma=self.gamma, class_weights=cw)
        else:
            loss = label_smoothing_loss(logits, labels, self.label_smoothing, cw)

        return (loss, outputs) if return_outputs else loss


# --------------------- Param groups ---------------------
def build_optimizer_groups(model, encoder_lr: float, head_lr: float):
    no_decay = ["bias", "LayerNorm.weight"]
    encoder = get_base_model(model)
    head = get_classifier_head(model)

    def pg(module, lr):
        decay, no_dec = [], []
        for n, p in module.named_parameters():
            if not p.requires_grad:
                continue
            if any(nd in n for nd in no_decay):
                no_dec.append(p)
            else:
                decay.append(p)
        return [
            {"params": decay, "lr": lr, "weight_decay": 0.01},
            {"params": no_dec, "lr": lr, "weight_decay": 0.0},
        ]

    groups = []
    groups += pg(encoder, encoder_lr)
    groups += pg(head, head_lr)
    return groups


# --------------------- Main ---------------------
def main():
    args = get_args()
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    # NEW: file paths (allow custom file names)
    train_p = os.path.join(args.data_dir, args.train_file)
    valid_p = os.path.join(args.data_dir, args.valid_file)
    test_p  = os.path.join(args.data_dir, args.test_file)
    rel2id_p = os.path.join(args.data_dir, args.rel2id_file)

    # load data
    rel2id = load_rel2id(rel2id_p)
    id2rel = {v:k for k,v in rel2id.items()}
    num_labels = len(rel2id)

    train_rows = read_jsonl(train_p)
    valid_rows = read_jsonl(valid_p)
    test_rows = read_jsonl(test_p) if os.path.exists(test_p) else []

    train_texts = [row_to_text(r) for r in train_rows]
    train_labels = [rel2id[r["relation"]] for r in train_rows]
    valid_texts = [row_to_text(r) for r in valid_rows]
    valid_labels = [rel2id[r["relation"]] for r in valid_rows]
    if test_rows:
        test_texts = [row_to_text(r) for r in test_rows]
        test_labels = [rel2id[r["relation"]] for r in test_rows]

    # tokenizer 
    BASE_MODEL = "airesearch/wangchanberta-base-att-spm-uncased"
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.stage1_ckpt, use_fast=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, use_fast=True)

    train_ds = Dataset.from_dict({"text": train_texts, "label": train_labels})
    valid_ds = Dataset.from_dict({"text": valid_texts, "label": valid_labels})
    if test_rows:
        test_ds = Dataset.from_dict({"text": test_texts, "label": test_labels})

    def tok(batch):
        out = tokenizer(batch["text"], max_length=args.max_len, truncation=True)
        out["labels"] = batch["label"]
        return out

    train_ds = train_ds.map(tok, batched=True, remove_columns=["text","label"])
    valid_ds = valid_ds.map(tok, batched=True, remove_columns=["text","label"])
    if test_rows:
        test_ds = test_ds.map(tok, batched=True, remove_columns=["text","label"])

    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    # class weights & sampler
    class_weights = build_class_weights(train_labels, num_labels, disable=args.no_class_weights)
    sample_weights = [class_weights[l].item() for l in train_labels]
    sampler = WeightedRandomSampler(weights=sample_weights,
                                    num_samples=len(sample_weights),
                                    replacement=True)
    use_sampler = not args.no_oversample

    try:
        rel2id_copy_path = os.path.join(args.out_dir, "rel2id.used.json")
        with open(rel2id_p, "r", encoding="utf-8") as src, open(rel2id_copy_path, "w", encoding="utf-8") as dst:
            dst.write(src.read())
    except Exception:
        rel2id_copy_path = None

    run_config = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "machine": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": hf_datasets.__version__,
            "cuda_available": torch.cuda.is_available(),
        },
        "paths": {
            "data_dir": args.data_dir,
            "train_file": os.path.basename(args.train_file),
            "valid_file": os.path.basename(args.valid_file),
            "test_file": os.path.basename(args.test_file) if os.path.exists(test_p) else None,
            "rel2id_file": os.path.basename(args.rel2id_file),
            "rel2id_used_copy": os.path.basename(rel2id_copy_path) if rel2id_copy_path else None,
            "stage1_ckpt": args.stage1_ckpt,
            "out_dir": args.out_dir,
        },
        "data_stats": {
            "train_size": len(train_rows),
            "valid_size": len(valid_rows),
            "test_size": len(test_rows) if test_rows else 0,
            "num_labels": len(rel2id),
            "labels": list(rel2id.keys()),
        },
        "args": {
            "max_len": args.max_len,
            "batch": args.batch,
            "epochs": args.epochs,
            "freeze_epochs": args.freeze_epochs,
            "lr_head": args.lr_head,
            "lr_enc": args.lr_enc,
            "seed": args.seed,
            "use_focal": args.use_focal,
            "gamma": args.gamma,
            "no_oversample": args.no_oversample,
            "no_class_weights": args.no_class_weights,
            "label_smoothing": args.label_smoothing,
            "rdrop": args.rdrop,
            "kl_alpha": args.kl_alpha,
            "eval_steps": args.eval_steps,
        },
        "phase": {}
    }
    save_json(os.path.join(args.out_dir, "config.json"), run_config)

    # model
    model = AutoModelForSequenceClassification.from_pretrained(
        args.stage1_ckpt,
        num_labels=num_labels
    )

    # freeze encoder first
    encoder = get_base_model(model)
    for p in encoder.parameters():
        p.requires_grad = False

    # --- Phase 1: Freeze encoder ---
    out_phase1 = os.path.join(args.out_dir, "phase1_freeze")
    os.makedirs(out_phase1, exist_ok=True)

    train_args1 = TrainingArguments(
        output_dir=out_phase1,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        learning_rate=args.lr_head,
        num_train_epochs=max(args.freeze_epochs, 1),
        evaluation_strategy="epoch" if args.eval_steps is None else "steps",
        eval_steps=args.eval_steps,
        save_strategy="epoch" if args.eval_steps is None else "steps",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        warmup_ratio=0.1,
        logging_steps=50,
        save_total_limit=2,
        report_to=[],
        dataloader_pin_memory=True,
        label_smoothing_factor=0.0,
        overwrite_output_dir=True,   
    )

    trainer1 = TrainerWithCustomLoss(
        model=model,
        args=train_args1,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=collator,
        compute_metrics=compute_metrics_fn,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        use_focal=args.use_focal,
        gamma=args.gamma,
        class_weights=class_weights if not args.no_class_weights else torch.ones_like(class_weights),
        label_smoothing=args.label_smoothing,
        rdrop=args.rdrop,
        kl_alpha=args.kl_alpha
    )

    opt_groups1 = build_optimizer_groups(model, encoder_lr=0.0, head_lr=args.lr_head)
    optimizer1 = torch.optim.AdamW(opt_groups1)
    trainer1.create_optimizer = lambda: None
    trainer1.optimizer = optimizer1

    def train_dl_phase1():
        return DataLoader(
            trainer1.train_dataset,
            batch_size=trainer1.args.train_batch_size,
            sampler=sampler if use_sampler else None,
            shuffle=False if use_sampler else True,
            collate_fn=trainer1.data_collator,
            drop_last=trainer1.args.dataloader_drop_last,
            num_workers=trainer1.args.dataloader_num_workers,
            pin_memory=trainer1.args.dataloader_pin_memory,
        )
    trainer1.get_train_dataloader = train_dl_phase1

    trainer1.train()
    best_ckpt_phase1 = trainer1.state.best_model_checkpoint or out_phase1
    run_config["phase"]["phase1"] = {"best_model_checkpoint": best_ckpt_phase1}
    save_json(os.path.join(args.out_dir, "config.json"), run_config)

    # --- Phase 2: Unfreeze encoder & train more ---
    model = AutoModelForSequenceClassification.from_pretrained(best_ckpt_phase1, num_labels=num_labels)
    encoder = get_base_model(model)
    for p in encoder.parameters():
        p.requires_grad = True

    out_phase2 = os.path.join(args.out_dir, "phase2_unfreeze")
    os.makedirs(out_phase2, exist_ok=True)
    remain_epochs = max(args.epochs - max(args.freeze_epochs, 1), 1)

    train_args2 = TrainingArguments(
        output_dir=out_phase2,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        learning_rate=args.lr_head,
        num_train_epochs=remain_epochs,
        evaluation_strategy="epoch" if args.eval_steps is None else "steps",
        eval_steps=args.eval_steps,
        save_strategy="epoch" if args.eval_steps is None else "steps",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        fp16=torch.cuda.is_available(),
        warmup_ratio=0.1,
        logging_steps=50,
        save_total_limit=2,
        report_to=[],
        dataloader_pin_memory=True,
        label_smoothing_factor=0.0,
        overwrite_output_dir=True,   
    )

    trainer2 = TrainerWithCustomLoss(
        model=model,
        args=train_args2,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        data_collator=collator,
        compute_metrics=compute_metrics_fn,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
        use_focal=args.use_focal,
        gamma=args.gamma,
        class_weights=class_weights if not args.no_class_weights else torch.ones_like(class_weights),
        label_smoothing=args.label_smoothing,
        rdrop=args.rdrop,
        kl_alpha=args.kl_alpha
    )

    opt_groups2 = build_optimizer_groups(model, encoder_lr=args.lr_enc, head_lr=args.lr_head)
    optimizer2 = torch.optim.AdamW(opt_groups2)
    trainer2.create_optimizer = lambda: None
    trainer2.optimizer = optimizer2

    def train_dl_phase2():
        return DataLoader(
            trainer2.train_dataset,
            batch_size=trainer2.args.train_batch_size,
            sampler=sampler if use_sampler else None,
            shuffle=False if use_sampler else True,
            collate_fn=trainer2.data_collator,
            drop_last=trainer2.args.dataloader_drop_last,
            num_workers=trainer2.args.dataloader_num_workers,
            pin_memory=trainer2.args.dataloader_pin_memory,
        )
    trainer2.get_train_dataloader = train_dl_phase2

    trainer2.train()
    best_ckpt_phase2 = trainer2.state.best_model_checkpoint or out_phase2
    run_config["phase"]["phase2"] = {"best_model_checkpoint": best_ckpt_phase2}
    save_json(os.path.join(args.out_dir, "config.json"), run_config)

    # --------------------- Eval helpers ---------------------
    def forward_logits(model, dataset, batch_size):
        dl = DataLoader(dataset.remove_columns([]), batch_size=batch_size, shuffle=False, collate_fn=collator)
        logits_list = []
        with torch.no_grad():
            for batch in dl:
                for k in batch:
                    batch[k] = batch[k].to("cuda") if torch.cuda.is_available() else batch[k]
                out = model(**batch)
                logits = out.logits.detach().cpu().numpy()
                logits_list.append(logits)
        return np.vstack(logits_list)

    def metrics_with_thresholds(logits, y_true, thresholds_map, rel2id):
        probs = softmax_np(logits)
        # argmax
        preds_argmax = probs.argmax(-1)
        macro_f1_argmax = f1_score(y_true, preds_argmax, average="macro", zero_division=0)
        micro_f1_argmax = f1_score(y_true, preds_argmax, average="micro", zero_division=0)
      
        thr_vec = np.zeros((len(rel2id),), dtype=np.float32)
        for name, tid in rel2id.items():
            thr_vec[tid] = thresholds_map.get(name, 0.5)
        mask = (probs >= thr_vec[None, :]).astype(np.int32)
        preds_thr = []
        for i in range(probs.shape[0]):
            if mask[i].any():
                cand = np.where(mask[i] == 1)[0]
                c = cand[np.argmax(probs[i, cand])]
                preds_thr.append(c)
            else:
                preds_thr.append(int(np.argmax(probs[i])))
        preds_thr = np.array(preds_thr)
        macro_f1_thr = f1_score(y_true, preds_thr, average="macro", zero_division=0)
        micro_f1_thr = f1_score(y_true, preds_thr, average="micro", zero_division=0)
        return {
            "micro_f1_argmax": float(micro_f1_argmax),
            "macro_f1_argmax": float(macro_f1_argmax),
            "micro_f1_thresholded": float(micro_f1_thr),
            "macro_f1_thresholded": float(macro_f1_thr),
        }

    # --------------------- Eval on VALID  ---------------------
    model_best = AutoModelForSequenceClassification.from_pretrained(best_ckpt_phase2, num_labels=num_labels)
    model_best.eval()
    if torch.cuda.is_available():
        model_best.to("cuda")

    logits_val = forward_logits(model_best, valid_ds, args.batch)
    y_val = np.array(valid_labels)

    thresholds = scan_class_thresholds(logits_val, y_val, rel2id, low=0.2, high=0.8, steps=25)
    
    with open(os.path.join(args.out_dir, "thresholds.json"), "w", encoding="utf-8") as f:
        json.dump(thresholds, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, "id2rel.json"), "w", encoding="utf-8") as f:
        json.dump({str(i): r for i, r in id2rel.items()}, f, ensure_ascii=False, indent=2)

    dev_metrics = metrics_with_thresholds(logits_val, y_val, thresholds, rel2id)

    # --------------------- Eval on TEST using dev thresholds ---------------------
    test_metrics = None
    if test_rows:
        logits_test = forward_logits(model_best, test_ds, args.batch)
        y_test = np.array(test_labels)
        test_metrics = metrics_with_thresholds(logits_test, y_test, thresholds, rel2id)

    # --------------------- Summaries ---------------------
    summary = {
        "best_ckpt_phase1": best_ckpt_phase1,
        "best_ckpt_phase2": best_ckpt_phase2,

        # DEV/VALID results
        "dev_micro_f1_argmax": dev_metrics["micro_f1_argmax"],
        "dev_macro_f1_argmax": dev_metrics["macro_f1_argmax"],
        "dev_micro_f1_thresholded": dev_metrics["micro_f1_thresholded"],
        "dev_macro_f1_thresholded": dev_metrics["macro_f1_thresholded"],
        "dev_per_class_thresholds": thresholds,

        # TEST results (if test set exists)
        **({
            "test_micro_f1_argmax": test_metrics["micro_f1_argmax"],
            "test_macro_f1_argmax": test_metrics["macro_f1_argmax"],
            "test_micro_f1_thresholded": test_metrics["micro_f1_thresholded"],
            "test_macro_f1_thresholded": test_metrics["macro_f1_thresholded"],
        } if test_metrics is not None else {}),

        "thresholds_file": "thresholds.json",
        "id2rel_file": "id2rel.json",
    }

    with open(os.path.join(args.out_dir, "stage3_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    run_config["summary"] = summary
    save_json(os.path.join(args.out_dir, "config.json"), run_config)

    print("==== Stage3 Summary ====")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print("Saved:", os.path.join(args.out_dir, "thresholds.json"))
    print("Saved:", os.path.join(args.out_dir, "stage3_summary.json"))
    print("Saved:", os.path.join(args.out_dir, "config.json"))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERROR:", e, file=sys.stderr)
        sys.exit(1)
