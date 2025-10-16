import os, sys, json, random, argparse, time
from collections import Counter
from typing import Dict, List, Any
from pathlib import Path

import numpy as np
import torch

from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments, DataCollatorWithPadding,
    EarlyStoppingCallback
)
from sklearn.metrics import accuracy_score, f1_score
from inspect import signature


# Helpers
def set_seed(seed:int=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_jsonl(path: str) -> List[Dict[str, Any]]:
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items

def to_examples(path: str) -> List[Dict[str, Any]]:
    raw = load_jsonl(path)
    ex = []
    for r in raw:
        text = r.get("marked_text") or r.get("text")
        if text:
            ex.append({"text": text, "relation": r["relation"]})
    return ex

def summarize_split(name: str, data: List[Dict[str, Any]]):
    from collections import Counter
    rels = [d["relation"] for d in data]
    cnt = Counter(rels)
    print(f"\n[{name}] samples = {len(data)} | unique relations = {len(cnt)}")
    for k, v in cnt.most_common(20):
        print(f"  {k}: {v}")


# Main

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="airesearch/wangchanberta-base-att-spm-uncased")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None, help="path to checkpoint-* for resume")
    parser.add_argument("--early_stop", type=int, default=2, help="patience (epochs) for early stopping; 0 to disable")
    args = parser.parse_args()

    DATA_DIR   = args.data_dir
    MODEL_NAME = args.model_name
    OUTPUT_DIR = args.output_dir
    MAX_LEN    = args.max_len
    EPOCHS     = args.epochs
    LR         = args.lr
    BATCH      = args.batch
    SEED       = args.seed

    print("==== Relation Extraction Training (role-aware, FIXED) ====")
    print(f"Python: {sys.version}")
    print(f"torch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        try:
            print("GPU:", torch.cuda.get_device_name(0))
        except Exception:
            pass
    print(f"DATA_DIR = {DATA_DIR}")
    print(f"MODEL    = {MODEL_NAME}")
    print(f"OUTPUT   = {OUTPUT_DIR}")

    TRAIN  = os.path.join(DATA_DIR, "train_role.jsonl")
    VALID  = os.path.join(DATA_DIR, "valid_role.jsonl")
    TEST   = os.path.join(DATA_DIR, "test_role.jsonl")
    REL2ID = os.path.join(DATA_DIR, "rel2id.json")

    for p in [TRAIN, VALID, TEST, REL2ID]:
        if not os.path.exists(p):
            print("❌ Missing:", p); sys.exit(1)

    set_seed(SEED)

    print("\nLoading datasets ...")
    train_ex, valid_ex, test_ex = to_examples(TRAIN), to_examples(VALID), to_examples(TEST)
    if not train_ex:
        print("❌ train_role.jsonl is empty/invalid"); sys.exit(1)

    with open(REL2ID, "r", encoding="utf-8") as f:
        rel2id: Dict[str, int] = json.load(f)
    id2rel = {v: k for k, v in rel2id.items()}
    print("Relations:", len(rel2id))

    summarize_split("TRAIN", train_ex)
    summarize_split("VALID", valid_ex)
    summarize_split("TEST",  test_ex)

    print("\nCreating HF Datasets ...")
    train_ds = Dataset.from_list(train_ex)
    valid_ds = Dataset.from_list(valid_ex)
    test_ds  = Dataset.from_list(test_ex)

    # ---------- TOKENIZER ----------
    print("\nLoading tokenizer & adding specials ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)
    specials = ["[H]", "[/H]", "[T]", "[/T]"]
    added = tokenizer.add_special_tokens({
        "additional_special_tokens": [t for t in specials if t not in tokenizer.additional_special_tokens]
    })
    # pad token 
    if tokenizer.pad_token is None:
        if tokenizer.eos_token is None:
            tokenizer.add_special_tokens({"pad_token": "<pad>"})
        else:
            tokenizer.pad_token = tokenizer.eos_token
    print(f"specials added: {added} | vocab_size={len(tokenizer)} | pad_id={tokenizer.pad_token_id}")

    # ---------- MODEL (resize embeddings to match tokenizer) ----------
    print("\nLoading model ...")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=len(rel2id))
    model.resize_token_embeddings(len(tokenizer))
    model.config.pad_token_id = tokenizer.pad_token_id
    print("embedding size:", model.get_input_embeddings().num_embeddings)

   
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    try:
        torch.set_float32_matmul_precision("medium")
    except Exception:
        pass

    # ---------- TOKENIZE AFTER RESIZE ----------
    def preprocess(batch):
        enc = tokenizer(batch["text"], max_length=MAX_LEN, truncation=True, padding=False)
        enc["labels"] = [rel2id[y] for y in batch["relation"]]
        return enc

    print("Tokenizing ...")
    train_tok = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
    valid_tok = valid_ds.map(preprocess, batched=True, remove_columns=valid_ds.column_names)
    test_tok  = test_ds.map(preprocess,  batched=True, remove_columns=test_ds.column_names)

    
    def _max_id(ds):
        return max(max(seq) for seq in ds["input_ids"]) if len(ds) else 0

    max_id = max(_max_id(train_tok), _max_id(valid_tok), _max_id(test_tok))
    emb_size = model.get_input_embeddings().num_embeddings
    print(f"max token id in datasets = {max_id} | embed size = {emb_size}")
    if max_id >= emb_size:
        model.resize_token_embeddings(max_id + 1)
        print("Resized embeddings to:", model.get_input_embeddings().num_embeddings)

    # ---------- METRICS ----------
    from sklearn.metrics import accuracy_score, f1_score
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        return {
            "acc": float(accuracy_score(labels, preds)),
            "f1_micro": float(f1_score(labels, preds, average="micro", zero_division=0)),
            "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
        }

    # ---------- TRAIN ARGS ----------
    print("\nSetting up Trainer ...")

    sig = signature(TrainingArguments.__init__)
    def ok(k: str) -> bool:
        return k in sig.parameters

    ta_kwargs = {
        "output_dir": OUTPUT_DIR,
        "learning_rate": LR,
        "per_device_train_batch_size": BATCH,
        "per_device_eval_batch_size": max(1, BATCH),
        "num_train_epochs": EPOCHS,
        "logging_steps": 50,
        "report_to": "none",
        "seed": SEED,
    }

    # Mixed precision / DataLoader tuning
    if ok("fp16"):                         ta_kwargs["fp16"] = torch.cuda.is_available()
    if ok("bf16"):                         ta_kwargs["bf16"] = False  # ตั้งเป็น True ถ้า GPU รองรับ BF16
    if ok("gradient_accumulation_steps"):  ta_kwargs["gradient_accumulation_steps"] = 2
    if ok("dataloader_pin_memory"):        ta_kwargs["dataloader_pin_memory"] = torch.cuda.is_available()
    if ok("dataloader_num_workers"):       ta_kwargs["dataloader_num_workers"] = 0
    if ok("gradient_checkpointing"):       ta_kwargs["gradient_checkpointing"] = True

    # Eval/Save strategy
    if ok("evaluation_strategy") and ok("save_strategy"):
        ta_kwargs["evaluation_strategy"] = "epoch"
        ta_kwargs["save_strategy"] = "epoch"
        if ok("save_total_limit"):         ta_kwargs["save_total_limit"] = 3
        if ok("load_best_model_at_end"):   ta_kwargs["load_best_model_at_end"] = True
      
        if ok("metric_for_best_model"):    ta_kwargs["metric_for_best_model"] = "eval_f1_macro"
        if ok("greater_is_better"):        ta_kwargs["greater_is_better"] = True

    args_hf = TrainingArguments(**ta_kwargs)

    callbacks = []
    # Early stopping 
    if (args.early_stop and args.early_stop > 0) and ("evaluation_strategy" in ta_kwargs):
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.early_stop))

    trainer = Trainer(
        model=model,
        args=args_hf,
        train_dataset=train_tok,
        eval_dataset=valid_tok,  
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=callbacks,
    )

    print("\n==== Start training ====")
    if args.resume and os.path.isdir(args.resume):
        print("Resuming from:", args.resume)
        trainer.train(resume_from_checkpoint=args.resume)
    else:
        trainer.train()
    print("Training finished.")

    # ---------- EVALUATE ----------
    print("\n==== Evaluate on VALID ====")
    val_metrics = trainer.evaluate(valid_tok, metric_key_prefix="eval")
    print(val_metrics)

    print("\n==== Evaluate on TEST ====")
    test_metrics = trainer.evaluate(test_tok, metric_key_prefix="test")
    print(test_metrics)

    # ---------- SAVE TEST METRICS ----------
    out_dir = Path(args_hf.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    extra = {
        "best_model_checkpoint": getattr(trainer.state, "best_model_checkpoint", None),
        "epoch": getattr(trainer.state, "epoch", None),
        "global_step": getattr(trainer.state, "global_step", None),
    }
    ts = time.strftime("%Y%m%d-%H%M%S")
    out_path = out_dir / f"test_metrics_{ts}.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump({**test_metrics, **extra}, f, ensure_ascii=False, indent=2)
    print(f"[Saved] TEST metrics -> {out_path}")

    # ---------- SAVE BEST MODEL ----------
    best_dir = os.path.join(OUTPUT_DIR, "best")
    os.makedirs(best_dir, exist_ok=True)
    print("\nSaving model & tokenizer ...")
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)
    with open(os.path.join(best_dir, "rel2id.json"), "w", encoding="utf-8") as f:
        json.dump(rel2id, f, ensure_ascii=False, indent=2)

    # Save metrics to JSON 
    with open(os.path.join(best_dir, "metrics_valid.json"), "w", encoding="utf-8") as f:
        json.dump({k: float(v) for k, v in val_metrics.items()}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(best_dir, "metrics_test.json"), "w", encoding="utf-8") as f:
        json.dump({k: float(v) for k, v in test_metrics.items()}, f, ensure_ascii=False, indent=2)

    print("\nAll done! Best model saved to:", best_dir)

if __name__ == "__main__":
    main()
