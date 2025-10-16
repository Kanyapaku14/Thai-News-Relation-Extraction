import os, sys, json, random, argparse
from collections import Counter
import numpy as np
import torch
import torch.nn as nn

from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments, DataCollatorWithPadding
)
from sklearn.metrics import accuracy_score, f1_score


# Helpers
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_jsonl(path: str):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items

def to_examples(path: str):
    raw = load_jsonl(path)
    ex = []
    for r in raw:
        text = r.get("marked_text") or r.get("text")
        if text:
            ex.append({"text": text, "relation": r["relation"]})
    return ex


# Weighted Loss Trainer
class WeightedTrainer(Trainer):
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights)
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


# Main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--base_model", type=str, required=True, help="Path to ckpt_role_fixed/best")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_len", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-5)  
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)

    TRAIN = os.path.join(args.data_dir, "train_role.jsonl")
    VALID = os.path.join(args.data_dir, "valid_role.jsonl")
    TEST = os.path.join(args.data_dir, "test_role.jsonl")
    REL2ID = os.path.join(args.data_dir, "rel2id.json")

  
    train_ex, valid_ex, test_ex = to_examples(TRAIN), to_examples(VALID), to_examples(TEST)
    with open(REL2ID, "r", encoding="utf-8") as f:
        rel2id = json.load(f)
    id2rel = {v: k for k, v in rel2id.items()}

    train_ds = Dataset.from_list(train_ex)
    valid_ds = Dataset.from_list(valid_ex)
    test_ds = Dataset.from_list(test_ex)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)

    def preprocess(batch):
        enc = tokenizer(batch["text"], max_length=args.max_len, truncation=True, padding=False)
        enc["labels"] = [rel2id[y] for y in batch["relation"]]
        return enc

    train_tok = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
    valid_tok = valid_ds.map(preprocess, batched=True, remove_columns=valid_ds.column_names)
    test_tok = test_ds.map(preprocess, batched=True, remove_columns=test_ds.column_names)

    
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=len(rel2id))

    
    counts = Counter([ex["relation"] for ex in train_ex])
    weights = [1.0 / counts[id2rel[i]] if id2rel[i] in counts else 1.0 for i in range(len(rel2id))]
    weights = torch.tensor(weights, dtype=torch.float)
    if torch.cuda.is_available():
        weights = weights.cuda()
    print("Class weights:", weights)

    # Metrics
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        return {
            "acc": float(accuracy_score(labels, preds)),
            "f1_micro": float(f1_score(labels, preds, average="micro")),
            "f1_macro": float(f1_score(labels, preds, average="macro")),
        }

    # Training args
    args_hf = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        num_train_epochs=args.epochs,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=50,
        fp16=torch.cuda.is_available(),
        seed=args.seed,
        report_to="none"
    )

    trainer = WeightedTrainer(
        class_weights=weights,
        model=model,
        args=args_hf,
        train_dataset=train_tok,
        eval_dataset=valid_tok,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    print("\n==== Stage 2 Fine-tune ====")
    trainer.train()
    print("Training finished.")

    print("\n==== Evaluate VALID ====")
    print(trainer.evaluate(valid_tok))
    print("\n==== Evaluate TEST ====")
    print(trainer.evaluate(test_tok))

    # Save 
    best_dir = os.path.join(args.output_dir, "best")
    os.makedirs(best_dir, exist_ok=True)
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)
    with open(os.path.join(best_dir, "rel2id.json"), "w", encoding="utf-8") as f:
        json.dump(rel2id, f, ensure_ascii=False, indent=2)

    print("\n✅ Stage 2 model saved to:", best_dir)

if __name__ == "__main__":
    main()
