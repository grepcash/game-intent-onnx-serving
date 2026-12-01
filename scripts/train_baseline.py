from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# Strictly aligned with app/config.py
INTENT_LABELS: Dict[int, str] = {
    0: "payment_billing",
    1: "withdrawal_issue",
    2: "account_ban",
    3: "cheating_report",
    4: "tournament_rules",
    5: "technical_bug",
}
LABEL2ID: Dict[str, int] = {v: k for k, v in INTENT_LABELS.items()}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_jsonl_dataset(data_path: Path) -> List[Dict]:
    records: List[Dict] = []
    with data_path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            label = item["label"]
            if label not in LABEL2ID:
                raise ValueError(f"Line {line_no}: unknown label '{label}'. Expected {list(LABEL2ID)}")
            records.append(
                {"text": item["text"], "label": label, "label_id": LABEL2ID[label]}
            )
    return records


def save_jsonl(records: List[Dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class IntentDataset(Dataset):
    def __init__(self, records: List[Dict]):
        self.texts = [r["text"] for r in records]
        self.labels = [r["label_id"] for r in records]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Tuple[str, int]:
        return self.texts[idx], self.labels[idx]


def make_collate_fn(tokenizer, max_length: int):
    def collate_fn(batch: List[Tuple[str, int]]) -> Dict[str, torch.Tensor]:
        texts, labels = zip(*batch)
        # Keep only input_ids and attention_mask to match ONNX export signature
        enc = tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate_fn


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module, dataloader: DataLoader, device: torch.device
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    all_preds, all_labels = [], []

    for batch in dataloader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        preds = torch.argmax(logits, dim=-1).cpu().numpy()

        all_preds.append(preds)
        all_labels.append(batch["labels"].numpy())

    y_pred = np.concatenate(all_preds)
    y_true = np.concatenate(all_labels)
    macro_f1 = float(f1_score(y_true, y_pred, average="macro"))
    acc = float(accuracy_score(y_true, y_pred))
    return macro_f1, acc, y_true, y_pred


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = get_device()
    print(f"[Init] Using device: {device} | Base model: {args.base_model}")

    if args.data_path:
        records = load_jsonl_dataset(Path(args.data_path))
        print(f"[Data] Loaded {len(records)} samples from {args.data_path}")
    else:
        from scripts.generate_dataset import build_samples

        raw = build_samples(samples_per_class=args.samples_per_class, seed=args.seed)
        records = [
            {"text": r["text"], "label": r["label"], "label_id": LABEL2ID[r["label"]]}
            for r in raw
        ]
        print(f"[Data] Generated {len(records)} synthetic tickets ({args.samples_per_class}/class)")

    labels_all = [r["label_id"] for r in records]
    train_records, temp_records = train_test_split(
        records, test_size=0.2, stratify=labels_all, random_state=args.seed
    )
    temp_labels = [r["label_id"] for r in temp_records]
    val_records, test_records = train_test_split(
        temp_records, test_size=0.5, stratify=temp_labels, random_state=args.seed
    )

    data_dir = Path(args.data_dir)
    save_jsonl(train_records, data_dir / "train.jsonl")
    save_jsonl(val_records, data_dir / "val.jsonl")
    save_jsonl(test_records, data_dir / "test.jsonl")
    print(
        f"[Split] Train: {len(train_records)} | Val: {len(val_records)} | Test: {len(test_records)} "
        f"(saved to {data_dir}/)"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)
    collate_fn = make_collate_fn(tokenizer, args.max_length)

    train_loader = DataLoader(
        IntentDataset(train_records), batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        IntentDataset(val_records), batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate_fn
    )
    test_loader = DataLoader(
        IntentDataset(test_records), batch_size=args.batch_size * 2, shuffle=False, collate_fn=collate_fn
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=len(INTENT_LABELS),
        id2label=INTENT_LABELS,
        label2id=LABEL2ID,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )
    loss_fn = torch.nn.CrossEntropyLoss()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            optimizer.zero_grad()
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        val_f1, val_acc, _, _ = evaluate(model, val_loader, device)
        print(
            f"Epoch {epoch}/{args.epochs} | Train Loss: {avg_loss:.4f} "
            f"| Val Macro-F1: {val_f1:.4f} | Val Acc: {val_acc:.4f}"
        )

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            print(f"  -> Saved new best checkpoint to {output_dir} (Val Macro-F1={best_val_f1:.4f})")

    best_model = AutoModelForSequenceClassification.from_pretrained(output_dir).to(device)
    test_f1, test_acc, y_true, y_pred = evaluate(best_model, test_loader, device)

    print("\n=== PyTorch FP32 Test Set Baseline ===")
    print(f"Test Macro-F1 : {test_f1:.4f}")
    print(f"Test Accuracy : {test_acc:.4f}\n")
    target_names = [INTENT_LABELS[i] for i in range(len(INTENT_LABELS))]
    report_str = classification_report(y_true, y_pred, target_names=target_names, digits=4)
    report_dict = classification_report(
        y_true, y_pred, target_names=target_names, digits=4, output_dict=True
    )
    print(report_str)

    metrics_path = output_dir / "baseline_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "base_model": args.base_model,
                "best_val_macro_f1": round(best_val_f1, 4),
                "test_macro_f1": round(test_f1, 4),
                "test_accuracy": round(test_acc, 4),
                "train_samples": len(train_records),
                "val_samples": len(val_records),
                "test_samples": len(test_records),
                "per_class": {
                    k: {
                        "precision": round(v["precision"], 4),
                        "recall": round(v["recall"], 4),
                        "f1": round(v["f1-score"], 4),
                        "support": int(v["support"]),
                    }
                    for k, v in report_dict.items()
                    if k in target_names
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[Done] Baseline metrics saved to {metrics_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune MiniLM for Game CS Intent Classification")
    parser.add_argument("--base-model", type=str, default="nreimers/MiniLM-L6-H384-uncased")
    parser.add_argument("--data-path", type=str, default="", help="Optional external JSONL dataset path")
    parser.add_argument("--data-dir", type=str, default="data", help="Output dir for train/val/test splits")
    parser.add_argument("--output-dir", type=str, default="artifacts/pt_model")
    parser.add_argument("--samples-per-class", type=int, default=300)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
