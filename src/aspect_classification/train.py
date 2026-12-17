from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn import __version__ as sklearn_version
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoModel
from transformers import __version__ as transformers_version

from aspect_classification.data import ASPECT_LABELS, AspectComment, aspect_dataset_version, load_aspect_dataset
from aspect_classification.metrics import compute_aspect_metrics
from aspect_classification.reproducibility import seed_everything
from aspect_classification.splitting import DatasetSplit, load_split
from aspect_classification.tokenizer import TokenizerWrapper


class AspectClassifier(nn.Module):
    def __init__(self, model_name: str) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        self.classifier = nn.Linear(self.encoder.config.hidden_size, len(ASPECT_LABELS))

    def forward(self, input_ids, attention_mask=None):
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.classifier(output.last_hidden_state[:, 0, :])


def _partition(comments: list[AspectComment], split: DatasetSplit, partition: str) -> list[AspectComment]:
    ids = {comment_id for comment_id, assigned in split.assignments.items() if assigned == partition}
    return [comment for comment in comments if comment.comment_id in ids]


def _loaders(comments, tokenizer, batch_size):
    def collate(batch):
        texts, labels = zip(*batch)
        encoded = tokenizer.encode_batch(list(texts))
        return encoded, torch.tensor(labels, dtype=torch.float32)

    def make(items, shuffle):
        data = [(comment.text, comment.labels) for comment in items]
        return DataLoader(data, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)

    return make


def _predict(model, loader, device):
    model.eval()
    logits = []
    with torch.no_grad():
        for encoded, _ in loader:
            output = model(encoded["input_ids"].to(device), encoded["attention_mask"].to(device))
            logits.append(torch.sigmoid(output).cpu())
    return torch.cat(logits).numpy()


def _true(comments):
    return np.asarray([comment.labels for comment in comments], dtype=int)


def compute_pos_weights(comments: list[AspectComment]) -> dict[str, float]:
    y = _true(comments)
    weights = {}
    for i, name in enumerate(ASPECT_LABELS):
        positive = int(y[:, i].sum())
        negative = len(y) - positive
        weights[name] = negative / positive if positive else 1.0
    return weights


def run(config: dict, device: str) -> None:
    run_dir = Path(config.get("runs_dir", "experiments/runs")) / config["run_id"]
    if run_dir.exists():
        raise SystemExit(f"{run_dir} already exists; refusing to overwrite a prior run")
    run_dir.mkdir(parents=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    status = {"status": "running", "started": time.strftime("%Y-%m-%d %H:%M:%S")}
    (run_dir / "status.json").write_text(json.dumps(status, indent=2))

    try:
        seed_everything(config["seed"])
        comments, report = load_aspect_dataset(config["dataset_path"])
        split = load_split(config["split_id"], config.get("splits_dir", "data/processed/splits"))
        if split.seed != config["seed"]:
            raise RuntimeError("split seed does not match the run config")

        train = _partition(comments, split, "train")
        val = _partition(comments, split, "validation")
        test = _partition(comments, split, "test")
        if len(comments) != sum(len(part) for part in (train, val, test)):
            raise RuntimeError("The split does not cover every comment exactly once")

        tokenizer = TokenizerWrapper(config["model_name"], config["max_sequence_length"])
        model = AspectClassifier(config["model_name"]).to(device)

        if config["loss"] == "bce":
            loss_fn = nn.BCEWithLogitsLoss()
            pos_weights = None
        elif config["loss"] == "weighted_bce":
            pos_weights = compute_pos_weights(train)
            tensor = torch.tensor([pos_weights[name] for name in ASPECT_LABELS], dtype=torch.float32)
            loss_fn = nn.BCEWithLogitsLoss(pos_weight=tensor.to(device))
            (run_dir / "class_weights.json").write_text(json.dumps({
                "scheme": "negative_train / positive_train",
                "class_order": list(ASPECT_LABELS),
                "weights": pos_weights,
            }, indent=2))
        else:
            raise ValueError(f"Unsupported loss: {config['loss']}")

        optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
        make_loader = _loaders(train, tokenizer, config["batch_size"])
        train_loader = make_loader(train, shuffle=True)
        val_loader = make_loader(val, shuffle=False)
        test_loader = make_loader(test, shuffle=False)

        best_f1 = -1.0
        best_epoch = None
        best_state = None
        history = []

        for epoch in range(1, config["num_epochs"] + 1):
            model.train()
            epoch_losses = []
            for encoded, targets in train_loader:
                input_ids = encoded["input_ids"].to(device)
                attention_mask = encoded["attention_mask"].to(device)
                targets = targets.to(device)
                optimizer.zero_grad()
                logits = model(input_ids, attention_mask)
                loss = loss_fn(logits, targets)
                loss.backward()
                optimizer.step()
                epoch_losses.append(float(loss.item()))

            val_prob = _predict(model, val_loader, device)
            threshold = config.get("threshold", 0.5)
            val_pred = (val_prob >= threshold).astype(int)
            val_metrics = compute_aspect_metrics(_true(val), val_pred)
            row = {
                "epoch": epoch,
                "train_loss": float(np.mean(epoch_losses)),
                "val_macro_f1": val_metrics["macro_f1"],
                "val_hamming_score": val_metrics["hamming_score"],
                "val_per_label_f1": {
                    name: metrics["f1"] for name, metrics in val_metrics["per_label"].items()
                },
            }
            history.append(row)
            print(json.dumps(row), flush=True)
            if val_metrics["macro_f1"] > best_f1:
                best_f1 = val_metrics["macro_f1"]
                best_epoch = epoch
                best_state = {key: value.clone() for key, value in model.state_dict().items()}

        model.load_state_dict(best_state)
        checkpoint_dir = run_dir / "checkpoint"
        checkpoint_dir.mkdir()
        checkpoint_path = checkpoint_dir / "model.pt"
        torch.save(model.state_dict(), checkpoint_path)

        val_prob = _predict(model, val_loader, device)
        val_pred = (val_prob >= threshold).astype(int)
        test_prob = _predict(model, test_loader, device)
        test_pred = (test_prob >= threshold).astype(int)
        metrics = {
            "selected_epoch": best_epoch,
            "validation": compute_aspect_metrics(_true(val), val_pred),
            "test": compute_aspect_metrics(_true(test), test_pred),
        }
        (run_dir / "history.json").write_text(json.dumps({"epochs": history, "best_epoch": best_epoch}, indent=2))
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (run_dir / "test_predictions.json").write_text(json.dumps({
            "class_order": list(ASPECT_LABELS),
            "ids": [comment.comment_id for comment in test],
            "gold": [comment.labels for comment in test],
            "probabilities": test_prob.tolist(),
        }, indent=2))
        (run_dir / "environment.json").write_text(json.dumps({
            "dataset_version": split.dataset_version,
            "aspect_dataset_version": aspect_dataset_version(comments),
            "split_id": split.split_id,
            "seed": config["seed"],
            "device": device,
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "class_weights": pos_weights,
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers_version,
            "scikit-learn": sklearn_version,
        }, indent=2))
        (run_dir / "dataset_input_path.txt").write_text(config["dataset_path"])

        status = {"status": "succeeded", "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "checkpoint": str(checkpoint_path)}
    except Exception as exc:
        status = {"status": "failed", "error": repr(exc)}
        (run_dir / "status.json").write_text(json.dumps(status, indent=2))
        raise
    (run_dir / "status.json").write_text(json.dumps(status, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    run(config, args.device)


if __name__ == "__main__":
    main()
