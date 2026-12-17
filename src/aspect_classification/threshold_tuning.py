from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from aspect_classification.data import ASPECT_LABELS, load_aspect_dataset
from aspect_classification.metrics import compute_aspect_metrics
from aspect_classification.train import AspectClassifier, _partition, _true
from aspect_classification.splitting import load_split
from aspect_classification.tokenizer import TokenizerWrapper


THRESHOLD_GRID = tuple(np.arange(0.10, 0.91, 0.05).round(2).tolist())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    source_dir = Path("experiments/runs") / args.source_run_id
    if (Path("experiments/runs") / args.run_id).exists():
        raise SystemExit(f"Run {args.run_id} already exists")
    config = yaml.safe_load((source_dir / "config.yaml").read_text())
    comments, _ = load_aspect_dataset(config["dataset_path"])
    split = load_split(config["split_id"], config.get("splits_dir", "data/processed/splits"))
    val = _partition(comments, split, "validation")
    test = _partition(comments, split, "test")

    tokenizer = TokenizerWrapper(config["model_name"], config["max_sequence_length"])
    model = AspectClassifier(config["model_name"])
    model.load_state_dict(torch.load(source_dir / "checkpoint" / "model.pt", map_location="cpu"))
    model = model.to(args.device)

    def probabilities(items):
        def collate(batch):
            texts = [item.text for item in batch]
            encoded = tokenizer.encode_batch(texts)
            return encoded

        from torch.utils.data import DataLoader

        loader = DataLoader(items, batch_size=config["batch_size"], shuffle=False, collate_fn=collate)
        model.eval()
        values = []
        with torch.no_grad():
            for encoded in loader:
                logits = model(
                    encoded["input_ids"].to(args.device),
                    encoded["attention_mask"].to(args.device),
                )
                values.append(torch.sigmoid(logits).cpu())
        return torch.cat(values).numpy()

    val_true = _true(val)
    val_prob = probabilities(val)
    grid = []
    best = None
    for threshold in THRESHOLD_GRID:
        metrics = compute_aspect_metrics(val_true, (val_prob >= threshold).astype(int))
        row = {"threshold": float(threshold), **metrics}
        grid.append(row)
        if best is None or metrics["macro_f1"] > best["macro_f1"]:
            best = row

    test_true = _true(test)
    test_prob = probabilities(test)
    test_pred = (test_prob >= best["threshold"]).astype(int)

    run_dir = Path("experiments/runs") / args.run_id
    run_dir.mkdir()
    new_config = dict(config)
    new_config["run_id"] = args.run_id
    new_config["threshold"] = float(best["threshold"])
    (run_dir / "config.yaml").write_text(yaml.safe_dump(new_config, sort_keys=False, allow_unicode=True))
    (run_dir / "dataset_input_path.txt").write_text(config["dataset_path"])
    (run_dir / "source_experiment.json").write_text(json.dumps({
        "source_run_id": args.source_run_id,
        "checkpoint_path": str(source_dir / "checkpoint" / "model.pt"),
        "note": "No retraining; only the decision threshold was tuned on validation.",
    }, indent=2))
    (run_dir / "threshold_selection.json").write_text(json.dumps({
        "grid": grid,
        "selected_threshold": best["threshold"],
        "test_split_used_for_selection": False,
    }, indent=2))
    (run_dir / "metrics.json").write_text(json.dumps({
        "selected_threshold": best["threshold"],
        "validation": compute_aspect_metrics(val_true, (val_prob >= best["threshold"]).astype(int)),
        "test": compute_aspect_metrics(test_true, test_pred),
    }, indent=2))
    (run_dir / "status.json").write_text(json.dumps({
        "status": "succeeded",
        "checkpoint": str(source_dir / "checkpoint" / "model.pt"),
    }, indent=2))


if __name__ == "__main__":
    main()
