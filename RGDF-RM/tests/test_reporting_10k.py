"""Prevent accidental inclusion of original 20K training runs in 10K summaries."""
import csv
import json
import subprocess
import sys
from pathlib import Path


def test_summarize_accepts_only_new_10k_records(tmp_path):
    base = tmp_path / "runs_10k"
    for seed, status, steps, protocol in [
        (2101, "COMPLETE_10K", 10000, "RGDF-RM-10K-EXPERIMENT"),
        (2102, "COMPLETE", 20000, "PAPER_FROZEN"),
    ]:
        out = base / f"B1_d20_seed{seed}"
        out.mkdir(parents=True)
        rec = dict(
            case="B1", dimension=20, seed=seed, status=status,
            optimizer_steps=steps, elapsed_train_seconds=222.0,
            config={"training_protocol": protocol},
            metrics={"value_rRMSE": 0.015},
        )
        (out / "result.json").write_text(json.dumps(rec))
    root = Path(__file__).resolve().parents[1]
    target = tmp_path / "summary.csv"
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "summarize.py"),
         "--runs", str(base), "--out", str(target)],
        check=True, capture_output=True, text=True,
    )
    assert '"groups": 1' in result.stdout
    assert "222.00" in result.stdout
    with target.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["n_seeds"] == "1"
    assert rows[0]["optimizer_steps"] == "10000"
    assert rows[0]["training_protocol"] == "10K_EXPERIMENT"


def test_report_times_rejects_old_20k_records(tmp_path):
    base = tmp_path / "runs_10k" / "B1_d20_seed2101"
    base.mkdir(parents=True)
    (base / "result.json").write_text(json.dumps({
        "status": "COMPLETE", "optimizer_steps": 20000,
        "elapsed_train_seconds": 210.0,
        "config": {"training_protocol": "PAPER_FROZEN"},
    }))
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(root / "scripts" / "report_times.py"),
         "--runs", str(base.parent)],
        check=True, capture_output=True, text=True,
    )
    assert "NOT_10K" in result.stdout
