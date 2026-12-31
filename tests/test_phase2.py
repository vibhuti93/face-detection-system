"""Phase 2 tests: train.py deterministic splitter, cli/train --help, and app import."""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

import yaml

import app
from train import prepare_dataset_split, prepare_from_zip

REPO_ROOT = Path(__file__).resolve().parent.parent


def _populate_synthetic_dataset(root: Path, count: int = 10, skip_label_idx: int = 0) -> None:
    imgs = root / "images"
    lbls = root / "labels"
    imgs.mkdir(parents=True, exist_ok=True)
    lbls.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        (imgs / f"img_{i:02d}.jpg").write_bytes(b"fake-jpg")
        if i != skip_label_idx:
            (lbls / f"img_{i:02d}.txt").write_text("0 0.5 0.5 0.4 0.4\n", encoding="utf-8")


def test_prepare_dataset_split_is_deterministic_and_tracks_missing_labels(tmp_path: Path) -> None:
    src = tmp_path / "raw"
    _populate_synthetic_dataset(src, count=10, skip_label_idx=3)

    out_a = tmp_path / "split_a"
    out_b = tmp_path / "split_b"
    yaml_a, stats_a = prepare_dataset_split(src, out_a, val_ratio=0.2, seed=42)
    yaml_b, stats_b = prepare_dataset_split(src, out_b, val_ratio=0.2, seed=42)

    assert stats_a == stats_b == {"total": 10, "train": 8, "valid": 2, "missing_labels": 1}
    assert sorted(p.name for p in (out_a / "train" / "images").iterdir()) == sorted(
        p.name for p in (out_b / "train" / "images").iterdir()
    )
    assert sorted(p.name for p in (out_a / "valid" / "images").iterdir()) == sorted(
        p.name for p in (out_b / "valid" / "images").iterdir()
    )

    cfg = yaml.safe_load(yaml_a.read_text(encoding="utf-8"))
    assert cfg["train"] == "train/images"
    assert cfg["val"] == "valid/images"
    assert cfg["names"] == {0: "face"}


def test_prepare_from_zip_without_and_with_yaml(tmp_path: Path) -> None:
    raw = tmp_path / "raw_zip_src"
    _populate_synthetic_dataset(raw, count=6, skip_label_idx=-1)
    zip_no_yaml = tmp_path / "no_yaml.zip"
    with zipfile.ZipFile(zip_no_yaml, "w") as zf:
        for p in raw.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(raw))

    yaml_out = prepare_from_zip(
        zip_no_yaml, tmp_path / "work_1", tmp_path / "prep_1", val_ratio=0.33, seed=7
    )
    assert yaml_out.exists()
    data1 = yaml.safe_load(yaml_out.read_text(encoding="utf-8"))
    assert data1["names"] == {0: "face"}

    # Now with an existing relative data.yaml inside zip
    (raw / "data.yaml").write_text(
        yaml.safe_dump({"train": "images", "val": "images", "names": {0: "face"}}),
        encoding="utf-8",
    )
    zip_with_yaml = tmp_path / "with_yaml.zip"
    with zipfile.ZipFile(zip_with_yaml, "w") as zf:
        for p in raw.rglob("*"):
            if p.is_file():
                zf.write(p, p.relative_to(raw))

    yaml_out2 = prepare_from_zip(
        zip_with_yaml, tmp_path / "work_2", tmp_path / "prep_2"
    )
    data2 = yaml.safe_load(yaml_out2.read_text(encoding="utf-8"))
    assert Path(data2["train"]).is_absolute()
    assert Path(data2["val"]).is_absolute()


def test_cli_and_train_help_exit_zero() -> None:
    for script in ("cli.py", "train.py"):
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / script), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"{script} --help failed: {proc.stderr}"
        assert "usage:" in proc.stdout.lower()


def test_gradio_app_builds_cleanly() -> None:
    demo = app.build_app()
    assert demo is not None
    assert getattr(demo, "title", None) == "Face Sentinel"
