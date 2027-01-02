#!/usr/bin/env python3
"""Heads, input contract and temporal frames of each amendment-2 cell, on CPU.

JSON cells with checkpoint identities enter stdin; metadata-only JSON exits
stdout. Called with the sealed model interpreter by prepare_nfi_amendment_f5,
as amendment 1's prepare calls nfi_amendment_checkpoints, whose metadata this
returns unchanged plus ``num_temporal_frames``: the frame count
``inference_comparison.build_model_from_checkpoint`` builds the backbone
with (the checkpoint's own, else the trainer default), so the manifest
records the multitemporal contract each Prithvi cell is inferred under.
Never constructs a model.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from imint.training.config import TrainingConfig
from scripts.inference_comparison import _load_checkpoint_for_inference
from scripts.nfi_amendment_checkpoints import checkpoint_metadata as amendment_metadata


def checkpoint_frames(identity: dict) -> int:
    """Temporal frames from the authenticated checkpoint, as inference resolves them."""
    checkpoint = _load_checkpoint_for_inference(
        identity["path"], map_location="meta",
        expected_sha256=identity["sha256"], expected_size=identity["bytes"])
    return checkpoint.get("config", {}).get("num_temporal_frames",
                                            TrainingConfig().num_temporal_frames)


def checkpoint_metadata(cells: dict) -> dict:
    return {name: dict(metadata, num_temporal_frames=checkpoint_frames(cells[name]["checkpoint"]))
            for name, metadata in amendment_metadata(cells).items()}


if __name__ == "__main__":
    json.dump(checkpoint_metadata(json.load(sys.stdin)), sys.stdout, allow_nan=False)
    sys.stdout.write("\n")
