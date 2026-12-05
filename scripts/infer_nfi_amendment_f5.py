#!/usr/bin/env python3
"""Per-plot hard class and fraction shares for one IM-023 amendment-2 cell.

Run only after Tobias's go for amendment 2. Amendment 1's inference
(infer_nfi_amendment.py) under amendment 2's manifest: verifies the
amendment, the frozen holdout it references, this process's source and
runtime, the cell's checkpoint and every frozen tile, then runs one forward
per tile through both heads, with the cell's backbone and crop (TESSERA
reads its embedding, Prithvi-600M the multitemporal reflectance stack the
checkpoint was trained on). The dump and its ``.meta.json`` have amendment
1's columns and provenance and are created exclusively. Computes no score.

``--preflight`` runs before any cell: the same amendment, source and
runtime checks, then every cell's checkpoint at its recorded path against
its pinned size and sha256, listing every failure. Nothing is inferred
unless all six are in place, so the Job never publishes part of the roster.

    /opt/venvs/model/bin/python /opt/imintengine/scripts/infer_nfi_amendment_f5.py \
        --amendment-manifest /cephfs/nfi/im023_amendment2_2026-12-05/freeze/manifest.json \
        --expected-amendment-sha256 SHA256 --preflight
    /opt/venvs/model/bin/python /opt/imintengine/scripts/infer_nfi_amendment_f5.py \
        --amendment-manifest /cephfs/nfi/im023_amendment2_2026-12-05/freeze/manifest.json \
        --expected-amendment-sha256 SHA256 --cell im023_f5 \
        --checkpoint /cephfs/checkpoints/im023/tessera_f5/best_model.pt \
        --out /scratch/im023_f5/nfi-amendment-per-plot-im023_f5.parquet
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from imint.eval.fieldtruth import sha256_file, verify_file_identity
from imint.eval.nfi_amendment_f5 import (
    AMENDMENT_CELLS, load_amended_holdout, verify_amendment_source,
)
from infer_nfi_amendment import crop_plots, make_predict_fn, predict_plots, write_exclusive


def preflight(amendment: dict) -> None:
    """Every cell's checkpoint at its recorded path, as pinned; all failures named."""
    failed = []
    for name, cell in sorted(amendment["cells"].items()):
        try:
            verify_file_identity(cell["checkpoint"])
        except (OSError, ValueError) as exc:
            failed.append(f"{name}: {exc}")
    if failed:
        raise ValueError(f"{len(failed)} of {len(amendment['cells'])} checkpoints missing or "
                         "changed; refusing every cell:\n" + "\n".join(failed))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--amendment-manifest", type=Path, required=True)
    ap.add_argument("--expected-amendment-sha256", required=True,
                    help="amendment digest approved at go/no-go")
    ap.add_argument("--preflight", action="store_true",
                    help="verify every cell's checkpoint; infer nothing")
    ap.add_argument("--cell", choices=sorted(AMENDMENT_CELLS))
    ap.add_argument("--checkpoint")
    ap.add_argument("--out", type=Path, help="new dump parquet; never overwritten")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    cell_args = (args.cell, args.checkpoint, args.out)
    if args.preflight:
        if any(value is not None for value in cell_args) or args.device is not None:
            ap.error("--preflight takes no cell, checkpoint, output or device")
        _, amendment, _ = load_amended_holdout(args.amendment_manifest,
                                               args.expected_amendment_sha256)
        verify_amendment_source(amendment, environment="model")
        preflight(amendment)
        print(f"preflight: {len(amendment['cells'])} checkpoints as pinned", flush=True)
        return
    if any(value is None for value in cell_args):
        ap.error("--cell, --checkpoint and --out are required without --preflight")
    meta_path = args.out.with_suffix(args.out.suffix + ".meta.json")
    if args.out.exists() or meta_path.exists():
        raise ValueError("dump already exists; never overwrite it")
    import torch

    holdout, amendment, base = load_amended_holdout(args.amendment_manifest,
                                                    args.expected_amendment_sha256)
    runtime_identity = verify_amendment_source(amendment, environment="model")
    cell = amendment["cells"][args.cell]
    if sha256_file(args.checkpoint) != cell["checkpoint"]["sha256"]:
        raise ValueError("checkpoint differs from the amendment cell")
    for record in base["tiles"].values():
        verify_file_identity(record)
    if not holdout["tile_path"].map(os.path.exists).all():
        raise ValueError("frozen tile disappeared")
    plots = crop_plots(holdout, base["tiles"], cell["img_size"])
    print(f"{args.cell}: {len(plots)} frozen plot-years on {plots['tile_name'].nunique()} tiles",
          flush=True)
    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu")
    dump = predict_plots(plots, make_predict_fn(cell, args.checkpoint, device, base["tiles"]))
    if len(dump) != len(holdout):
        raise ValueError("dump does not cover every frozen plot-year")
    buffer = io.BytesIO()
    dump.to_parquet(buffer, index=False)
    payload = buffer.getvalue()
    metadata = dict(runtime_identity, cell=args.cell, checkpoint=args.checkpoint,
                    checkpoint_sha256=cell["checkpoint"]["sha256"],
                    holdout_manifest_sha256=amendment["_manifest_sha256"],
                    amendment_protocol_id=amendment["protocol_id"],
                    base_manifest_sha256=amendment["base"]["manifest_sha256"],
                    img_size=cell["img_size"], observations=len(dump),
                    prediction_sha256=hashlib.sha256(payload).hexdigest(), status="success")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_exclusive(args.out, payload)
    write_exclusive(meta_path, (json.dumps(metadata, indent=2) + "\n").encode())
    print(f"wrote {args.out} ({len(dump)} plot-years)", flush=True)


if __name__ == "__main__":
    main()
