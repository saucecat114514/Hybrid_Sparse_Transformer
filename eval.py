from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hybrid_sparse_transformer.config import config_from_dict
from hybrid_sparse_transformer.metrics import compute_sink_metrics, summarize_gate_stats
from hybrid_sparse_transformer.models import GPTLM
from hybrid_sparse_transformer.utils import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained hybrid sparse Transformer checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--eval-batches", type=int, default=50)
    parser.add_argument("--sink-batches", type=int, default=4)
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--override-block-size", type=int, default=None)
    parser.add_argument("--override-micro-batch-size", type=int, default=None)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    from hybrid_sparse_transformer.data import TinyStoriesDataModule

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = config_from_dict(checkpoint["config"])
    if args.override_block_size is not None:
        max_seq_len = config.model.max_position_embeddings or config.model.block_size
        if args.override_block_size > max_seq_len:
            raise ValueError(
                f"override block size {args.override_block_size} exceeds model context limit {max_seq_len}"
            )
        config.model.block_size = args.override_block_size
    if args.override_micro_batch_size is not None:
        config.train.micro_batch_size = args.override_micro_batch_size
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_module = TinyStoriesDataModule(config.data, block_size=config.model.block_size)
    config.model.vocab_size = max(config.model.vocab_size, int(data_module.meta["vocab_size"]))

    model = GPTLM(config).to(device)
    load_checkpoint(
        args.checkpoint,
        model=model,
        optimizer=None,
        scaler=None,
        map_location=device,
        restore_rng_state=False,
    )
    model.eval()

    losses = []
    sink_metrics = []
    gate_summaries = []
    for batch_idx in range(args.eval_batches):
        if args.deterministic:
            x, y = data_module.fixed_batch(
                "val",
                config.train.micro_batch_size,
                batch_index=batch_idx,
                device=device,
                pin_memory=config.train.pin_memory,
                stride=args.stride,
            )
        else:
            x, y = data_module.sample_batch(
                "val",
                config.train.micro_batch_size,
                device=device,
                pin_memory=config.train.pin_memory,
            )
        logits, loss, aux = model(
            x,
            y,
            return_aux_stats=config.gate.enabled,
            return_attn_weights=batch_idx < args.sink_batches,
        )
        _ = logits
        losses.append(float(loss.item()))
        gate_summary = summarize_gate_stats(aux["layers"])
        if gate_summary:
            gate_summaries.append(gate_summary)
        if batch_idx < args.sink_batches:
            for layer_aux in aux["layers"]:
                if "attn_weights" in layer_aux:
                    sink_metrics.append(compute_sink_metrics(layer_aux["attn_weights"]))

    results = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "val_loss": float(np.mean(losses)),
        "val_ppl": float(np.exp(min(20.0, np.mean(losses)))),
    }
    if gate_summaries:
        for key in gate_summaries[0].keys():
            results[key] = float(np.mean([item[key] for item in gate_summaries]))
    if sink_metrics:
        for key in sink_metrics[0].keys():
            results[key] = float(np.mean([item[key] for item in sink_metrics]))

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
