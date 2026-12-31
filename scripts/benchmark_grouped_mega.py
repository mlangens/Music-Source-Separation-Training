"""Time complete BS-RoFormer forwards with the public Mega 53 release."""
import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.bs_roformer import BSRoformer


class ConfigLoader(yaml.SafeLoader):
    pass


ConfigLoader.add_constructor("tag:yaml.org,2002:python/tuple",
                             lambda loader, node: tuple(loader.construct_sequence(node)))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seconds", type=int, default=20)
    p.add_argument("--heads", choices=["piano", "all"], default="all")
    p.add_argument("--pairs", type=int, default=8)
    p.add_argument("--warmups", type=int, default=2)
    p.add_argument("--reverse", action="store_true", help="Start with grouped bands")
    args = p.parse_args()
    if args.pairs < 2 or args.pairs % 2 or args.warmups < 1 or args.seconds < 1:
        p.error("use an even number of pairs and positive warmups and seconds")
    if args.device == "mps" and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        p.error("disable MPS fallback")

    torch.set_num_threads(args.threads)
    torch.manual_seed(1234)
    cfg = yaml.load(args.config.read_text(), Loader=ConfigLoader)
    assert cfg["model"]["num_stems"] == 53
    stems = cfg["training"]["instruments"]
    ids = [stems.index("piano")] if args.heads == "piano" else None
    x = (0.05 * torch.randn(1, 2, args.seconds * 44100)).to(args.device)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    models = []
    for grouped in (False, True):
        model = BSRoformer(**cfg["model"], grouped_bands=grouped)
        model.load_state_dict(state, strict=True)
        models.append(model.eval().to(args.device))

    def sync():
        if args.device == "mps":
            torch.mps.synchronize()

    print("torch", torch.__version__, "threads", torch.get_num_threads(), "device", args.device,
          "seconds", args.seconds, "heads", args.heads, "params", sum(p.numel() for p in model.parameters()),
          flush=True)
    measurements = []
    max_error = 0.0
    for i in range(-args.warmups, args.pairs):
        order = [1, 0] if (i % 2) ^ args.reverse else [0, 1]
        outputs = {}
        row = {}
        for arm in order:
            sync()
            start = time.time()
            before = time.perf_counter()
            result = models[arm](x, active_stem_ids=ids)
            sync()
            ms = 1000 * (time.perf_counter() - before)
            row["grouped" if arm else "ordinary"] = [ms, start, time.time()]
            outputs[arm] = result
            del result
        # Check all reconstructed waveforms, outside the timing interval.
        a, b = outputs[0], outputs[1]
        assert a.shape == b.shape == (1, 1 if ids else 53, 2, x.shape[-1])
        error = (a - b).abs().amax().item()
        if not error <= 1e-5:
            raise AssertionError(f"max absolute error {error}")
        max_error = max(max_error, error)
        print(json.dumps({"pair": i, **row, "error": error}), flush=True)
        if i >= 0:
            measurements.append(row)
        del a, b, outputs

    a, b = [[r[k][0] for r in measurements] for k in ["ordinary", "grouped"]]
    diff = [x - y for x, y in zip(a, b)]
    median = statistics.median
    print(json.dumps(dict(ordinary_ms=median(a), grouped_ms=median(b),
                          paired_ms=median(diff), wins=sum(d > 0 for d in diff),
                          pairs=len(a), max_absolute_error=max_error,
                          first_order_ms=median(diff[::2]), reverse_order_ms=median(diff[1::2]))))


if __name__ == "__main__":
    main()
