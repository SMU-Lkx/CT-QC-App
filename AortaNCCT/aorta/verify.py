"""Validate a transferred bundle, then strictly load each selected architecture."""
import argparse
import csv
import gc
import json
from pathlib import Path

from . import __doc__ as package_description


def inventory(folder):
    with (folder / "manifest.csv").open(encoding="utf-8-sig") as stream:
        entries = list(csv.DictReader(stream))
    if len(entries) != 33 or len({row["path"] for row in entries}) != len(entries):
        raise ValueError("Unexpected checkpoint inventory")
    for row in entries:
        relative = Path(row["path"]).relative_to("weights")
        if ".." in relative.parts:
            raise ValueError("Invalid model path")
        path = folder / relative
        if not path.is_file() or path.stat().st_size != int(row["bytes"]):
            raise ValueError(f"Missing or truncated file: {relative}")
    print(f"Found {len(entries)} model files", flush=True)


def validate(weights, names):
    import torch
    from .models import CTA, WHOLE, NNUNET, build, nnunet_predictor
    torch.set_num_threads(2)
    for name in names or CTA + WHOLE + NNUNET:
        if name in NNUNET:
            predictor = nnunet_predictor(name, weights, torch.device("cpu"))
            del predictor
        else:
            model = build(name, weights)
            if any(param.is_meta for param in model.parameters()):
                raise ValueError(f"{name}: uninitialized parameter")
            if name == "C1":
                heads = json.loads((weights / "cta/C1/probe_both.json").read_text())
                if [len(h["coef"]) for h in heads] != [1, 3]:
                    raise ValueError("Invalid C1 logistic regression heads")
            del model
        print(f"{name} loaded", flush=True)
        gc.collect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=package_description)
    parser.add_argument("--weights", type=Path, default=Path(__file__).resolve().parents[1] / "weights")
    parser.add_argument("--load", action="store_true")
    parser.add_argument("models", nargs="*")
    args = parser.parse_args()
    inventory(args.weights)
    if args.load or args.models:
        validate(args.weights, args.models)
