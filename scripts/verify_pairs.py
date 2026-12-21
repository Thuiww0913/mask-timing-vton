"""Verify local VITON-HD and Dress Code pair lists against study SHA-256 digests."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "manifests"
DIGESTS = json.loads((MAN / "pair_digests.json").read_text())


def digest(seq):
    return hashlib.sha256(json.dumps(seq, separators=(",", ":")).encode()).hexdigest()


def validate(path, dataset):
    pairs = [line.split() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if dataset == "vitonhd":
        pairs = sorted([row[:2] for row in pairs])
        if len(pairs) != 2032 or digest(pairs) != DIGESTS["vitonhd_pairs"]:
            raise ValueError("Unexpected VITON-HD pairs, check split/version")
        with (MAN / "vitonhd_stratified_300.csv").open() as f:
            subset = [pairs[int(v["row"]) - 1] for v in csv.DictReader(f)]
        if digest([p[0] for p in subset]) != DIGESTS["vitonhd_sample"]:
            raise ValueError("Unexpected stratified sample")
    else:
        upper = [row[:2] for row in pairs if len(row) >= 3 and row[2] == "upper"]
        subset = sorted(upper, key=lambda row: hashlib.sha256(row[0].encode()).digest())[:300]
        if len(upper) != 1800 or digest(subset) != DIGESTS["dresscode_sample"]:
            raise ValueError("Unexpected Dress Code pairs, check split/version")
    return subset


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=["vitonhd", "dresscode"])
    p.add_argument("pairs", type=Path)
    p.add_argument("--save", type=Path, help="Optional path outside the repository to write verified pairs")
    args = p.parse_args()
    subset = validate(args.pairs, args.dataset)
    if args.save:
        if args.save.resolve().is_relative_to(ROOT):
            p.error("Save output pair list outside the repository")
        with args.save.open("x", encoding="utf-8") as f:
            for x, y in subset:
                print(x, y, file=f)
    print(args.dataset, len(subset), "ordered pairs matched")

