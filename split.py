"""Write disjoint relative-path manifests without moving images."""
import argparse
import os
import random
from pathlib import Path

from iisr.data import files


def main():
    p = argparse.ArgumentParser()
    p.add_argument("m3fd")
    p.add_argument("roadscene")
    p.add_argument("--out", type=Path, default=Path("splits"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-count", type=int, default=10)
    args = p.parse_args()
    rng = random.Random(args.seed)
    m, r = files(args.m3fd), files(args.roadscene)
    rng.shuffle(m)
    rng.shuffle(r)
    end = 20 + args.val_count
    if args.val_count < 1 or len(m) <= end or len(r) < 20:
        p.error("Need a positive validation count, >20+val_count M3FD and >=20 RoadScene images")
    groups = {"train": m[end:], "val": m[20:end], "m3fd": m[:20], "roadscene": r[:20]}
    paths = [path.resolve() for group in groups.values() for path in group]
    if len(paths) != len(set(paths)):
        p.error("Duplicate image paths in splits")
    args.out.mkdir(parents=True, exist_ok=False)
    for name, group in groups.items():
        with (args.out / f"{name}.txt").open("w", encoding="utf8") as f:
            for path in group:
                try:
                    entry = Path(os.path.relpath(path, args.out))
                except ValueError:  # Windows drives differ
                    entry = path.resolve()
                print(entry.as_posix(), file=f)


if __name__ == "__main__":
    main()
