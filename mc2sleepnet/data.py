"""All nights of a split in one array; windows of 21 epochs are cut out by index.

    python -m mc2sleepnet.data --data data/shhs                 # SHHS visit 1, split of the official lists
    python -m mc2sleepnet.data --data data/mesa --half          # other cohorts, split written by preprocess/nsrr.py
"""
import csv
from pathlib import Path

import numpy as np
import torch

STAGES = ("W", "N1", "N2", "N3", "REM")


def official(folder, split):
    """File numbers in the official SleepTransformer lists (n0001 is the first recording with all five stages)."""
    name = {"train": "train", "val": "eval", "test": "test"}[split]
    return [int("".join(c for c in Path(line.split()[0]).name if c.isdigit())) for line in open(Path(folder) / f"{name}_list.txt")]


def records(data, splits, split):
    rows = [r for r in csv.DictReader(open(Path(data) / "records.private.csv")) if r["status"] == "ok"]
    if "split" in rows[0]:
        return [r["record"] for r in rows if r["split"] == split]
    names = [r["record"] for r in rows if r["five"] == "1"]
    return [names[i - 1] for i in official(splits, split)]


class Nights:
    """x: list of (epochs, 3000) memory maps, one for each folder; y: labels; start: first epoch of each night.
    data: one folder or several, separated by commas."""

    def __init__(self, data, splits, split, limit=0):
        tag, self.x, y, start, at = f"{split}{limit or ''}", [], [], [0], 0
        for folder in str(data).split(","):
            arrays = Path(folder) / "arrays"
            if not (arrays / f"{tag}_start.npy").exists():
                raise FileNotFoundError(f"run  python -m mc2sleepnet.data --data {folder}  first")
            self.x.append(np.load(arrays / f"{tag}_x.npy", mmap_mode="c"))
            y.append(np.load(arrays / f"{tag}_y.npy").astype(np.int64))
            start += (np.load(arrays / f"{tag}_start.npy")[1:] + at).tolist()
            at = start[-1]
        self.y, self.start = torch.from_numpy(np.concatenate(y)), np.array(start)

    def keep(self, lo, hi):
        """Only epochs lo .. hi, which must be borders of nights."""
        out, at = [], 0
        for x in self.x:
            a, b = max(lo - at, 0), min(hi - at, len(x))
            out += [x[a:b]] if b > a else []
            at += len(x)
        self.x, self.y = out, self.y[lo:hi]
        self.start = self.start[(self.start >= lo) & (self.start <= hi)] - lo

    def windows(self, length=21):
        """First epoch of every window that lies inside one night."""
        return np.concatenate([np.arange(a, b - length + 1) for a, b in zip(self.start[:-1], self.start[1:])])


def build(data, splits, split, limit=0, half=False):
    data, names = Path(data), records(data, splits, split)
    names = names[:limit] if limit else names
    ys = [np.load(data / "npz" / f"{n}.npz")["y"] for n in names]
    start = np.concatenate([[0], np.cumsum([len(y) for y in ys])]).astype(np.int64)
    out = data / "arrays"
    out.mkdir(exist_ok=True)
    tag = f"{split}{limit or ''}"
    x = np.lib.format.open_memmap(out / f"{tag}_x.npy", mode="w+", dtype=np.float16 if half else np.float32, shape=(int(start[-1]), 3000))
    for i, n in enumerate(names):
        x[start[i]: start[i + 1]] = np.load(data / "npz" / f"{n}.npz")["x"]
    x.flush()
    np.save(out / f"{tag}_y.npy", np.concatenate(ys))
    np.save(out / f"{tag}_start.npy", start)
    print(data.name, split, len(names), "nights", int(start[-1]), "epochs", np.bincount(np.concatenate(ys), minlength=5).tolist(), flush=True)


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--splits", default="splits")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--half", action="store_true", help="store 16-bit floats")
    a = p.parse_args()
    for s in ("val", "test", "train"):
        build(a.data, a.splits, s, a.limit, a.half)
