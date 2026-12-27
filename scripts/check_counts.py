"""Compare the prepared SHHS recordings with the official lists and with the counts printed in the paper."""
import csv, sys
from pathlib import Path
import numpy as np
C = ("W", "N1", "N2", "N3", "REM")
PAPER = {5463: (1497385, 206008, 2221265, 735702, 796846), 5791: (1609066, 217404, 2396336, 739228, 817295)}
rows = [r for r in csv.DictReader(open("data/shhs/records.private.csv")) if r["status"] == "ok"]
want = {}
for s in ("train", "eval", "test"):
    for line in open(f"splits/{s}_list.txt"):
        name, n = line.split()
        want[int("".join(c for c in Path(name).name if c.isdigit()))] = (int(n), s)
five = [r for r in rows if r["five"] == "1"]
same = sum(int(r["epochs"]) == want[i][0] for i, r in enumerate(five, 1))
print(f"five stages: {len(five)} recordings, {same} with the official number of epochs")
for n, part in ((5463, five), (5791, rows)):
    t = np.array([sum(int(r[c]) for r in part) for c in C])
    print(n, "ours", len(part), t.tolist(), t.sum(), "| paper", sum(PAPER[n]), "| ours - paper", (t - PAPER[n]).tolist())
few = [r for r in rows if r["five"] != "1"]
kinds = {}
for r in few:
    k = "+".join(c for c in C if int(r[c]))
    kinds.setdefault(k, []).append([int(r[c]) for c in C])
for k, v in sorted(kinds.items(), key=lambda x: -len(x[1])):
    print("stages present:", k, len(v), v if len(v) < 6 else "")
