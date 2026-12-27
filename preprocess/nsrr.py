"""Other NSRR cohorts -> 30-s epochs of one EEG channel at 100 Hz, prepared as SHHS visit 1 (shhs.py).

    python preprocess/nsrr.py mesa --root /path/to/mesa --out data/mesa --workers 32

What differs from shhs.py: only the EEG is read; all recordings with real sleep staging are kept (also those without N3 or
another stage); recordings scored as sleep or wake only (nothing but W and N2) and those with fewer than 21 epochs are left out.

Split: by person, computed from the person's number (SHA-256), so that everybody with the data gets the same one:
70 % training, 10 % validation, 20 % test. CFS is split by family. SHHS visit 2 follows the official split of visit 1.
"""
import argparse, csv, hashlib, json, re, sys
from collections import Counter
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import shhs as S
import numpy as np
from scipy.signal import filtfilt

NSRR = "polysomnography/annotations-events-nsrr"
# recordings, stage file, person, channel choices (signal, reference or None)
COHORTS = {
    "shhs2": ("polysomnography/edfs/shhs2/*.edf", NSRR + "/shhs2/{}-nsrr.xml", r"shhs2-(\d+)", [("EEG", None)]),
    "mesa": ("polysomnography/edfs/*.edf", NSRR + "/{}-nsrr.xml", r"mesa-sleep-(\d+)", [("EEG3", None)]),
    "mros": ("polysomnography/edfs/visit*/*.edf", NSRR + "/{visit}/{}-nsrr.xml", r"visit\d-(aa\d+)", [("C4", "A1"), ("C4", "M1")]),
    "wsc": ("polysomnography/*-nsrr.edf", None, r"visit\d-(\d+)", [("C3_M2", None), ("C3M2", None), ("C3", "M2")]),
    "cfs": ("polysomnography/edfs/*.edf", NSRR + "/{}-nsrr.xml", r"visit5-(\d+)", [("C4", "M1")]),
    "sof": ("polysomnography/edfs/*.edf", NSRR + "/{}-nsrr.xml", r"visit-8-(\d+)", [("C4", "A1"), ("C4", "M1")]),
    "apples": ("edf/*.edf", "annotations/{}.xml", r"apples-(\d+)", [("C4_M1", None), ("C4M1", None), ("C4", "M1")]),
}


def clock(v):
    for f in ("%H:%M:%S.%f", "%H:%M:%S", "%I:%M:%S.%f %p", "%I:%M:%S %p"):
        try:
            t = datetime.strptime(v.strip(), f)
            return t.hour * 3600 + t.minute * 60 + t.second + t.microsecond / 1e6
        except ValueError:
            pass


def wsc_stages(edf):
    """WSC has two text formats: one row per epoch (stg) or one row per change of stage (allscore). 9 = not scored."""
    with open(edf, "rb") as f:
        h = f.read(256)
    seconds = int(h[236:244]) * float(h[244:252])
    n = int(seconds // 30)
    stem = str(edf)[: -len(".edf")]
    y = np.full(n, 9)
    if Path(stem + ".stg.txt").exists():
        rows = [r.split("\t") for r in open(stem + ".stg.txt", encoding="utf-8-sig", errors="replace").read().splitlines()[1:]]
        codes = [int(r[1]) if len(r) > 1 and r[1].strip().isdigit() else 9 for r in rows if len(r) > 1]
        y[: len(codes)] = [c if c in (0, 1, 2, 3, 4, 5) else 9 for c in codes][:n]
        return y
    name = {"W": 0, "N1": 1, "N2": 2, "N3": 3, "R": 5, "NO STAGE": 9, "MVT": 9}
    begin, marks = clock(h[176:184].decode().replace(".", ":")), {}
    for line in open(stem + ".allscore.txt", encoding="utf-8-sig", errors="replace"):
        if "\tSTAGE - " not in line:
            continue
        at, what = line.rstrip().split("\tSTAGE - ", 1)
        at, what = clock(at), what.strip().upper()
        if what in name and at is not None:
            off = (at - begin) % 86400
            e = int(round(off / 30))
            if off <= seconds + 30 and e < n:
                marks[e] = name[what]
    marks = sorted(marks.items())
    for (a, v), b in zip(marks, [m[0] for m in marks[1:]] + [n]):
        y[a:b] = v
    return y


def share(cohort, unit):
    """0..99 from the person (or family) number."""
    return int(hashlib.sha256(f"{cohort}:{unit}".encode()).hexdigest(), 16) % 100


def part(k):
    return "test" if k < 20 else "val" if k < 30 else "train"


def one(job):
    name, edf, xml, choices, out = job
    row = {"record": name, "status": "ok"}
    try:
        y = S.read_stages(xml) if xml else wsc_stages(edf)
        x = None
        for a, b in choices:
            try:
                sig = S.read_edf(edf, [a, b] if b else [a])
            except ValueError:                                  # channel not in this file
                continue
            x, fs = sig[a][0] - sig[b][0] if b else sig[a][0], float(sig[a][1])
            row["channel"] = f"{a}-{b}" if b else a
            break
        if x is None:
            row["status"] = "no channel"
            return row
        x = filtfilt(S.BAND, 1.0, S.to_100(x, fs), padlen=300)
        n = min(len(x) // S.EPOCH, len(y))
        row["fs"], row["recorded"], row["scored"] = fs, len(x) // S.EPOCH, len(y)
        x, y = x[: n * S.EPOCH].reshape(n, S.EPOCH), y[:n]
        keep = (y >= 0) & (y <= 5)
        row["unknown"] = int((~keep).sum())
        x, y = x[keep], y[keep]
        if len(y) < 21:
            row["status"] = "fewer than 21 epochs"
            return row
        s = S.trim_wake(y)
        row["trimmed"] = len(y) - len(range(*s.indices(len(y))))
        x, y = x[s], np.array([0, 1, 2, 3, 3, 4])[y[s]]
        bad = S.zero_frame(x)
        row["zero"] = int(bad.sum())
        x, y = x[~bad], y[~bad]
        c = np.bincount(y, minlength=5)
        row["epochs"], row["uv"] = len(y), round(float(np.median(x.std(1))), 2) if len(y) else 0
        row.update({k: int(v) for k, v in zip(("W", "N1", "N2", "N3", "REM"), c)})
        if len(y) < 21:
            row["status"] = "fewer than 21 epochs"
        elif c[[1, 3, 4]].sum() == 0:
            row["status"] = "sleep or wake only"
        elif out:
            np.savez(Path(out) / f"{name}.npz", x=x.astype(np.float32), y=y.astype(np.int8))
    except Exception as e:
        row["status"] = f"{type(e).__name__}: {str(e)[:60]}"
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cohort", choices=tuple(COHORTS))
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--families", help="cfs: cfs-visit5-dataset csv")
    p.add_argument("--visit1", help="shhs2: output folder of shhs.py")
    p.add_argument("--splits", default="splits")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    root, out = Path(a.root), Path(a.out)
    pattern, xml, person, choices = COHORTS[a.cohort]
    (out / "npz").mkdir(parents=True, exist_ok=True)
    files = sorted(root.glob(pattern))
    files = files[:: max(1, len(files) // a.limit)] if a.limit else files
    jobs = [(f.stem, f, root / xml.format(f.stem, visit=f.parent.name) if xml else None, choices, None if a.dry else out / "npz") for f in files]
    with Pool(a.workers) as pool:
        rows = pool.map(one, jobs, chunksize=2)
    who = lambda r: re.search(person, r["record"]).group(1)
    split = lambda r: part(share(a.cohort, who(r)))
    if a.cohort == "cfs":
        family = {r["nsrrid"]: r["familyi"] for r in csv.DictReader(open(a.families, encoding="latin1"))}
        split = lambda r: part(share("cfs-family", family[who(r)]))
    if a.cohort == "shhs2":
        first = [r["record"].split("-")[1] for r in csv.DictReader(open(Path(a.visit1) / "records.private.csv")) if r["five"] == "1"]
        known = {}
        for s, f in (("train", "train"), ("val", "eval"), ("test", "test")):
            for line in open(Path(a.splits) / f"{f}_list.txt"):
                known[first[int("".join(c for c in Path(line.split()[0]).name if c.isdigit())) - 1]] = s
        split = lambda r: known.get(who(r)) or part(share("shhs2", who(r)))
    for r in rows:
        r["split"] = split(r) if r["status"] == "ok" else ""
    names = ["record", "status", "split", "channel", "fs", "recorded", "scored", "unknown", "trimmed", "zero", "uv", "epochs", "W", "N1", "N2", "N3", "REM"]
    with open(out / "records.private.csv", "w", newline="") as f:
        w = csv.DictWriter(f, names, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["status"] == "ok"]
    total = lambda q: {"nights": len(q), "people": len({who(r) for r in q}), **{k: sum(r[k] for r in q) for k in ("epochs", "W", "N1", "N2", "N3", "REM")}}
    count = lambda k, q: dict(Counter(str(r[k]) for r in q).most_common())
    summary = {"cohort": a.cohort, "recordings": len(rows), "left_out": count("status", [r for r in rows if r["status"] != "ok"]), "channel": count("channel", ok), "hz": count("fs", ok),
               "median_uv": round(float(np.median([r["uv"] for r in ok])), 1), "all": total(ok), **{s: total([r for r in ok if r["split"] == s]) for s in ("train", "val", "test")}}
    (out / "SUMMARY.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
