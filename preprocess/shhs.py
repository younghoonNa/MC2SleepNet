"""SHHS visit 1 -> 30-s epochs at 100 Hz, one file per recording.

A Python port of the MATLAB preparation used by XSleepNet / SleepTransformer / L-SeqSleepNet
(github.com/pquochuy/SleepTransformer, shhs/process_and_save_1file.m). Every step keeps the order of the original:

 1. stages from the NSRR XML; EEG (C4-A1), EOG (left minus right) and chin EMG from the EDF
 2. resample to 100 Hz; FIR filters of order 100, forward and backward (EEG, EOG 0.3-40 Hz; EMG above 10 Hz)
 3. drop epochs scored as movement or unknown
 4. if wake is the largest class, trim wake before and after sleep down to the second largest class
 5. N3 and N4 -> N3; mark recordings that do not hold all five stages
 6. drop epochs in which a spectrogram frame of any of the three channels is exactly zero (log -> -inf)

    python preprocess/shhs.py --root /path/to/shhs --out data/shhs --workers 32
"""
import argparse, csv, json, os, re
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
from scipy.signal import filtfilt, firwin, resample_poly

FS, EPOCH = 100, 3000
UNIT = {"mv": 1e3, "v": 1e6}                                  # to microvolts
BAND = firwin(101, [0.3, 40.0], fs=FS, pass_zero=False)
HIGH = firwin(101, 10.0, fs=FS, pass_zero=False)
STAGE = re.compile(r"<EventType>Stages.Stages</EventType>\s*<EventConcept>([0-9a-zA-Z\s|]+)</EventConcept>\s*"
                   r"<Start>([0-9.]+)</Start>\s*<Duration>([0-9.]+)</Duration>")


def read_stages(path):
    text = open(path, newline="", encoding="utf-8", errors="replace").read()
    out, end = [], 0.0
    for concept, start, duration in STAGE.findall(text):
        start, duration = float(start), float(duration)
        if duration % 30:
            raise ValueError("stage length is not a multiple of 30 s")
        out += [int(concept[-1])] * int(duration // 30)
        end = start + duration
    if end / 30 != len(out):
        raise ValueError("stages are not continuous")
    return np.array(out, dtype=np.int64)


def read_edf(path, wanted):
    """Wanted channels in microvolts (names compared without punctuation, as edfread.m does)."""
    with open(path, "rb") as f:
        head = f.read(256)
        ns, records, seconds = int(head[252:256]), int(head[236:244]), float(head[244:252])
        h = f.read(ns * 256)
        raw = np.frombuffer(f.read(), dtype="<i2")
    field = lambda start, width: [h[ns * start + i * width: ns * start + (i + 1) * width].decode("latin1").strip() for i in range(ns)]
    label = [re.sub(r"\W", "", x) for x in field(0, 16)]
    unit = field(96, 8)
    pmin, pmax, dmin, dmax = (np.array(field(s, 8), dtype=float) for s in (104, 112, 120, 128))
    n = np.array(field(216, 8), dtype=int)
    per = int(n.sum())
    records = min(records, raw.size // per) if records > 0 else raw.size // per
    raw = raw[: records * per].reshape(records, per)
    at = np.concatenate([[0], np.cumsum(n)])
    out = {}
    for w in wanted:
        i = label.index(w)
        gain = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
        x = raw[:, at[i]: at[i + 1]].reshape(-1).astype(np.float64)
        out[w] = ((x * gain + (pmax[i] - gain * dmax[i])) * UNIT.get(unit[i].lower(), 1.0), n[i] / seconds)
    return out


def to_100(x, fs):
    fs = int(round(fs))
    if fs == FS:
        return x
    g = np.gcd(fs, FS)
    return resample_poly(x, FS // g, fs // g)


def trim_wake(stages):
    """Slice kept by the original wake trimming, including its off-by-one at the start of sleep."""
    n = len(stages)
    count = np.bincount(stages, minlength=6)
    if count[0] == 0 or count[0] <= count[1:].max():
        return slice(0, n)
    second = count[1:].max()
    change = np.flatnonzero(np.diff((stages == 0).astype(int)) != 0)
    if not len(change):
        return slice(0, n)
    evening = change[0] + 2 if stages[0] == 0 else 0
    morning = n - (change[-1] + 2) + 1
    if evening + morning <= second:
        return slice(0, n)
    remove = evening + morning - second
    return slice(remove, n) if evening > remove else slice(evening, n - (remove - evening))


def zero_frame(epochs):
    """True for epochs with a 2-s spectrogram frame that is exactly zero."""
    z = (epochs.reshape(len(epochs), 30, FS) == 0).all(2)
    return (z[:, 1:] & z[:, :-1]).any(1)


def one(job):
    name, edf, xml, out = job
    row = {"record": name, "status": "ok"}
    try:
        y = read_stages(xml)
        sig = read_edf(edf, ["EEG", "EOGL", "EOGR", "EMG"])
        eeg = filtfilt(BAND, 1.0, to_100(*sig["EEG"]), padlen=300)
        eog = filtfilt(BAND, 1.0, to_100(sig["EOGR"][0] - sig["EOGL"][0], sig["EOGL"][1]), padlen=300)
        emg = filtfilt(HIGH, 1.0, to_100(*sig["EMG"]), padlen=300)
        row["seconds"], row["scored"] = len(eeg) / FS, len(y)
        if not len(eeg) == len(eog) == len(emg) == len(y) * EPOCH:
            row["status"] = "length"
            return row
        x, o, m = (s.reshape(-1, EPOCH) for s in (eeg, eog, emg))
        keep = (y >= 0) & (y <= 5)
        row["unknown"] = int((~keep).sum())
        x, o, m, y = x[keep], o[keep], m[keep], y[keep]
        s = trim_wake(y)
        row["trimmed"] = len(y) - len(range(*s.indices(len(y))))
        x, o, m, y = x[s], o[s], m[s], y[s]
        y = np.array([0, 1, 2, 3, 3, 4])[y]
        row["five"] = int(len(np.unique(y)) == 5)
        bad = zero_frame(x) | zero_frame(o) | zero_frame(m)
        row["zero"] = int(bad.sum())
        x, y = x[~bad], y[~bad]
        row["epochs"] = len(y)
        row.update({k: int(v) for k, v in zip(("W", "N1", "N2", "N3", "REM"), np.bincount(y, minlength=5))})
        if out:
            np.savez(Path(out) / f"{name}.npz", x=x.astype(np.float32), y=y.astype(np.int8))
    except Exception as e:
        row["status"] = f"{type(e).__name__}: {e}"
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, help="folder that holds polysomnography/")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dry", action="store_true", help="count epochs only, write no signals")
    a = p.parse_args()
    psg, out = Path(a.root) / "polysomnography", Path(a.out)
    (out / "npz").mkdir(parents=True, exist_ok=True)
    jobs = [(f.stem, f, psg / "annotations-events-nsrr/shhs1" / f"{f.stem}-nsrr.xml", None if a.dry else out / "npz")
            for f in sorted((psg / "edfs/shhs1").glob("*.edf"))]
    jobs = jobs[: a.limit] if a.limit else jobs
    rows = []
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap(one, jobs, chunksize=2), 1):
            rows.append(r)
            if i % 200 == 0 or i == len(jobs):
                print(i, "/", len(jobs), flush=True)
    names = ["record", "status", "seconds", "scored", "unknown", "trimmed", "five", "zero", "epochs", "W", "N1", "N2", "N3", "REM"]
    with open(out / "records.private.csv", "w", newline="") as f:
        w = csv.DictWriter(f, names)
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if r["status"] == "ok"]
    for title, part in (("all usable recordings", ok), ("recordings with all five stages", [r for r in ok if r["five"]])):
        print(title, len(part), json.dumps({k: sum(r[k] for r in part) for k in ("epochs", "W", "N1", "N2", "N3", "REM")}))
    print("not usable:", [r["status"] for r in rows if r["status"] != "ok"])


if __name__ == "__main__":
    main()
