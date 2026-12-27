"""Train MC2SleepNet in the three steps of the paper.

    python train.py backbone --kind raw  --out runs/raw          # one epoch -> stage, CNN alone
    python train.py backbone --kind spec --out runs/spec         # one epoch -> stage, Transformer alone
    python train.py pretrain --raw runs/raw --spec runs/spec --mask 0.5 --out runs/pre   # InfoNCE + cross-masking
    python train.py finetune --init runs/pre --out runs/fine     # backbones frozen, no masking
    python train.py test --init runs/fine                        # confusion matrix on the test nights

Several cards: torchrun --nproc_per_node 4 train.py ...  (--batch windows on every card; the validation nights are shared out)
"""
import argparse, json, os, time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from mc2sleepnet.data import Nights
from mc2sleepnet.metrics import by_night, confusion, scores
from mc2sleepnet.model import Backbone, MC2SleepNet
from mc2sleepnet.signal import augment, augment_spec, spectrogram

L, MID = 21, 10
FILES = {"acc": "best.pt", "mf1": "best_mf1.pt", "loss": "best_loss.pt"}   # one model for each way of choosing on the validation nights
RANK, WORLD, LOCAL = (int(os.environ.get(k, d)) for k, d in (("RANK", 0), ("WORLD_SIZE", 1), ("LOCAL_RANK", 0)))


class Bank:
    """Signals of one split on --store (the training nights need 45 GB as float32), batches on the GPU."""

    def __init__(self, a, split, share=False):
        n = Nights(a.data, a.splits, split, a.limit)
        if share and WORLD > 1:                             # consecutive nights, one part per card
            cut = np.linspace(0, len(n.start) - 1, WORLD + 1).astype(int)[RANK: RANK + 2]
            n.keep(*n.start[cut])
        self.nights, self.dev, self.y = n, a.device, n.y.to(a.device)
        if a.store == "cpu" and len(n.x) == 1:
            self.x = torch.from_numpy(n.x[0])               # stays on the disk, read when needed
            return
        self.x = torch.empty((len(n.y), 3000), dtype=torch.from_numpy(n.x[0][:0]).dtype if len({x.dtype for x in n.x}) == 1 else torch.float16, device=a.store)
        at = 0
        for x in n.x:
            for k in range(0, len(x), 200000):
                part = torch.from_numpy(x[k: k + 200000])
                self.x[at: at + len(part)] = part.to(a.store)
                at += len(part)

    def signal(self, i):
        return self.x[i.to(self.x.device)].to(self.dev, non_blocking=True).float()


class Scale:
    """Mean and SD of each spectrogram bin over random training epochs."""

    def __init__(self, bank=None, saved=None):
        if saved:
            self.m, self.s = (saved[k].to(bank) for k in ("m", "s"))
            return
        i = torch.randint(0, len(bank.y), (20000,), device=bank.dev, generator=torch.Generator(bank.dev).manual_seed(0))
        z = torch.cat([spectrogram(bank.signal(j)) for j in i.split(1000)])
        self.m, self.s = z.mean((0, 2)).view(-1, 1), z.std((0, 2)).view(-1, 1)

    def __call__(self, x):
        return (spectrogram(x) - self.m) / self.s

    def state(self):
        return {"m": self.m.cpu(), "s": self.s.cpu()}


def amp(a):
    return torch.autocast(a.device.split(":")[0], dtype=torch.bfloat16)


@torch.no_grad()
def predict(a, model, scale, bank, size=2048):
    """Log-probabilities. Backbone: (epochs, 5). Whole model: every window of 21 epochs, (windows, 21, 5)."""
    model.eval()
    parts = []
    with amp(a):
        for i in torch.arange(len(bank.y), device=a.device).split(size):
            x = bank.signal(i)
            if isinstance(model, Backbone):
                parts.append(model.head(model(x if model.kind == "raw" else scale(x))).float().log_softmax(-1))
            else:
                parts.append(torch.stack([model.raw(x), model.spec(scale(x))], 1).float())
        z = torch.cat(parts)
        if isinstance(model, Backbone):
            return z, None
        first = torch.from_numpy(bank.nights.windows(L)).to(a.device)
        step = torch.arange(L, device=a.device)
        out = [model.sequence(*z[f.unsqueeze(1) + step].unbind(2))[0].float().log_softmax(-1) for f in first.split(4096)]
    return torch.cat(out), first


def gather(c):
    if WORLD == 1:
        return c
    t = torch.from_numpy(c).to(f"cuda:{LOCAL}" if dist.get_backend() == "nccl" else "cpu")
    dist.all_reduce(t)
    return t.cpu().numpy()


def judge(bank, z, first, every=False, nights=False):
    """Centre: one prediction per window, as in the paper. All: probabilities of the 21 windows that cover an epoch are added.
    nights=True gives one confusion matrix for each night, else their sum."""
    y, night = bank.y, torch.bucketize(torch.arange(len(bank.y), device=z.device), torch.from_numpy(bank.nights.start[1:]).to(z.device), right=True)

    def table(at, guess):
        n = len(bank.nights.start) - 1
        c = torch.bincount((night[at] * 5 + y[at]) * 5 + guess, minlength=n * 25).view(n, 5, 5).cpu().numpy()
        if nights and WORLD > 1:
            parts = [None] * WORLD
            dist.all_gather_object(parts, c)
            return np.concatenate(parts)
        return c if nights else gather(c.sum(0))

    everything = torch.arange(len(y), device=z.device)
    if first is None:
        return {"centre": table(everything, z.argmax(-1))}
    out = {"centre": table(first + MID, z[:, MID].argmax(-1))}
    if every:
        total = torch.zeros(len(y), 5, device=z.device)
        for k in range(L):
            total.index_add_(0, first + k, z[:, k].exp())
        out["all"] = table(everything, total.argmax(-1))
    return out


def show(c):
    s = scores(c)
    return f"acc {100 * s['acc']:.2f} mf1 {100 * s['mf1']:.2f} kappa {s['kappa']:.3f} f1 " + " ".join(f"{100 * v:.1f}" for v in s["f1"])


def val_loss(bank, z, first):
    """Cross-entropy over all epochs (backbone) or over all positions of all windows (whole model)."""
    y = bank.y if first is None else bank.y[first.unsqueeze(1) + torch.arange(L, device=z.device)]
    t = torch.stack([-z.gather(-1, y.unsqueeze(-1)).double().sum(), torch.tensor(float(y.numel()), device=z.device, dtype=torch.double)])
    if WORLD > 1:
        dist.all_reduce(t)
    return float(t[0] / t[1])


def load(path, dev, pick="acc"):
    return torch.load(Path(path) / FILES[pick], map_location=dev, weights_only=True)


class Job(nn.Module):
    """One training loss; the whole computation sits in forward so that DistributedDataParallel can follow it."""

    def __init__(self, a, model):
        super().__init__()
        self.model, self.step, self.mask, self.contrast, self.gather = model, a.step, a.mask, a.contrast, a.gather
        self.weight = (1.0, 1.0, 1.0) if a.step == "finetune" else (a.w_fused, a.w_raw, a.w_spec)
        self.net = model if a.step == "backbone" else model.epochs
        if a.compile:
            self.net = torch.compile(self.net)

    def forward(self, x, s, y):
        m = self.model
        if self.step == "backbone":
            return F.cross_entropy(m.head(self.net(x if m.kind == "raw" else s)).float(), y)
        with torch.set_grad_enabled(self.step == "pretrain"):
            p, q = self.net(x, s)
        parts = m.sequence(p, q, self.mask if self.step == "pretrain" else 0.0)
        loss = sum(w * F.cross_entropy(o.float().flatten(0, 1), y.flatten()) for w, o in zip(self.weight, parts))
        if self.step == "pretrain" and self.contrast:
            with torch.autocast(x.device.type, enabled=False):
                loss = loss + self.contrast * m.info_nce(p, q, self.gather)
        return loss


def fit(a):
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    out = Path(a.out)
    if RANK == 0:
        out.mkdir(parents=True, exist_ok=True)
        (out / "args.json").write_text(json.dumps({**vars(a), "cards": WORLD}, indent=1))
    train, val = Bank(a, "train"), Bank(a, "val", share=True)
    whole, frozen = a.step != "backbone", a.step == "finetune"
    if whole:
        model = MC2SleepNet(temperature=a.temperature).to(a.device)
        if a.init:
            kept = load(a.init, a.device, a.pick)
            model.load_state_dict(kept["model"])
            scale = Scale(a.device, kept["scale"])
        else:
            scale = Scale(train)
            for name in ("raw", "spec"):
                if getattr(a, name):
                    getattr(model, name).load_state_dict(load(getattr(a, name), a.device)["model"])
        idle = [model.raw.head, model.spec.head]            # heads of the backbone step, not used here
        if frozen:
            idle += [model.raw, model.spec]
        if frozen or not a.contrast:
            idle += [model.proj_raw, model.proj_spec]
        for q in idle:
            q.requires_grad_(False)
        if frozen or not a.mask:
            model.mask_raw.requires_grad_(False), model.mask_spec.requires_grad_(False)
    else:
        model, scale = Backbone(a.kind).to(a.device), Scale(train)
    opt = torch.optim.Adam([q for q in model.parameters() if q.requires_grad], lr=a.lr, weight_decay=a.decay, fused=a.device != "cpu")
    begin, best, wait, spent = 0, {k: -float("inf") for k in FILES}, 0, 0
    if a.resume and (out / "last.pt").exists():
        kept = torch.load(out / "last.pt", map_location=a.device, weights_only=True)
        model.load_state_dict(kept["model"]), opt.load_state_dict(kept["opt"])
        scale, begin, best, wait, spent = Scale(a.device, kept["scale"]), kept["step"], kept["best"], kept["wait"], kept["seconds"]
        if not isinstance(best, dict):                      # a run started before the three choices were kept
            best = {"acc": best, "mf1": -float("inf"), "loss": -float("inf")}
    job = Job(a, model)
    if WORLD > 1:
        job = nn.parallel.DistributedDataParallel(job, device_ids=None if a.device == "cpu" else [LOCAL], gradient_as_bucket_view=True)
    first = torch.from_numpy(train.nights.windows(L)).to(a.device) if whole else None
    span = torch.arange(L, device=a.device)
    torch.manual_seed(1000 * (a.seed + 1) + RANK + 100000 * begin)
    seen, t0 = 0.0, time.time()
    for step in range(begin + 1, a.steps + 1):
        job.train()
        if frozen:
            model.raw.eval(), model.spec.eval()
        if whole:
            i = first[torch.randint(0, len(first), (a.batch,), device=a.device)].unsqueeze(1) + span
        else:
            i = torch.randint(0, len(train.y), (a.batch * L,), device=a.device)
        x, y = train.signal(i.flatten()), train.y[i]
        with torch.no_grad():
            s = scale(x)
            if a.step == "pretrain" and not a.no_augment:
                x, s = augment(x), augment_spec(s)
        with amp(a):
            loss = job(x.unflatten(0, i.shape), s.unflatten(0, i.shape), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        seen += loss.detach()
        if step % a.every == 0 or step == a.steps:
            if WORLD > 1:
                for q in model.buffers():                   # batch-norm statistics of card 0 for everyone
                    dist.broadcast(q, 0)
            z, windows = predict(a, model, scale, val)
            r = {**scores(judge(val, z, windows)["centre"]), "loss": val_loss(val, z, windows)}
            now_best = [k for k in FILES if (-r[k] if k == "loss" else r[k]) > best[k]]
            best.update({k: -r[k] if k == "loss" else r[k] for k in now_best})
            wait = 0 if "acc" in now_best else wait + 1
            if RANK == 0:
                now = round(spent + time.time() - t0)
                line = {"step": step, "loss": round(float(seen) / (step % a.every or a.every), 4), "acc": r["acc"], "mf1": r["mf1"], "kappa": r["kappa"], "val_loss": round(r["loss"], 5), "seconds": now}
                with open(out / "log.jsonl", "a") as f:
                    f.write(json.dumps(line) + "\n")
                print(line, flush=True)
                state = {"model": model.state_dict(), "scale": scale.state(), "step": step}
                files = [(FILES[k][:-3], {**state, "val": {q: r[q] for q in FILES}}) for k in now_best]
                for name, z in files + [("last", {**state, "opt": opt.state_dict(), "best": best, "wait": wait, "seconds": now})]:
                    torch.save(z, out / f"{name}.tmp")
                    (out / f"{name}.tmp").replace(out / f"{name}.pt")
            seen = 0.0
            if wait >= a.patience:
                break
    if RANK == 0:
        (out / "DONE.json").write_text(json.dumps({"best_val": {**best, "loss": -best["loss"]}, "steps": step, "seconds": round(spent + time.time() - t0)}))


def test(a):
    bank = Bank(a, a.split, share=True)
    for pick, file in FILES.items():
        if not (Path(a.init) / file).exists():
            continue
        kept = load(a.init, a.device, pick)
        kind = None if "mask_raw" in kept["model"] else ("raw" if any(k.startswith("net.blocks") for k in kept["model"]) else "spec")
        model = (Backbone(kind) if kind else MC2SleepNet()).to(a.device)
        model.load_state_dict(kept["model"])
        res = judge(bank, *predict(a, model, Scale(a.device, kept["scale"]), bank), every=True, nights=True)
        if RANK:
            continue
        out = {"step": kept["step"], "data": a.data, "split": a.split}
        for k, c in res.items():
            t = c.sum(0)
            print(a.name, k, show(t), "n", int(t.sum()), f"| chosen by {pick}, step {kept['step']}", flush=True) if a.name else print(k, show(t), "n", int(t.sum()), f"| chosen by {pick}, step {kept['step']}", flush=True)
            out[k] = {**scores(t), "nights": len(c), "by_night": by_night(c[c.sum((1, 2)) > 0]), "confusion": t.tolist()}
        tag = (f"_{a.name}" if a.name else "") + ("" if pick == "acc" else f"_{pick}")
        (Path(a.init) / f"TEST{tag}.json").write_text(json.dumps(out, indent=1))
        np.savez(Path(a.init) / f"NIGHTS{tag}.npz", **res)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("backbone", "pretrain", "finetune", "test"))
    p.add_argument("--kind", choices=("raw", "spec"))
    p.add_argument("--data", default="data/shhs", help="prepared folder, or several with commas")
    p.add_argument("--split", default="test", help="test: which nights to score")
    p.add_argument("--name", default="", help="test: label of the result files, for scores on another cohort")
    p.add_argument("--splits", default="splits")
    p.add_argument("--out")
    p.add_argument("--init")
    p.add_argument("--pick", choices=tuple(FILES), default="acc", help="which model of --init to start fine-tuning from")
    p.add_argument("--raw")
    p.add_argument("--spec")
    p.add_argument("--mask", type=float, default=0.5)
    p.add_argument("--contrast", type=float, default=1.0)
    p.add_argument("--temperature", type=float, default=0.07)
    p.add_argument("--w-raw", type=float, default=1.0)
    p.add_argument("--w-spec", type=float, default=0.1)
    p.add_argument("--w-fused", type=float, default=0.1)
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--batch", type=int, help="windows on each card; 32 if not given, fine-tuning takes the value of its --init run")
    p.add_argument("--gather", action="store_true", help="contrastive negatives from all cards")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--decay", type=float, default=1e-5)
    p.add_argument("--steps", type=int, default=200000)
    p.add_argument("--every", type=int, default=500)
    p.add_argument("--patience", type=int, default=100, help="validations without a better accuracy")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="first nights of each split only, for a quick check")
    p.add_argument("--device", default="cuda")
    p.add_argument("--store", default=None, help="where the signals are kept: cuda (default) or cpu")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--resume", action="store_true", help="go on from last.pt in --out")
    a = p.parse_args()
    if a.batch is None:
        before = Path(a.init or "") / "args.json"
        a.batch = json.loads(before.read_text())["batch"] if a.step == "finetune" and before.exists() else 32
    if WORLD > 1:
        dist.init_process_group("gloo" if a.device == "cpu" else "nccl")
        if a.device != "cpu":
            torch.cuda.set_device(LOCAL)
            a.device = f"cuda:{LOCAL}"
    a.store = a.device if a.store in (None, "cuda") else a.store
    test(a) if a.step == "test" else fit(a)
    if WORLD > 1:
        dist.destroy_process_group()
