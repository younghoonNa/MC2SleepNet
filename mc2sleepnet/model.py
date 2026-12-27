"""MC2SleepNet (arXiv 2502.17470): a CNN on the raw signal, a Transformer on the spectrogram, joined over 21 epochs.

Shapes: B windows, L = 21 epochs, 3000 samples per epoch, 29 x 129 spectrogram, D = 128 features.
"""
import math

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn


class Gather(torch.autograd.Function):
    """Rows of all cards, in the order of the ranks; the backward pass adds up the gradients of all cards."""

    @staticmethod
    def forward(ctx, x):
        ctx.n = len(x)
        parts = [torch.empty_like(x) for _ in range(dist.get_world_size())]
        dist.all_gather(parts, x.contiguous())
        return torch.cat(parts)

    @staticmethod
    def backward(ctx, g):
        g = g.contiguous().clone()
        dist.all_reduce(g)
        return g[dist.get_rank() * ctx.n:][: ctx.n]


class ChannelGate(nn.Module):
    def __init__(self, c, reduction=16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(c, c // reduction), nn.ReLU(), nn.Linear(c // reduction, c))

    def forward(self, x):
        return x * torch.sigmoid(self.mlp(x.mean(2))).unsqueeze(2)


class RawCNN(nn.Module):
    """Five blocks (2, 2, 3, 3, 3 convolutions, kernel 3) with pooling by 5 between them, as in SleePyCo (MIT licence)."""

    def __init__(self, channels=(64, 128, 192, 256, 256), layers=(2, 2, 3, 3, 3)):
        super().__init__()
        blocks, c0 = [], 1
        for i, (c, n) in enumerate(zip(channels, layers)):
            part = [nn.MaxPool1d(5, ceil_mode=True)] if i else []
            for k in range(n):
                part += [nn.Conv1d(c0, c, 3, padding=1), nn.BatchNorm1d(c)]
                part += [ChannelGate(c)] if k == n - 1 else []
                part += [nn.PReLU()]
                c0 = c
            blocks.append(nn.Sequential(*part))
        self.blocks = nn.Sequential(*blocks)

    def forward(self, x):                                   # (N, 3000) -> (N, 5, 128)
        x = self.blocks(x.unsqueeze(1)).transpose(1, 2)
        return F.max_pool1d(x, 2)                           # width 2 over the 256 channels


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.out = (nn.Linear(dim, dim, bias=False) for _ in range(4))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, y):
        split = lambda t: t.unflatten(-1, (self.heads, -1)).transpose(1, 2)
        z = F.scaled_dot_product_attention(split(self.q(x)), split(self.k(y)), split(self.v(y)))
        return self.drop(self.out(z.transpose(1, 2).flatten(2)))


class Layer(nn.Module):
    """Post-norm Transformer layer; with cross=True a second attention reads the other modality."""

    def __init__(self, dim=128, heads=8, hidden=1024, dropout=0.1, cross=False):
        super().__init__()
        self.self_attn, self.norm1 = Attention(dim, heads, dropout), nn.LayerNorm(dim)
        if cross:
            self.cross_attn, self.norm3 = Attention(dim, heads, dropout), nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim), nn.Dropout(dropout))
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x, other=None):
        x = self.norm1(x + self.self_attn(x, x))
        if other is not None:
            x = self.norm3(x + self.cross_attn(x, other))
        return self.norm2(x + self.ff(x))


class Positions(nn.Module):
    def __init__(self, dim, length=512):
        super().__init__()
        t = torch.arange(length).unsqueeze(1)
        f = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        pe = torch.zeros(length, dim)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(t * f), torch.cos(t * f)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        return x + self.pe[: x.size(1)]


class SpectrogramTransformer(nn.Module):
    def __init__(self, dim=128, bins=129, depth=4, dropout=0.1):
        super().__init__()
        self.resize = nn.Sequential(nn.Conv1d(bins, dim, 1), nn.BatchNorm1d(dim), nn.PReLU())
        self.pos = Positions(dim)
        self.layers = nn.ModuleList(Layer(dim, dropout=dropout) for _ in range(depth))

    def forward(self, s):                                   # (N, 129, 29) -> (N, 29, 128)
        z = self.pos(self.resize(s).transpose(1, 2))
        for layer in self.layers:
            z = layer(z)
        return z


class EpochAttention(nn.Module):
    """Attention pooling over the T feature vectors of one epoch."""

    def __init__(self, dim=128, size=128):
        super().__init__()
        self.w, self.e = nn.Linear(dim, size), nn.Linear(size, 1, bias=False)

    def forward(self, z):
        return (self.e(torch.tanh(self.w(z))).softmax(1) * z).sum(1)


class Backbone(nn.Module):
    """One modality, one epoch -> one feature vector. The head is used only to train the backbone by itself."""

    def __init__(self, kind, dim=128, classes=5):
        super().__init__()
        self.kind = kind
        self.net = RawCNN() if kind == "raw" else SpectrogramTransformer(dim)
        self.attn = EpochAttention(dim)
        self.head = nn.Linear(dim, classes)

    def forward(self, x):
        return self.attn(self.net(x))


def mlp(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Dropout(0.1), nn.Linear(b, c))


class MC2SleepNet(nn.Module):
    def __init__(self, dim=128, depth=4, classes=5, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.raw, self.spec = Backbone("raw", dim), Backbone("spec", dim)
        self.proj_raw = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.proj_spec = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.mask_raw, self.mask_spec = (nn.Parameter(torch.randn(dim) * 0.02) for _ in range(2))
        self.pos = Positions(dim)
        self.seq_raw = nn.ModuleList(Layer(dim, cross=True) for _ in range(depth))
        self.seq_spec = nn.ModuleList(Layer(dim, cross=True) for _ in range(depth))
        self.head_raw, self.head_spec, self.head = mlp(dim, dim, classes), mlp(dim, dim, classes), mlp(2 * dim, dim, classes)

    def epochs(self, x, s):
        """(B, L, 3000), (B, L, 129, 29) -> two (B, L, D) feature sequences."""
        b, l = x.shape[:2]
        return self.raw(x.flatten(0, 1)).unflatten(0, (b, l)), self.spec(s.flatten(0, 1)).unflatten(0, (b, l))

    def info_nce(self, a, b, gather=False):
        """Raw and spectrogram features of the same epoch attract; the other windows of the batch are the negatives.
        gather=True takes the negatives from the windows of all cards, not only from this one."""
        a = F.normalize(self.proj_raw(a.float()), dim=-1)                      # (B, L, D)
        b = F.normalize(self.proj_spec(b.float()), dim=-1)
        all_a, all_b, shift = a, b, 0
        if gather and dist.is_initialized():
            (all_a, all_b), shift = Gather.apply(torch.stack([a, b], 1)).unbind(1), dist.get_rank() * len(a)
        t = (torch.arange(len(a), device=a.device) + shift).expand(a.size(1), -1).flatten()
        one = lambda q, k: F.cross_entropy((q.transpose(0, 1) @ k.permute(1, 2, 0) / self.temperature).flatten(0, 1), t)
        return (one(a, all_b) + one(b, all_a)) / 2

    def sequence(self, a, b, mask_ratio=0.0):
        """Cross-masking: masked features of one modality are recovered with the unmasked sequence of the other."""
        def hide(z, token):
            if not mask_ratio:
                return z
            n = round(z.size(1) * mask_ratio)
            m = torch.rand(z.shape[:2], device=z.device).argsort(1) < n
            return torch.where(m.unsqueeze(-1), token.to(z.dtype), z)
        full_a, full_b = self.pos(a), self.pos(b)
        ta, tb = self.pos(hide(a, self.mask_raw)), self.pos(hide(b, self.mask_spec))
        for layer in self.seq_raw:
            ta = layer(ta, full_b)
        for layer in self.seq_spec:
            tb = layer(tb, full_a)
        return self.head(torch.cat([ta, tb], -1)), self.head_raw(ta), self.head_spec(tb)

    def forward(self, x, s):
        return self.sequence(*self.epochs(x, s))[0]
