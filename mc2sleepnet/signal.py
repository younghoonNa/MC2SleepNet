"""Spectrogram and augmentations, on whole batches and on the device of the input."""
import math

import torch


def spectrogram(x):
    """(..., 3000) at 100 Hz -> (..., 129, 29) in dB: 2-s Hamming window, 1-s hop, 256-point FFT (XSleepNet settings)."""
    frames = x.float().unfold(-1, 200, 100) * torch.hamming_window(200, periodic=False, device=x.device)
    return 20 * torch.log10(torch.fft.rfft(frames, n=256).abs().clamp_min(1e-6)).transpose(-1, -2)


def augment(x, p=0.5):
    """One of SleePyCo's six augmentations per epoch, chosen at random and then used with probability p. x: (N, 3000)."""
    n, t = x.shape
    kind = torch.randint(0, 6, (n, 1), device=x.device)
    kind = torch.where(torch.rand(n, 1, device=x.device) < p, kind, 6)
    uni = lambda lo, hi: lo + (hi - lo) * torch.rand(n, 1, device=x.device)
    time = torch.arange(t, device=x.device).unsqueeze(0)
    x = torch.where(kind == 0, x * uni(0.5, 2.0), x)                                     # amplitude scale
    x = torch.where(kind == 1, x + uni(-10.0, 10.0), x)                                  # amplitude shift
    x = torch.where(kind == 2, x + uni(0.0, 0.2) * torch.randn_like(x), x)               # noise
    at = time - uni(-300, 300).round().long() * (kind == 3)                              # time shift, zeros outside
    x = x.gather(1, at.clamp(0, t - 1)) * ((at >= 0) & (at < t))
    width = uni(0, 300)
    start = torch.rand(n, 1, device=x.device) * (t - width)
    x = x * ~((time >= start) & (time < start + width) & (kind == 4))                    # zero mask
    f = torch.fft.rfftfreq(t, 0.01, device=x.device).unsqueeze(0)                        # band stop, 2 Hz wide
    centre = uni(0.5, 30.0) + 1.0
    d = f * f - centre * centre
    notch = d.abs() / torch.sqrt(d * d + (2.0 * f) ** 2 + 1e-12)
    return torch.where(kind == 5, torch.fft.irfft(torch.fft.rfft(x) * notch, n=t), x)


def augment_spec(s, sigma=0.2, p=0.5):
    """Random noise only, on normalised spectrograms. s: (N, 129, 29)."""
    use = (torch.rand(s.size(0), 1, 1, device=s.device) < p) * (sigma * torch.rand(s.size(0), 1, 1, device=s.device))
    return s + use * torch.randn_like(s)
