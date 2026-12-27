"""MC2SleepNet: automatic sleep stage classification from one EEG channel (arXiv 2502.17470)."""
__version__ = "1.1.1"
__all__ = ["stage_edf", "stage_array", "Night", "STAGES"]


def __getattr__(name):                                        # loaded when used, so that single modules stay light
    if name in __all__:
        from . import stage
        return getattr(stage, name)
    raise AttributeError(f"module 'mc2sleepnet' has no attribute {name!r}")
