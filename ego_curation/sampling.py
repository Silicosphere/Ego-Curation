import numpy as np
from torchcodec.decoders import VideoDecoder


def _to_float(value) -> float | None:
    """Convert a number or a Fraction-like (numerator/denominator) to float; None if unusable."""
    if value is None:
        return None
    try:
        if hasattr(value, "numerator") and hasattr(value, "denominator"):
            value = float(value.numerator) / float(value.denominator)
        value = float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return value if value > 0 else None


def get_fps(vr: VideoDecoder) -> float:
    """Return the video's frames-per-second from a VideoDecoder's metadata.

    Tries the attribute names used across torchcodec versions (``average_fps``, then the
    older ``frame_rate``), then frame count / duration. Raises instead of guessing: a wrong
    fps silently shifts every window and timestamp.
    """
    md = vr.metadata
    for name in ("average_fps", "frame_rate"):
        fps = _to_float(getattr(md, name, None))
        if fps is not None:
            return fps
    duration = _to_float(getattr(md, "duration_seconds", None))
    num_frames = getattr(md, "num_frames", None)
    if duration is not None and num_frames:
        return float(num_frames) / duration
    raise RuntimeError(
        f"Cannot determine the frame rate from the video metadata: {md!r}"
    )


def sample_indices(start: int, n: int, step: float, num_frames: int) -> np.ndarray:
    """Return *n* frame indices starting at *start*, *step* source frames apart.

    *step* is ``source_fps / sample_fps`` and may be fractional; indices are
    rounded to the nearest frame. Indices past the end of the video repeat the
    last frame.
    """
    idx = start + (np.arange(n) * step + 0.5).astype(int)
    return np.minimum(idx, num_frames - 1)
