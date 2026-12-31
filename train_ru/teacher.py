"""Extract Russian teacher targets from synthesized WAVs.

Uses a Russian wav2vec2 CTC model for character-level forced alignment,
YIN pitch tracking and 40-band log2 spectral envelopes.

Produces the same per-phone target format as train/teacher.py:
duration (5ms frames), pitch Hz (N,9), voiced (N,9), spectrum log2 (N,9,40).
"""

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly

import g2p

HOP = 80            # 5 ms at 16 kHz
WIN = 256           # 16 ms analysis window (matches tts.py)
SPECTRUM_OFFSET = -2.0
PITCH_REF = 100.0
PITCH_SCALE = 14.0
MIN_VOICED_HZ = 60
MAX_VOICED_HZ = 320

_WINDOW = np.sin(np.pi * np.arange(WIN) / WIN).astype(np.float32)
_FREQS = np.array(
    [*range(100, 3201, 100), 3500, 3800, 4150, 4600, 5200, 5900, 6700, 7600],
    dtype=np.float64,
)
_BINS_F = np.arange(129) * 16000 / 256


def load_audio16(path):
    sr, x = wavfile.read(str(path))
    if x.dtype == np.int16:
        x = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32:
        x = x.astype(np.float32) / 2147483648.0
    elif x.dtype == np.uint8:
        x = (x.astype(np.float32) - 128.0) / 128.0
    else:
        x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != 16000:
        x = resample_poly(x, 16000, sr).astype(np.float32)
    return x.astype(np.float32)


def frame_count(x):
    return max(1, len(x) // HOP)


def rms_track(x):
    T = frame_count(x)
    out = np.empty(T, dtype=np.float32)
    for t in range(T):
        c = t * HOP + HOP // 2
        s0, s1 = max(0, c - HOP), min(len(x), c + HOP)
        seg = x[s0:s1]
        out[t] = np.sqrt(np.mean(seg * seg)) if len(seg) else 0.0
    return out


def spectrum_track(x):
    T = frame_count(x)
    out = np.empty((T, 40), dtype=np.float32)
    for t in range(T):
        c = t * HOP + HOP // 2
        s0 = c - WIN // 2
        fr = np.zeros(WIN, dtype=np.float32)
        a = max(0, s0)
        b = min(len(x), s0 + WIN)
        if a < b:
            fr[a - s0 : b - s0] = x[a:b]
        mag = np.log2(np.abs(np.fft.rfft(fr * _WINDOW)) + 1e-6)
        # Smooth across frequency to get a spectral envelope, not harmonic peaks
        mag = gaussian_filter1d(mag, 2.0)
        out[t] = np.interp(_FREQS, _BINS_F, mag) + SPECTRUM_OFFSET
    out = gaussian_filter1d(out, 1.6, axis=0).astype(np.float32)
    return out


def _yin_frame(fr, sr=16000, fmin=MIN_VOICED_HZ, fmax=MAX_VOICED_HZ, thresh=0.25):
    N = len(fr)
    tau_min = int(sr / fmax)
    tau_max = min(int(sr / fmin), N // 2)
    if tau_max <= tau_min:
        return 0.0
    x = fr.astype(np.float64)
    nfft = 1 << (2 * N - 1).bit_length()
    X = np.fft.rfft(x, nfft)
    r = np.fft.irfft(X * np.conj(X), nfft)[: tau_max + 1]
    cs = np.cumsum(x * x)
    e1 = cs[::-1][: tau_max + 1]
    e2 = np.full(tau_max + 1, cs[-1])
    e2[1:] = cs[-1] - cs[:-1][:tau_max]
    d = np.maximum(e1 + e2 - 2 * r, 0.0)
    d[0] = 0.0
    cm = np.ones_like(d)
    run = 0.0
    for tau in range(1, tau_max + 1):
        run += d[tau]
        cm[tau] = d[tau] * tau / run if run > 0 else 1.0
    for tau in range(tau_min, tau_max):
        if cm[tau] < thresh and cm[tau] <= cm[tau + 1] and cm[tau] < cm[tau - 1]:
            return sr / tau
    seg = cm[tau_min:tau_max]
    tau = tau_min + int(np.argmin(seg))
    if cm[tau] < 0.45:
        return sr / tau
    return 0.0


def pitch_track(x):
    """Return (hz_smooth, voiced) frame arrays at 5ms hop."""
    T = frame_count(x)
    raw = np.zeros(T, dtype=np.float64)
    win = 640
    for t in range(T):
        c = t * HOP + HOP // 2
        s0 = c - win // 2
        if s0 < 0 or s0 + win > len(x):
            continue
        fr = x[s0 : s0 + win]
        if np.sqrt(np.mean(fr * fr)) < 0.01:
            continue
        raw[t] = _yin_frame(fr)
    voiced = raw > 0
    if voiced.any():
        idx = np.flatnonzero(voiced)
        logf = np.log(raw[idx])
        logf = np.interp(np.arange(T), idx, logf)
        logf = gaussian_filter1d(logf, 3.0)
        hz = np.exp(logf)
    else:
        hz = np.full(T, PITCH_REF, dtype=np.float64)
    return hz.astype(np.float32), voiced


def align_line(model, processor, x, words):
    """Character-level forced alignment for a whole line.

    words: flattened list of words (as produced by g2p.phrases).
    Returns list of char intervals (start_sec, end_sec) and the
    (word_idx, letter_idx) mapping for each char.
    """
    import torch
    import torchaudio

    vocab = processor.tokenizer.get_vocab()
    chars = []
    mapping = []
    for wi, w in enumerate(words):
        if wi > 0:
            if "|" in vocab:
                chars.append("|")
                mapping.append(None)
        for li, ch in enumerate(w.lower()):
            if ch in vocab:
                chars.append(ch)
                mapping.append((wi, li))
    if not chars:
        return [], [], 0.0

    inp = processor(x, sampling_rate=16000, return_tensors="pt")
    device = next(model.parameters()).device
    with torch.no_grad():
        logits = model(inp.input_values.to(device)).logits
    logits = logits.cpu()
    log_probs = torch.log_softmax(logits, dim=-1)
    token_ids = torch.tensor([[vocab[c] for c in chars]], dtype=torch.int32)
    alignment, scores = torchaudio.functional.forced_align(log_probs, token_ids, blank=0)
    path = alignment[0].tolist()
    T = logits.shape[1]
    frame_sec = (len(x) / 16000.0) / T

    # Contiguous runs of non-blank tokens correspond to target chars in order.
    runs = []
    start = None
    cur = None
    for t, tok in enumerate(path):
        if tok == 0:
            if cur is not None:
                runs.append((cur, start, t))
                cur = None
            continue
        if tok != cur:
            if cur is not None:
                runs.append((cur, start, t))
            cur = tok
            start = t
    if cur is not None:
        runs.append((cur, start, T))

    # Align runs to target chars; tolerate CTC merges/skips by token id matching
    intervals = [(0.0, 0.0)] * len(chars)
    ri = 0
    for ci, ch in enumerate(chars):
        tid = vocab[ch]
        if ri < len(runs) and runs[ri][0] == tid:
            _, s, e = runs[ri]
            intervals[ci] = (s * frame_sec, e * frame_sec)
            ri += 1
        else:
            # fallback: search forward a little for matching token
            k = ri
            while k < min(ri + 4, len(runs)) and runs[k][0] != tid:
                k += 1
            if k < len(runs) and runs[k][0] == tid:
                _, s, e = runs[k]
                intervals[ci] = (s * frame_sec, e * frame_sec)
                ri = k + 1
            else:
                # interpolate from neighbors later
                intervals[ci] = None

    # Fill missing intervals by interpolation between known neighbours
    known = [i for i, iv in enumerate(intervals) if iv is not None]
    if not known:
        return [(0.0, 0.0)] * len(chars), mapping, frame_sec
    for i, iv in enumerate(intervals):
        if iv is None:
            prev = max([k for k in known if k < i], default=None)
            nxt = min([k for k in known if k > i], default=None)
            if prev is not None and nxt is not None:
                a = intervals[prev][1]
                b = intervals[nxt][0]
                intervals[i] = (a, max(a, b))
            elif prev is not None:
                a = intervals[prev][1]
                intervals[i] = (a, a + frame_sec)
            else:
                b = intervals[nxt][0]
                intervals[i] = (max(0.0, b - frame_sec), b)

    # Char boundaries: midpoint between previous char end and next char start
    starts = [iv[0] for iv in intervals]
    ends = [iv[1] for iv in intervals]
    bounds = [0.0] * (len(chars) + 1)
    bounds[0] = starts[0]
    for i in range(1, len(chars)):
        bounds[i] = (ends[i - 1] + starts[i]) * 0.5
        bounds[i] = max(bounds[i - 1], bounds[i])
    bounds[len(chars)] = max(ends[-1], bounds[-1] + frame_sec)
    char_intervals = [(bounds[i], bounds[i + 1]) for i in range(len(chars))]

    # Mapping list aligned with chars: mapping[ci] is (word, letter) or None for '|'
    return char_intervals, mapping, frame_sec
