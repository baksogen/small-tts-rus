"""Train the Russian timing/pitch network and spectrum network.

Adapted from train/fit.py for the 46-phone Russian alphabet (g2p.P).
Matrices: A (5n+5, 44), U (44, 40) -> stored (40, 44), O (40, 41) -> stored (41, 40),
H (3n+18, 18).
"""

import pathlib

import numpy as np

import g2p
from g2p import P, V

N = len(P)
PITCH_REF = 120.0
PITCH_SCALE = 14.0

BUILD = pathlib.Path(__file__).resolve().parent / "build"


def ids(symbols):
    return np.array([P.index(c) for c in symbols])


def features(data):
    phone, begin, end, stress, last, weak, peak, word = data["phones"].T
    phrase = data["phrase"].astype(int)
    question = data["question"]
    center = phone.astype(int)
    left = np.r_[0, center[:-1]] * (phrase == np.r_[-1, phrase[:-1]])
    right = np.r_[center[1:], 0] * (phrase == np.r_[phrase[1:], -1])
    size = np.bincount(phrase)[phrase]
    rows = np.arange(len(phone))
    pos = rows - np.maximum.accumulate((left == 0) * rows)
    remaining = size - 1 - pos

    context = np.zeros((len(phone), 3 * N), "f")
    context[rows, center] = context[rows, left + N] = context[rows, right + 2 * N] = 1
    x = np.column_stack(
        (
            context,
            begin,
            end,
            stress,
            last,
            weak,
            peak,
            word == 0,
            pos / size - 0.5,
            1 / (1 + pos * 0.4),
            1 / (1 + remaining * 0.4),
            remaining < 3,
            question,
            question / (1 + remaining * 0.3),
            np.isin(center, ids(V)),
            np.ones(len(phone)),
        )
    )
    return x.astype("f"), (left, center, right)


class Optimizer:
    """Adam with a fixed random order for snapping weights onto the integer grid."""

    def __init__(self, params, scales, limit, rng):
        self.params = params
        self.scales = scales
        self.limit = limit
        self.moments = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        self.order = [
            rng.permutation(p.size).reshape(p.shape) / p.size for p in params
        ]

    def freeze(self, fraction):
        self.free = [rank >= fraction for rank in self.order]
        for p, step, mask in zip(self.params, self.scales, self.free):
            p[~mask] = np.rint(p[~mask] / step) * step

    def update(self, grads, rate, decay):
        for i, (p, g) in enumerate(zip(self.params, grads)):
            m, v = self.moments[i]
            g += p * decay
            m *= 0.9
            m += 0.1 * g
            v *= 0.99
            v += 0.01 * g * g
            p -= rate * self.free[i] * m / (1e-6 + np.sqrt(v))
            bound = self.limit * self.scales[i]
            np.clip(p, -bound, bound, out=p)

    def quantize(self):
        return [
            np.rint(p / step).astype("i1") for p, step in zip(self.params, self.scales)
        ]


def prosody(x, data):
    rng = np.random.default_rng(804)
    pitch, duration, voiced = data["pitch"], data["duration"], data["voiced"]
    targets = np.stack(
        (
            np.log2(duration / 16) * 1.7,
            (pitch[:, 1:4].mean(1) - PITCH_REF) / PITCH_SCALE,
            (pitch[:, 5:8].mean(1) - PITCH_REF) / PITCH_SCALE,
        ),
        axis=1,
    )
    w = rng.normal(0, 0.16, (x.shape[1], 18)).astype("f")
    out = rng.normal(0, 0.16, (18, 3)).astype("f")
    opt = Optimizer([w, out], [1 / 16, 1 / 16], 31, rng)
    weights = np.array([2.1, 0.72, 0.72], "f")
    for i in range(8500):
        progress = i / 8500
        if i % 100 == 0:
            opt.freeze(max(0, 2 * progress - 1) ** 0.75)
        batch = rng.integers(0, len(x), size=240)
        hidden = np.tanh(x[batch] @ w)
        error = hidden @ out - targets[batch]
        grad = error * weights / np.sqrt(1 + error * error * 0.7)
        grad[:, 1:] *= 0.6 + 0.4 * voiced[batch, 4:5]
        back = (grad @ out.T) * (1 - hidden * hidden)
        opt.update(
            [x[batch].T @ back, hidden.T @ grad],
            0.009 * (1 - progress) ** 0.65 + 0.0001,
            0.014,
        )
    a, b = opt.quantize()
    return np.vstack((a, b.T))


def acoustic_inputs(x, context, duration):
    """Sample the same quadratic phone features as the Russian predict()."""
    left, center, right = context
    t = np.arange(-0.8, 0.81, 0.4, dtype="f")
    frames = np.zeros((len(center), 5, 5 * N + 5), "f")
    i, j = np.arange(len(center))[:, None], np.arange(5)
    for index, value in [
        (center, 1),
        (N + center, t),
        (2 * N + center, t * t),
        (3 * N + left, (1 - t) ** 2 / 4),
        (4 * N + right, (1 + t) ** 2 / 4),
    ]:
        frames[i, j, index[:, None]] = value
    frames[:, :, -5:-2] = x[:, None, 3 * N : 3 * N + 3] * 0.65
    frames[:, :, -2] = np.log2(duration[:, None] / 17) * 0.46
    frames[:, :, -1] = 1
    return frames


def acoustic_targets(data):
    """(N, 5, 41): channel 0 voicing target, channels 1..40 log2 bands + offset."""
    voiced = data["voiced"][:, ::2].astype("f")
    spec = data["spectrum"][:, ::2, :]
    offset = np.minimum(np.arange(1, 41) * 0.39 + 1.75, 6.3)
    band = spec + offset
    ch0 = 7.0 * (voiced - 0.5)
    return np.concatenate((ch0[:, :, None], band), axis=2).astype("f")


def acoustic(x, context, data):
    rng = np.random.default_rng(3254)
    center = context[1]
    inputs = acoustic_inputs(x, context, data["duration"])
    targets = acoustic_targets(data)
    scales = np.array([2.2, 1.45, 1.7], "f") / 15
    w = rng.normal(0, 0.2, (5 * N + 5, 44)).astype("f")
    u = rng.normal(0, 0.2, (44, 40)).astype("f")
    out = rng.normal(0, 0.2, (40, 41)).astype("f")
    params = [w, u, out]
    prob = np.bincount(center)[center] ** -0.61
    batches = rng.choice(len(center), size=(30000, 78), p=prob / prob.sum())
    opt = Optimizer(params, scales, 15, rng)
    # Output channel weights: channel 0 (voicing) and low frequency bands
    chan_w = np.ones(41, "f")
    chan_w[:26] = 1.22
    chan_w[0] = 1.6
    for i, batch in enumerate(batches):
        progress = i / len(batches)
        if i % 80 == 0:
            frac = 0.0 if progress < 0.5 else (progress - 0.5) / 0.5
            opt.freeze(frac ** 0.85)
        rate = (0.01 * (1 - progress) ** 0.65 + 0.0001) * (
            1 - 0.39 * (i % 80 / 80)
        )
        xx = inputs[batch].reshape(-1, 5 * N + 5)
        h = np.tanh(xx @ w)
        b = np.tanh(h @ u)
        pred = b @ out
        error = pred - targets[batch].reshape(-1, 41)
        grad = error * chan_w / np.sqrt(1 + (error / 1.75) ** 2)
        delta = error[:, 2:] - error[:, 1:-1]
        grad[:, 2:] += 0.64 * delta
        grad[:, 1:-1] -= 0.64 * delta
        db = (grad @ out.T) * (1 - b * b)
        dh = (db @ u.T) * (1 - h * h)
        opt.update([xx.T @ dh, h.T @ db, b.T @ grad], rate, 0.016)
        if (i + 1) % 5000 == 0:
            print("acoustic step", i + 1, flush=True)
    a, b, c = opt.quantize()
    return a, b.T, c.T


if __name__ == "__main__":
    with np.load(BUILD / "labels.npz") as labels:
        data = dict(labels)
    x, context = features(data)
    h = prosody(x, data)
    print("prosody done", flush=True)
    a, u, o = acoustic(x, context, data)
    np.savez(BUILD / "weights.npz", A=a, U=u, O=o, H=h)
    print(
        "saved weights",
        BUILD / "weights.npz",
        "A", a.shape, "U", u.shape, "O", o.shape, "H", h.shape,
    )
