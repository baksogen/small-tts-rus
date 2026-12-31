"""Russian synthesis engine for the small-tts architecture.

Uses g2p.P (46 phones) and the matrices A (5N+5, 44), U (40, 44), O (41, 40),
H (3N+18, 18) trained by train_ru/fit.py.  Mirrors tts.py's plan/predict/
spectrum/phrase/frames/speak pipeline with Russian-specific dims and pitch ref.
"""

import pathlib

import numpy as np

import g2p
from g2p import P, V

N = len(P)
PITCH_REF = 120.0

A = U = O = H = None

phones = g2p.phones


def load_weights(path=None):
    global A, U, O, H
    if path is None:
        path = pathlib.Path(__file__).resolve().parent / "build" / "weights.npz"
    with np.load(path) as w:
        A = w["A"].astype(int).tolist()
        U = w["U"].astype(int).tolist()
        O = w["O"].astype(int).tolist()
        H = w["H"].astype(int).tolist()


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def tanh(x):
    return 2 / (1 + 2.718281828 ** (-2 * x)) - 1


def plan(ws, punc):
    ps = g2p.phones(ws)
    spans, pitch, beats = [], [], []
    for i, (c, b, e, s, last, weak, peak, j) in enumerate(ps):
        l = ps[i - 1][0] if i else 0
        d = len(ps) - 1 - i
        r = ps[i + 1][0] if d else 0
        q = punc == "?"
        g = (
            b, e, s, last, weak, peak, j == 0, i / len(ps) - 0.5,
            1 / (1 + i * 0.4), 1 / (1 + d * 0.4), d < 3, q, q / (1 + d * 0.3),
            P[c] in V, 1,
        )
        h = [
            tanh((x + y + z + dot(g, t)) / 16)
            for x, y, z, *t in zip(H[c], H[N + l], H[2 * N + r], *H[3 * N : -3])
        ]
        logdur, a, u = [dot(h, k) / 16 for k in H[-3:]]
        n = max(7, min(47, round(16 * 2 ** (logdur / 1.7) * (1 - 0.14 * weak) + 1.5)))
        spans.append((l, c, r, b, e, s, n, weak))
        if peak and not weak:
            beats.append((len(pitch) + n * 0.47, (1j ** (j * 1.38)).real))
        pitch.extend(a + (u - a) * ((k + 0.5) / n - 0.26) * 2 for k in range(n))

    size = len(pitch)
    if not size:
        return spans, pitch
    for _ in range(3):
        x = pitch[:1] * 6 + pitch + pitch[-1:] * 6
        pitch = [sum(x[j : j + 13]) / 13 for j in range(size)]
    for j, y in beats:
        for k in range(max(0, int(j) - 61), min(size, int(j) + 62)):
            pitch[k] += (0.18 + 0.41 * y) * 2.71828 ** (-((k - j) / 25) ** 2)
    return spans, pitch


def predict(l, c, r, b, e, s, d, t):
    rows = (A[c], A[N + c], A[2 * N + c], A[3 * N + l], A[4 * N + r], *A[5 * N :])
    h = [
        tanh(
            (
                x + y * t + w * t * t + u * (1 - t) ** 2 / 4 + v * (1 + t) ** 2 / 4
                + 0.65 * (b * a + e * f + s * g) + d * m + j
            )
            * 2.2 / 15
        )
        for x, y, w, u, v, a, f, g, m, j in zip(*rows)
    ]
    h = [tanh(dot(row, h) * 1.45 / 15) for row in U]
    return [dot(row, h) * 1.7 / 15 for row in O]


VOICELESS = set("ptkfswcxPTKFSXCW")

# Calibrated against the TeraTTS dataset: per-band log2 EQ and output gain.
EQ = [1.0886, 0.5313, 0.2098, 0.2174, 0.2482, 0.0964, -0.1242, -0.2287, -0.0965, 0.1078, 0.1621, 0.0907, 0.0106, -0.0057, -0.0045, 0.0157, 0.1012, 0.1777, 0.122, 0.0007, -0.0181, 0.0972, 0.2551, 0.3255, 0.3285, 0.3216, 0.2556, 0.0881, 0.4015, 0.2656, 0.1549, -0.0105, 0.1106, 0.6471, -0.1127, 0.2447, 0.1437, -0.3273, -0.3367, 0.4448]
OUT_GAIN = 0.454166
CONTOUR = {"?": 25.0, ",": 14.0}  # default 16.0 for statements


def spectrum(c, t, s, out):
    v = 0 if c in VOICELESS else min(1, max(0, (out[0] / 7 + 0.5) * 1.14 - 0.066)) * 0.85
    x = [
        a - min((i + 1) * 0.39 + 1.75, 6.3) + EQ[i]
        for i, a in enumerate(out[1:])
    ]
    return v, x, (sum(4**a for a in x) ** 0.5 + 0.3) ** (-0.15)


def phrase(ws, punc):
    spans, pitch = plan(ws, punc)
    i = 0
    for l, c, r, b, e, s, n, weak in spans:
        g, j = n / 17, 0
        while g < 0.7:
            g *= 2
            j -= 1
        while g > 1.4:
            g /= 2
            j += 1
        d = 0.46 * (j + 2.88539 * (g - 1) / (g + 1))
        for k in range(n):
            t = (k + 0.5) / n
            left = len(pitch) - i
            f = PITCH_REF - 1 + pitch[i] * 20 + 4 * (1j ** (i * 0.036)).imag
            f += max(0, 1 - left / 69) ** 1.6 * CONTOUR.get(punc, 16.0)
            v, x, rms = spectrum(
                P[c], t, s, predict(l, c, r, b, e, s, d, t * 2 - 1)
            )
            rms *= 0.87 + 0.19 * (1j ** (i * 0.029)).imag**2
            rms *= 1 - 0.24 * weak + 0.094 * pitch[i] + 0.1 * s
            yield min(300, max(60, f)), v, x, rms * (1 - 0.55 * max(0, 1 - left / 32) ** 2)
            i += 1


_SMOOTH_KERNEL = (
    6.691628957263553e-05, 0.0004363490205067883, 0.002215963172596555,
    0.00876430436278587, 0.026995957967298846, 0.06475993660472744,
    0.12098748976534904, 0.17603575888479037, 0.199474647864745,
    0.17603575888479037, 0.12098748976534904, 0.06475993660472744,
    0.026995957967298846, 0.00876430436278587, 0.002215963172596555,
    0.0004363490205067883, 6.691628957263553e-05,
)


def _smooth_frames(frs):
    n = len(frs)
    if n < 2:
        return frs
    out = []
    for i in range(n):
        acc = [0.0] * 40
        for k, wk in enumerate(_SMOOTH_KERNEL):
            j = i + k - 8
            if j < 0:
                j = 0
            elif j >= n:
                j = n - 1
            xj = frs[j][2]
            for b in range(40):
                acc[b] += wk * xj[b]
        f = frs[i]
        out.append((f[0], f[1], acc, f[3]))
    return out


def frames(text):
    pause = (183, 0, None, 0)
    yield from [pause] * 20
    found = False
    for ws, punc in g2p.phrases(text):
        found = True
        yield from _smooth_frames(list(phrase(ws, punc)))
        yield from [pause] * (31 if punc in ",;:" else 57)
    if not found:
        raise ValueError("expected Russian text or digits")


# 256-point FFT. Reuse the bit reversal and twiddles for every frame.
rev = [int(f"{i:08b}"[::-1], 2) for i in range(256)]
stages = [[1j ** (i * 2 / n) for i in range(n)] for n in (1, 2, 4, 8, 16, 32, 64, 128)]
window = [(1j ** (i / 128)).imag for i in range(256)]


def fft(x):
    y = [x[i] for i in rev]
    for roots in stages:
        n = len(roots)
        for j in range(0, 256, 2 * n):
            for i, z in enumerate(roots, j):
                a, b = y[i], z * y[i + n]
                y[i], y[i + n] = a + b, a - b
    return y


def bands():
    edges = [*range(0, 3201, 100), 3500, 3800, 4150, 4600, 5200, 5900, 6700, 7600, 8000]
    i = 0
    for j in range(129):
        f = 16000 * j / 256
        while edges[i + 1] < f:
            i += 1
        a = (f - edges[i]) / (edges[i + 1] - edges[i])
        yield i, 1 - a, a, 0.998 - min(0.31, 0.30 * (f / 3500) ** 2) - 0.54 * min(1, (f / 4800) ** 2)


bins = list(bands())


def filter_frame(w, prev, x, nxt, v):
    x = [a * 0.30 + b * 0.4 + c * 0.30 for a, b, c in zip(prev or x, x, nxt or x)]
    x = [x[0] - 2] + x + [x[-1] - 1.6]
    g = [x[i] * l + x[i + 1] * h for i, l, h, _ in bins]
    # Fold the real cepstrum to get a minimum-phase filter.
    cep = fft(g + g[-2:0:-1])
    env = fft([cep[0] / 256] + [m.real / 128 for m in cep[1:128]] + [cep[128] / 256] + [0] * 127)
    sig = fft([a * b for a, b in zip(window, w)])
    band = [0]
    for i in range(1, 129):
        a, b = sig[i], sig[-i].conjugate()
        q = bins[i][3] * v**0.73
        band.append(((a + b) * q**0.5 - 1j * (a - b) * (1 - q) ** 0.5) * 2 ** env[i])
    return fft(band + [h.conjugate() for h in band[-2:0:-1]])


def speak(text):
    """Return signed 16-bit little-endian mono PCM at 16 kHz for Russian text."""
    z, phase, step = 123, 0, 1
    w, y = [0j] * 128, [0.0] * 256
    buf = []
    out = bytearray()
    for f, v, x, r in frames(text):
        buf = (buf + [(f, v, x, r)])[-4:]
        for _ in range(80):
            z = z * 48271 % 2147483647
            w.append((z / 1073741824 - 1) * 1.73205j)
            phase += f / 16000
            if phase >= step:
                phase -= step
                step = 1 + 0.008 * (z / 1073741824 - 1)
                t = phase * 16000 / f
                a = (16000 / f) ** 0.5 * (0.90 + 0.20 * z / 2147483648)
                w[-1] += a * (1 - t)
                w[-2] += a * t
        if len(buf) < 3:
            continue
        _, v, x, r = buf[-3]
        if x:
            cur = filter_frame(w, buf[0][2], x, buf[-2][2], v)
            for i, a in enumerate(window):
                y[i] += a * cur[-i].real * r * 80 / 256**2
        for a in y[:80]:
            a *= 1.74 * OUT_GAIN
            a = min(0.995, max(-0.995, a / (1 + 0.18 * a * a)))
            out.extend(int(a * 31700).to_bytes(2, "little", signed=True))
        y = y[80:] + [0.0] * 80
        w = w[80:]
    return bytes(out)


def save(pcm, prefix="voice_ru"):
    def u32(n):
        return n.to_bytes(4, "little")

    header = (
        b"RIFF" + u32(len(pcm) + 36) + b"WAVEfmt " + u32(16) + b"\x01\0\x01\0"
        + u32(16000) + u32(32000) + b"\x02\0\x10\0data" + u32(len(pcm))
    )
    i = 0
    while True:
        name = prefix + (str(i) if i else "") + ".wav"
        try:
            with open(name, "xb") as fh:
                fh.write(header)
                fh.write(pcm)
            return name
        except FileExistsError:
            i += 1
