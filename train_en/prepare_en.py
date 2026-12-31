"""Prepare English teacher targets (build/labels.npz) from TeraTTS ru_m5 audio.

Uses English wav2vec2 CTC forced alignment (char-level), g2p_en phone origins,
YIN pitch and 40-band log2 spectral envelopes (same targets as train_ru).
"""

import argparse
import csv
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT), str(ROOT / "train_ru")):
    if p not in sys.path:
        sys.path.insert(0, p)

import g2p_en  # noqa: E402
import teacher  # noqa: E402
import tts_ru  # noqa: E402

MANIFEST = HERE / "manifest.csv"
AUDIO = HERE / "audio"
BUILD = HERE / "build"
MODEL = "facebook/wav2vec2-base-960h"


def load_model():
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    processor = Wav2Vec2Processor.from_pretrained(MODEL)
    model = Wav2Vec2ForCTC.from_pretrained(MODEL)
    model.eval()
    if torch.cuda.is_available():
        model = model.to("cuda")
    return processor, model


def align_line_en(model, processor, x, words):
    import torch
    import torchaudio

    raw = processor.tokenizer.get_vocab()
    vocab = {}
    for k, v in raw.items():
        lk = k.lower()
        if lk not in vocab:
            vocab[lk] = v
    chars = []
    mapping = []
    for wi, w in enumerate(words):
        if wi > 0 and "|" in vocab:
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

    intervals = [(0.0, 0.0)] * len(chars)
    ri = 0
    for ci, ch in enumerate(chars):
        tid = vocab[ch]
        if ri < len(runs) and runs[ri][0] == tid:
            _, s, e = runs[ri]
            intervals[ci] = (s * frame_sec, e * frame_sec)
            ri += 1
        else:
            k = ri
            while k < min(ri + 4, len(runs)) and runs[k][0] != tid:
                k += 1
            if k < len(runs) and runs[k][0] == tid:
                _, s, e = runs[k]
                intervals[ci] = (s * frame_sec, e * frame_sec)
                ri = k + 1
            else:
                intervals[ci] = None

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

    starts = [iv[0] for iv in intervals]
    ends = [iv[1] for iv in intervals]
    bounds = [0.0] * (len(chars) + 1)
    bounds[0] = starts[0]
    for i in range(1, len(chars)):
        bounds[i] = max(bounds[i - 1], (ends[i - 1] + starts[i]) * 0.5)
    bounds[len(chars)] = max(ends[-1], bounds[-1] + frame_sec)
    char_intervals = [(bounds[i], bounds[i + 1]) for i in range(len(chars))]
    return char_intervals, mapping, frame_sec


def word_phone_durations(pphones, letter_intervals):
    total_w = {}
    for p in pphones:
        for li, wt in p["origins"]:
            total_w[li] = total_w.get(li, 0.0) + wt
    durs = []
    for p in pphones:
        d = 0.0
        for li, wt in p["origins"]:
            if li in letter_intervals:
                s, e = letter_intervals[li]
                d += max(0.0, e - s) * wt / total_w[li]
        durs.append(d)
    used = set(total_w)
    leftover = sum(
        max(0.0, e - s)
        for li, (s, e) in letter_intervals.items()
        if li not in used and e > s
    )
    tot = sum(durs)
    if tot > 0 and leftover > 0:
        durs = [d + leftover * d / tot for d in durs]
    elif tot <= 0 and durs:
        span = sum(max(0.0, e - s) for s, e in letter_intervals.values())
        durs = [span / len(durs)] * len(durs)
    return durs


def process_line(processor, model, text, wav_path):
    x = teacher.load_audio16(wav_path)
    plist = list(g2p_en.phrases(text))
    if not plist:
        return []
    words_flat = []
    for ws, _ in plist:
        words_flat.extend(ws)
    char_intervals, mapping, frame_sec = align_line_en(model, processor, x, words_flat)
    word_letters = [dict() for _ in words_flat]
    for ci, m in enumerate(mapping):
        if m is not None:
            wi, li = m
            word_letters[wi][li] = char_intervals[ci]

    spec = teacher.spectrum_track(x)
    hz, voiced_frames = teacher.pitch_track(x)
    T = len(hz)

    phrases_out = []
    wi = 0
    for ws, punc in plist:
        ph_features = g2p_en.phones(ws)
        phone_times = []
        durations = []
        for w in ws:
            p_str = g2p_en.read(w)
            origins = g2p_en.word_origins(w, p_str)
            pphones = [{"origins": origins[i]} for i in range(len(p_str))]
            wint = word_letters[wi] if wi < len(word_letters) else {}
            if not pphones or not wint:
                wi += 1
                continue
            durs = word_phone_durations(pphones, wint)
            word_start = min(s for s, e in wint.values())
            t = word_start
            for d in durs:
                phone_times.append((t, t + d))
                durations.append(max(0.0, d * 200.0))
                t += d
            wi += 1
        if not phone_times:
            continue
        if len(phone_times) != len(ph_features):
            # fallback equal split of phrase span
            span = max(e for _, e in phone_times) - min(s for s, _ in phone_times)
            n = len(ph_features)
            t0 = min(s for s, _ in phone_times) if phone_times else 0.0
            d = span / max(1, n) if span > 0 else 0.08
            phone_times = [(t0 + k * d, t0 + (k + 1) * d) for k in range(n)]
            durations = [d * 200.0] * n
        n = len(ph_features)
        rel = np.linspace(0.06, 0.94, 9)
        idx = np.empty((n, 9), dtype=int)
        for pi, (s, e) in enumerate(phone_times):
            times = s + max(0.0, e - s) * rel
            idx[pi] = np.clip(np.rint(times / 0.005).astype(int), 0, T - 1)
        phrases_out.append(
            {
                "phones": np.array(ph_features, dtype=np.float32),
                "duration": np.array(durations, dtype=np.float32),
                "pitch": hz[idx].astype(np.float32),
                "voiced": voiced_frames[idx].astype(bool),
                "spectrum": spec[idx].astype(np.float32),
                "question": np.full(n, punc == "?", dtype=bool),
            }
        )
    return phrases_out


def prepare(split_filter="train", limit=None):
    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8")))
    rows = [r for r in rows if r["split"] == split_filter]
    if limit:
        rows = rows[:limit]
    processor, model = load_model()
    keys = ("phones", "duration", "pitch", "voiced", "spectrum", "question")
    data = {k: [] for k in keys}
    data["phrase"] = []
    phrase_idx = 0
    t0 = time.time()
    for ri, row in enumerate(rows):
        phrases = process_line(processor, model, row["text"], AUDIO / row["file"])
        for ph in phrases:
            for k in keys:
                data[k].append(ph[k])
            data["phrase"].append(np.full(len(ph["phones"]), phrase_idx, dtype=np.float32))
            phrase_idx += 1
        print(f"{ri+1}/{len(rows)} {phrase_idx} phrases {time.time()-t0:.1f}s", flush=True)
    out = {k: np.concatenate(data[k]) for k in keys}
    out["phrase"] = np.concatenate(data["phrase"])
    out["phones"] = out["phones"].astype(np.float32)
    BUILD.mkdir(parents=True, exist_ok=True)
    out_path = BUILD / ("labels_test.npz" if split_filter == "test" else "labels.npz")
    np.savez(out_path, **out)
    print("saved", out_path, "phones", len(out["duration"]), "phrases", phrase_idx)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    prepare(args.split, args.limit)
