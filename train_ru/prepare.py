"""Prepare Russian teacher targets (build/labels.npz) from audio and G2P.

Requires torch/transformers for the wav2vec2 forced-alignment model and
scipy/numpy for audio analysis.
"""

import argparse
import csv
import pathlib
import time

import numpy as np

import g2p
import teacher

ROOT = pathlib.Path(__file__).resolve().parents[1]
TRAIN_RU = pathlib.Path(__file__).resolve().parent
MANIFEST = TRAIN_RU / "manifest.csv"
AUDIO = TRAIN_RU / "audio"
BUILD = TRAIN_RU / "build"

AUDIO_OFFSET = 0.0  # leading silence is accounted via phrase start time


def load_model():
    import torch
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    name = "jonatasgrosman/wav2vec2-large-xlsr-53-russian"
    processor = Wav2Vec2Processor.from_pretrained(name)
    model = Wav2Vec2ForCTC.from_pretrained(name)
    model.eval()
    if torch.cuda.is_available():
        model = model.to("cuda")
    return processor, model


def word_phone_durations(pphones, letter_intervals):
    """Distribute letter durations to phones using origins; returns phone durations (s)."""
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
        # fallback: equal split of word span
        span = sum(max(0.0, e - s) for s, e in letter_intervals.values())
        durs = [span / len(durs)] * len(durs)
    return durs


def process_line(processor, model, text, wav_path):
    """Return list of phrase dicts with phones and per-phone targets."""
    x = teacher.load_audio16(wav_path)
    plist = list(g2p.phrases(text))
    if not plist:
        return []
    words_flat = []
    for ws, _ in plist:
        words_flat.extend(ws)
    char_intervals, mapping, frame_sec = teacher.align_line(
        model, processor, x, words_flat
    )
    # letter intervals per word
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
        ph_features = g2p.phones(ws)
        # collect per-phone start/end times and durations
        phone_times = []
        durations = []
        for w in ws:
            pphones = g2p.analyze_word(w)
            wint = word_letters[wi]
            if not pphones or not wint:
                wi += 1
                continue
            durs = word_phone_durations(pphones, wint)
            word_start = min(s for s, e in wint.values())
            t = word_start
            for d in durs:
                phone_times.append((t, t + d))
                durations.append(d * 200.0)  # 5 ms frames
                t += d
            wi += 1
        if not phone_times:
            continue
        assert len(phone_times) == len(ph_features), (
            len(phone_times),
            len(ph_features),
        )
        n = len(ph_features)
        # Sample 9 relative positions per phone using absolute phone times
        rel = np.linspace(0.06, 0.94, 9)
        idx = np.empty((n, 9), dtype=int)
        for pi, (s, e) in enumerate(phone_times):
            times = s + max(0.0, e - s) * rel
            idx[pi] = np.clip(np.rint(times / 0.005).astype(int), 0, T - 1)

        pitch_vals = hz[idx]
        voiced_vals = voiced_frames[idx]
        spec_vals = spec[idx]

        phrases_out.append(
            {
                "phones": np.array(ph_features, dtype=np.float32),
                "duration": np.array(durations, dtype=np.float32),
                "pitch": pitch_vals.astype(np.float32),
                "voiced": voiced_vals.astype(bool),
                "spectrum": spec_vals.astype(np.float32),
                "question": np.full(n, punc == "?", dtype=bool),
            }
        )
    return phrases_out


def prepare(split_filter=None, limit=None):
    rows = list(csv.DictReader(MANIFEST.open(encoding="utf-8")))
    if split_filter:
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
        phrases = process_line(
            processor, model, row["text"], AUDIO / row["file"]
        )
        for ph in phrases:
            for k in keys:
                data[k].append(ph[k])
            data["phrase"].append(
                np.full(len(ph["phones"]), phrase_idx, dtype=np.float32)
            )
            phrase_idx += 1
        if (ri + 1) % 20 == 0 or ri + 1 == len(rows):
            print(
                f"{ri + 1}/{len(rows)} lines, {phrase_idx} phrases, "
                f"{time.time() - t0:.1f}s",
                flush=True,
            )
    out = {}
    for k in keys:
        out[k] = np.concatenate(data[k])
    out["phrase"] = np.concatenate(data["phrase"])
    out["phones"] = out["phones"].astype(np.float32)
    BUILD.mkdir(parents=True, exist_ok=True)
    out_path = BUILD / (
        "labels_test.npz" if split_filter == "test" else "labels.npz"
    )
    np.savez(out_path, **out)
    print("saved", out_path, "phones", len(out["duration"]), "phrases", phrase_idx)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()
    prepare(args.split, args.limit)
