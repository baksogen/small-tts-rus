"""Evaluate planned duration/pitch against English teacher targets on test paragraphs."""

import csv
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT), str(ROOT / "train_ru")):
    if p not in sys.path:
        sys.path.insert(0, p)

import g2p_en  # noqa: E402
import tts_ru  # noqa: E402

MANIFEST = HERE / "manifest.csv"
LABELS_TEST = HERE / "build" / "labels_test.npz"


def evaluate():
    labels = np.load(LABELS_TEST)
    dur_t = labels["duration"]
    pitch_t = labels["pitch"]
    voiced_t = labels["voiced"]
    phrase_ids = labels["phrase"].astype(int)
    rows = [r for r in csv.DictReader(MANIFEST.open(encoding="utf-8")) if r["split"] == "test"]
    errors = []
    voiced_errors = []
    pi = 0
    for row in rows:
        for ws, mark in g2p_en.phrases(row["text"]):
            n = len(g2p_en.phones(ws))
            if n == 0:
                pi += 1
                continue
            mask = phrase_ids == pi
            duration = dur_t[mask]
            pitch = pitch_t[mask]
            voiced = voiced_t[mask]
            spans, _ = tts_ru._en_plan(ws, mark)
            lengths = np.array([span[6] for span in spans])
            if len(lengths) != n:
                pi += 1
                continue
            errors.extend(5 * np.abs(lengths - duration))
            frames = np.array([frame[0] for frame in tts_ru._en_phrase(ws, mark)])
            curves = np.split(frames, lengths.cumsum()[:-1])
            predicted = np.stack(
                [
                    np.interp(np.linspace(0.06, 0.94, 9), (np.arange(m) + 0.5) / m, curve)
                    for m, curve in zip(lengths, curves, strict=True)
                ]
            )
            if predicted.shape == pitch.shape:
                voiced_errors.extend((np.abs(predicted - pitch)[voiced]).tolist())
            pi += 1
    print(f"duration MAE {np.mean(errors):.2f} ms ({len(errors)} phones)")
    print(f"pitch MAE {np.mean(voiced_errors):.2f} Hz ({len(voiced_errors)} voiced points)")


if __name__ == "__main__":
    evaluate()
