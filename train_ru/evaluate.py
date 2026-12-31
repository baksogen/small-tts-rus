"""Compare planned duration and pitch to Russian teacher targets on test phrases."""

import argparse
import csv
import pathlib

import numpy as np

import engine
import g2p

ROOT = pathlib.Path(__file__).resolve().parent
MANIFEST = ROOT / "manifest.csv"
LABELS_TEST = ROOT / "build" / "labels_test.npz"


def evaluate(model):
    labels = np.load(LABELS_TEST)
    dur_t = labels["duration"]
    pitch_t = labels["pitch"]
    voiced_t = labels["voiced"]
    phrase_ids = labels["phrase"].astype(int)

    rows = [
        r for r in csv.DictReader(MANIFEST.open(encoding="utf-8"))
        if r["split"] == "test"
    ]
    errors = []
    voiced_errors = []
    pi = 0
    for row in rows:
        for ws, mark in g2p.phrases(row["text"]):
            n = len(g2p.phones(ws))
            if n == 0:
                pi += 1
                continue
            mask = phrase_ids == pi
            duration = dur_t[mask]
            pitch = pitch_t[mask]
            voiced = voiced_t[mask]
            spans, _ = model.plan(ws, mark)
            lengths = np.array([span[6] for span in spans])
            if len(lengths) != n:
                pi += 1
                continue
            errors.extend(5 * np.abs(lengths - duration))

            frames = np.array([frame[0] for frame in model.phrase(ws, mark)])
            curves = np.split(frames, lengths.cumsum()[:-1])
            predicted = np.stack(
                [
                    np.interp(
                        np.linspace(0.06, 0.94, 9),
                        (np.arange(m) + 0.5) / m,
                        curve,
                    )
                    for m, curve in zip(lengths, curves, strict=True)
                ]
            )
            if predicted.shape == pitch.shape:
                voiced_errors.extend((np.abs(predicted - pitch)[voiced]).tolist())
            pi += 1
    print(f"duration MAE {np.mean(errors):.2f} ms ({len(errors)} phones)")
    print(f"pitch MAE {np.mean(voiced_errors):.2f} Hz ({len(voiced_errors)} voiced points)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=None, help="weights.npz path")
    args = parser.parse_args()
    engine.load_weights(args.weights)
    evaluate(engine)
