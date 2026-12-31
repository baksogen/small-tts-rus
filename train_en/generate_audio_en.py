"""Generate English audio with the TeraTTS ru_m5 voice (same voice as Russian).

Phrases from train/data/phrases.txt (train) and train/data/test.txt (test) are
grouped into paragraphs to reduce API calls. Output: 44.1 kHz mono 16-bit WAV.
Resumable.
"""
import concurrent.futures
import csv
import json
import pathlib
import re
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "train_en" / "audio"
OUT.mkdir(parents=True, exist_ok=True)
MANIFEST = ROOT / "train_en" / "manifest.csv"
BASE = "https://teratts-tts.hf.space"
VOICE = "ru_m5"
GROUP = 10
TRAIN_PARAS = 40   # 40 x 10 = 400 phrases
TEST_PARAS = 3     # 3 x 10 = 30 phrases


def read_phrases(path):
    return [l.strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def join_phrases(ps):
    out = []
    for i, p in enumerate(ps):
        p = p.strip()
        if not p:
            continue
        if p[-1] not in ".!?":
            p += "."
        if i == 0:
            p = p[0].upper() + p[1:]
        out.append(p)
    return " ".join(out)


def synthesize(text, timeout=300):
    payload = {
        "text": f"<en>{text}</en>",
        "voice": VOICE,
        "diffusion_model": "distilled",
        "stress_mode": "full",
        "duration_scale": 1.0,
    }
    req = urllib.request.Request(
        f"{BASE}/gradio_api/call/v2/synthesize",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        event_id = json.loads(r.read())["event_id"]
    with urllib.request.urlopen(f"{BASE}/gradio_api/call/synthesize/{event_id}", timeout=timeout) as r:
        raw = r.read().decode("utf-8")
    result = None
    for chunk in raw.split("\n\n"):
        event = data = None
        for line in chunk.splitlines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = line[5:].strip()
        if event == "complete" and data:
            result = json.loads(data)
            break
    if not result:
        raise RuntimeError(f"no complete event: {raw[:300]}")
    with urllib.request.urlopen(result[0]["url"], timeout=120) as r:
        return r.read()


def main():
    train_phrases = read_phrases(ROOT / "train" / "data" / "phrases.txt")
    test_phrases = read_phrases(ROOT / "train" / "data" / "test.txt")
    tasks = []
    for split, phrases, nparas in (
        ("train", train_phrases[: TRAIN_PARAS * GROUP], TRAIN_PARAS),
        ("test", test_phrases[: TEST_PARAS * GROUP], TEST_PARAS),
    ):
        for pi in range(nparas):
            group = phrases[pi * GROUP : (pi + 1) * GROUP]
            text = join_phrases(group)
            number = pi + 1
            out = OUT / f"{split}_{number:03d}.wav"
            tasks.append((split, number, text, out))
    rows = []
    todo = []
    for split, number, text, out in tasks:
        rows.append((out.name, text, split))
        if out.exists() and out.stat().st_size > 1000:
            print("skip", out.name, flush=True)
        else:
            todo.append((text, out))

    def process(task):
        text, out = task
        for attempt in range(1, 4):
            try:
                t0 = time.time()
                b = synthesize(text)
                if len(b) < 1000:
                    raise RuntimeError("small")
                tmp = out.with_suffix(".wav.tmp")
                tmp.write_bytes(b)
                tmp.replace(out)
                print(f"ok {out.name} {len(b)} bytes {time.time()-t0:.1f}s", flush=True)
                return True
            except Exception as e:
                print("retry", attempt, out.name, e, flush=True)
                time.sleep(5 * attempt)
        return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        list(ex.map(process, todo))
    with MANIFEST.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "text", "split"])
        w.writerows(rows)
    print("done", len(todo), "generated", flush=True)


if __name__ == "__main__":
    main()
