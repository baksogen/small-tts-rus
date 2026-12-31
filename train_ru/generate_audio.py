"""Generate Russian audio for train_ru data via TeraTTS (Hugging Face Space) Gradio API.

Voice: ru_m5 -> "★ Best: Russian Male 5"
Input must be wrapped in <ru>...</ru> tags for Russian stress processing.
Output: WAV 44.1 kHz mono 16-bit.
"""

import argparse
import concurrent.futures
import json
import pathlib
import re
import sys
import threading
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "train_ru" / "data"
OUT = ROOT / "train_ru" / "audio"
OUT.mkdir(parents=True, exist_ok=True)

BASE = "https://teratts-tts.hf.space"
VOICE = "ru_m5"
DIFFUSION = "distilled"
STRESS = "full"
DURATION_SCALE = 1.0

print_lock = threading.Lock()


def log(*args):
    with print_lock:
        print(*args, flush=True)


def safe_name(text: str) -> str:
    name = re.sub(r"[^\w\s-]", "", text, flags=re.UNICODE)
    name = re.sub(r"\s+", "_", name.strip())
    name = re.sub(r"-+", "_", name)
    name = re.sub(r"_+", "_", name)
    return name[:60] or "phrase"


def synthesize(text: str, timeout: int = 240) -> bytes:
    payload = {
        "text": f"<ru>{text}</ru>",
        "voice": VOICE,
        "diffusion_model": DIFFUSION,
        "stress_mode": STRESS,
        "duration_scale": DURATION_SCALE,
    }
    req = urllib.request.Request(
        f"{BASE}/gradio_api/call/v2/synthesize",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        event_id = json.loads(r.read())["event_id"]

    url = f"{BASE}/gradio_api/call/synthesize/{event_id}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        raw = r.read().decode("utf-8")

    result = None
    for chunk in raw.split("\n\n"):
        event, data = None, None
        for line in chunk.splitlines():
            if line.startswith("event:"):
                event = line[6:].strip()
            elif line.startswith("data:"):
                data = line[5:].strip()
        if event == "complete" and data:
            result = json.loads(data)
            break
    if not result:
        raise RuntimeError(f"no complete event in response: {raw[:500]}")
    audio_url = result[0]["url"]
    with urllib.request.urlopen(audio_url, timeout=120) as r:
        return r.read()


def build_tasks(phrases_file: pathlib.Path, prefix: str, start_number: int = 1):
    lines = [
        l.strip()
        for l in phrases_file.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    tasks = []
    for i, text in enumerate(lines):
        number = start_number + i
        out = OUT / f"{prefix}{number:03d}_{safe_name(text)}.wav"
        if out.exists() and out.stat().st_size > 0:
            log(f"skip {out.name}")
            continue
        tasks.append((text, out))
    return tasks


def process(task, retries=3):
    text, out = task
    for attempt in range(1, retries + 1):
        try:
            data = synthesize(text)
            if len(data) < 1000:
                raise RuntimeError(f"small audio: {len(data)} bytes")
            tmp = out.with_suffix(".wav.tmp")
            tmp.write_bytes(data)
            tmp.replace(out)
            log(f"ok {out.name} ({len(data)} bytes)")
            return True
        except Exception as e:
            log(f"retry {attempt} {text!r}: {e}")
            time.sleep(5 * attempt)
    log(f"FAILED {text!r}")
    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", default="all",
                        choices=["all", "train", "test"])
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    tasks = []
    if args.mode in ("all", "train"):
        tasks += build_tasks(DATA / "phrases.txt", prefix="", start_number=1)
    if args.mode in ("all", "test"):
        tasks += build_tasks(DATA / "test.txt", prefix="test_", start_number=1)

    log(f"{len(tasks)} tasks, {args.workers} workers")
    ok = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(process, t) for t in tasks]
        for f in concurrent.futures.as_completed(futures):
            if f.result():
                ok += 1
    log(f"done: {ok}/{len(tasks)} succeeded")
    sys.exit(0 if ok == len(tasks) else 1)
