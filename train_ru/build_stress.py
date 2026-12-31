"""Build compact Russian stress dictionary + suffix fallback table.

Inputs (not committed, CC0 Koziev NLP_Datasets):
  all_accents.zip (Stress/all_accents.zip from Koziev/NLP_Datasets)
  term2freq.dat   (WordformFrequencies/Data/term2freq.7z from Koziev/NLP_Datasets)

Outputs:
  train_ru/data/stress_dict.b64  - front-coded 6-bit/base64 dictionary
  train_ru/data/stress_suffix.txt - suffix -> (vowels from end) table
  train_ru/data/stress_meta.txt  - counts for reference
"""
import base64
import collections
import os
import pathlib
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "train_ru" / "data"
# Directory containing all_accents.zip and term2freq.dat (see module docstring).
TMP = pathlib.Path(os.environ.get("STRESS_SRC_DIR", "."))

VOWELS = "аеёиоуыэюя"
ALPHABET = "абвгдежзийклмнопрстуфхцчшщъыьэюя"  # 32 letters, no ё
ALPHA_IDX = {c: i for i, c in enumerate(ALPHABET)}
TOP_N = 120000


def load_accents():
    acc = {}
    zpath = TMP / "all_accents.zip"
    with zipfile.ZipFile(zpath) as z:
        with z.open("all_accents.tsv") as f:
            for line in f:
                s = line.decode("utf-8").rstrip("\n")
                if "\t" not in s:
                    continue
                w, a = s.split("\t", 1)
                w = w.lower().replace("ё", "е")
                if not w or any(c not in ALPHA_IDX for c in w):
                    continue
                if "^" not in a:
                    continue
                if w in acc:
                    continue
                vi = 0
                for ch in a:
                    if ch == "^":
                        break
                    if ch.lower() in VOWELS:
                        vi += 1
                if vi < 32:
                    acc[w] = vi
    return acc


def load_top(acc):
    pairs = []
    tpath = TMP / "term2freq.dat"
    with tpath.open(encoding="utf-8", errors="ignore") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3:
                w = p[0].lower().replace("ё", "е")
                if w in acc:
                    try:
                        fr = int(p[2])
                    except ValueError:
                        continue
                    pairs.append((fr, w))
    pairs.sort(reverse=True)
    seen = set()
    out = []
    for _, w in pairs:
        if w not in seen:
            seen.add(w)
            out.append(w)
            if len(out) >= TOP_N:
                break
    return out


def add_corpus_words(sel, acc):
    extra = set()
    for fn in ("phrases.txt", "test.txt"):
        p = DATA / fn
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            for w in line.lower().split():
                w = "".join(c for c in w if c in ALPHABET)
                if w and w in acc:
                    extra.add(w)
    # existing stress.tsv entries
    sp = DATA / "stress.tsv"
    if sp.exists():
        for line in sp.read_text(encoding="utf-8").splitlines():
            if "\t" in line:
                w = line.split("\t", 1)[0].lower().replace("ё", "е")
                if w in acc:
                    extra.add(w)
    existing = set(sel)
    for w in sorted(extra):
        if w not in existing:
            sel.append(w)
            existing.add(w)
    return sel


def encode_dict(words, acc):
    words = sorted(words)
    bits = []
    # header: 4-byte count separately
    header = len(words).to_bytes(4, "big")
    bitbuf = 0
    nbits = 0
    out = bytearray(header)

    def put(value, n):
        nonlocal bitbuf, nbits
        bitbuf = (bitbuf << n) | value
        nbits += n
        while nbits >= 8:
            nbits -= 8
            out.append((bitbuf >> nbits) & 255)
        bitbuf &= (1 << nbits) - 1 if nbits else 0

    prev = ""
    for w in words:
        p = 0
        m = min(len(prev), len(w), 63)
        while p < m and prev[p] == w[p]:
            p += 1
        suf = w[p:]
        if len(suf) > 63:
            raise ValueError(w)
        put(p, 6)
        put(len(suf), 6)
        put(acc[w], 5)
        for ch in suf:
            put(ALPHA_IDX[ch], 5)
        prev = w
    if nbits:
        out.append((bitbuf << (8 - nbits)) & 255)
    return base64.b64encode(bytes(out)).decode("ascii")


def decode_check(b64, expected):
    data = base64.b64decode(b64)
    count = int.from_bytes(data[:4], "big")
    pos = 4 * 8

    def get(n):
        nonlocal pos
        val = 0
        for _ in range(n):
            byte = data[pos >> 3]
            val = (val << 1) | ((byte >> (7 - (pos & 7))) & 1)
            pos += 1
        return val

    out = {}
    prev = ""
    for _ in range(count):
        plen = get(6)
        slen = get(6)
        st = get(5)
        suf = "".join(ALPHABET[get(5)] for _ in range(slen))
        w = prev[:plen] + suf
        out[w] = st
        prev = w
    assert len(out) == len(expected)
    for w, st in expected.items():
        assert out.get(w) == st, (w, out.get(w), st)
    return out


def build_suffix(acc, min_support=100, min_conf=0.65):
    cnt = {k: collections.defaultdict(collections.Counter) for k in (2, 3, 4, 5, 6)}
    for w, st in acc.items():
        nv = sum(1 for c in w if c in VOWELS)
        if nv < 2:
            continue
        back = nv - 1 - st
        if back > 15:
            continue
        for k in (2, 3, 4, 5, 6):
            if len(w) >= k:
                cnt[k][w[-k:]][back] += 1
    out = {}
    for k, mp in cnt.items():
        for suf, c in mp.items():
            b, m = c.most_common(1)[0]
            tot = sum(c.values())
            if tot >= min_support and m / tot >= min_conf:
                out[suf] = b
    return out


def main():
    acc = load_accents()
    print("accents", len(acc), flush=True)
    sel = load_top(acc)
    sel = add_corpus_words(sel, acc)
    print("selected", len(sel), flush=True)
    b64 = encode_dict(sel, acc)
    decode_check(b64, {w: acc[w] for w in sel})
    (DATA / "stress_dict.b64").write_text(b64 + "\n", encoding="ascii")
    print("dict b64 bytes", len(b64), flush=True)
    suf = build_suffix(acc)
    lines = [f"{s}\t{b}" for s, b in sorted(suf.items())]
    (DATA / "stress_suffix.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (DATA / "stress_meta.txt").write_text(
        f"words={len(sel)}\nsuffixes={len(suf)}\n", encoding="utf-8"
    )
    print("suffixes", len(suf), flush=True)


if __name__ == "__main__":
    main()
