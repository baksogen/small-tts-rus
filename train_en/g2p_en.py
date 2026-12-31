"""English G2P helpers for training (reuses tts_ru English G2P + letter origins)."""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tts_ru  # noqa: E402

EN_P = tts_ru.EN_P
EN_V = tts_ru.EN_V
EN_V_SET = set(EN_V)
read = tts_ru._en_read
phones = tts_ru._en_phones
phrases = tts_ru.en_phrases


def word_origins(word, phone_str):
    """Approximate monotone letter origins for each phone of an English word.

    Returns list (one per phone char) of [(letter_idx, weight), ...].
    Letters are partitioned among phones; DP prefers vowel/consonant matches.
    """
    letters = [c for c in word if "a" <= c <= "z"]
    n = len(letters)
    m = len(phone_str)
    if m == 0:
        return []
    if n == 0:
        return [[(0, 1.0)] for _ in range(m)]
    max_l = 6
    neg = -1e9
    dp = [[neg] * (n + 1) for _ in range(m + 1)]
    back = [[None] * (n + 1) for _ in range(m + 1)]
    dp[0][0] = 0.0

    def match(li, pj):
        lv = letters[li] in "aeiouy"
        pv = phone_str[pj] in EN_V_SET
        return 1.0 if lv == pv else -0.5

    for j in range(1, m + 1):
        for i in range(n + 1):
            for length in range(0, min(max_l, i) + 1):
                prev_i = i - length
                if dp[j - 1][prev_i] <= neg / 2:
                    continue
                if length == 0:
                    score = -0.15
                else:
                    avg = sum(match(prev_i + k, j - 1) for k in range(length)) / length
                    score = avg * length - 0.15 * (length - 1)
                val = dp[j - 1][prev_i] + score
                if val > dp[j][i]:
                    dp[j][i] = val
                    back[j][i] = (prev_i, length)

    if dp[m][n] <= neg / 2:
        # Fallback: proportional split
        origins = []
        for j in range(m):
            a = (j * n) // m
            b = max(a + 1, ((j + 1) * n) // m)
            b = min(b, n)
            if a >= n:
                a = n - 1
            if b <= a:
                b = min(n, a + 1)
            w = 1.0 / (b - a)
            origins.append([(k, w) for k in range(a, b)])
        return origins

    spans = []
    i = n
    for j in range(m, 0, -1):
        prev_i, length = back[j][i]
        spans.append((prev_i, i, length))
        i = prev_i
    spans.reverse()
    origins = []
    for prev_i, i, length in spans:
        if length > 0:
            w = 1.0 / length
            origins.append([(prev_i + k, w) for k in range(length)])
        else:
            li = max(0, min(n - 1, prev_i - 1)) if prev_i > 0 else 0
            origins.append([(li, 0.5)])
    return origins
