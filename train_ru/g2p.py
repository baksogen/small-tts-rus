"""Russian grapheme-to-phoneme conversion for the small-tts Russian pipeline.

Phone alphabet (46 symbols, index 0 is silence):
  Vowels: a (stressed а), A (unstressed а/о pretonic), @ (schwa), o (stressed о),
          u, e (stressed э), i (stressed и), I (unstressed и/э after soft), y (ы)
  Consonants hard: p b t d k g f v s z x m n l r
  Consonants soft: P B T D K G F V S Z X M N L R
  Always-hard: q (ж), w (ш), c (ц)
  Always-soft: C (ч), W (щ), J (й)

Each phone also carries `origins`: list of (letter_index, weight) references to
letters of the input word, used to map character-level forced alignment spans
to phone durations.
"""

import base64
import re
import difflib
import pathlib
import re

# --- Phoneme alphabet (46 symbols) ---
_VOWELS_P = "aA@oueiIy"
_CONS_HARD = "pbtdkgfvszxmnlr"
_CONS_SOFT = "PBTDKGFVSZXMNLR"
_HARD_ONLY_P = "qwc"
_SOFT_ONLY_P = "CWJ"
P = " " + _VOWELS_P + _CONS_HARD + _CONS_SOFT + _HARD_ONLY_P + _SOFT_ONLY_P
V = _VOWELS_P
assert len(P) == 46 and len(set(P)) == 46

# --- Russian orthography constants ---
VOWELS = "аеёиоуыэюя"
UVOWELS = "АЕЁИОУЫЭЮЯ"
CONS = "бвгджзйклмнпрстфхцчшщ"
HARD_ONLY = "жшц"
SOFT_ONLY = "чщй"
VOICED_OBS = "бвгджз"
VOICELESS_OBS = "пфктшсхцчщ"
DEVOICE = {"б": "п", "в": "ф", "г": "к", "д": "т", "ж": "ш", "з": "с"}
VOICE = {"п": "б", "ф": "в", "к": "г", "т": "д", "ш": "ж", "с": "з"}
NO_OGO = set("много строго долго дорого немного убого благо иго танго манго".split())
WEAK = set(
    "в во на с со к ко по о об обо от ото до из изо за у при про под подо над без безо "
    "для и а но да не ни бы б же ж ли ль то как".split()
)
CLITIC = set(
    "и а о у во со ко по за на до не ни бы же ли то от из об при про под над без для".split()
)
PROCLITICS = set("в во с со к ко об от из под над без через перед".split())
WH_WORDS = set(
    "кто что где когда куда откуда почему зачем как сколько какой какая какое какие "
    "чей чья чье чьё чьи который которая которое которые".split()
)

SPECIAL = {
    "что": "штО", "чтобы": "штОбы", "чтоб": "штОп", "чего": "чивО",
    "его": "йивО", "её": "йиЁ", "кого": "кавО", "того": "тавО",
    "всего": "фсивО", "ничего": "ничивО", "сегодня": "сивОдня",
    "конечно": "канЕшна", "скучно": "скУшна", "яичница": "йиИшница",
    "скворечник": "скварЕшник", "пустячный": "пустЯшный",
    "пожалуйста": "пажАлуста", "здравствуйте": "здрАствуйти",
    "здравствуй": "здрАствуй", "чувство": "чУства", "чувства": "чУства",
    "чувствовать": "чУствавать", "солнце": "сОнцэ", "солнца": "сОнца",
    "солнцем": "сОнцэм", "солнцу": "сОнцу", "сердце": "сЕрцэ",
    "сердца": "сЕрца", "лестница": "лЕсница", "праздник": "прАзник",
    "праздники": "прАзники", "поздно": "пОзна", "честный": "чЕсный",
    "честно": "чЕсна", "грустный": "грУсный", "грустно": "грУсна",
    "местный": "мЕсный", "известный": "извЕсный", "радостный": "рАдасный",
    "счастливый": "щислИвый", "счастье": "щАстье", "мужчина": "мущИна",
    "мужчины": "мущИны", "мягкий": "мЯхкий", "лёгкий": "лЁхкий",
    "легко": "лихкО", "бог": "бОх", "все": "фсЕ", "всё": "фсЁ", "вся": "фсЯ",
    "всех": "фсЕх", "всем": "фсЕм", "всегда": "фсигдА", "везде": "виздЕ",
    "щас": "щАс", "сейчас": "сичАс", "тысяч": "тЫсяч", "именно": "Имэнна",
    "кофе": "кОфэ", "интернет": "интэрнЭт", "модель": "мадЭль",
    "тест": "тЭст", "текст": "тЭкст", "компьютер": "кампьЮтэр",
    "проект": "праЭкт", "синтез": "сИнтэз", "нейросеть": "нэйрасЕть",
}

# Russian letter -> phonetic tag (consonants)
_TAG = {
    "п": "p", "б": "b", "т": "t", "д": "d", "к": "k", "г": "g", "ф": "f", "в": "v",
    "с": "s", "з": "z", "ш": "w", "ж": "q", "щ": "W", "х": "x", "ч": "C", "м": "m",
    "н": "n", "л": "l", "р": "r", "й": "J", "ц": "c",
}
_SOFT_PAIR = set("pbtdkgfvszxmnlr")
_IOT = {"я": "а", "ё": "о", "ю": "у", "е": "э"}

STRESS_FILE = pathlib.Path(__file__).resolve().parent / "data" / "stress.tsv"
STRESS = {}
if STRESS_FILE.exists():
    for line in STRESS_FILE.read_text(encoding="utf-8").splitlines():
        if "\t" in line:
            w, idx = line.split("\t", 1)
            try:
                STRESS[w] = int(idx)
            except ValueError:
                pass


STRESS_ALPHABET = "абвгдежзийклмнопрстуфхцчшщъыьэюя"
_BIG_STRESS = None
_SUFFIX_STRESS = None


def _load_stress_tables():
    global _BIG_STRESS, _SUFFIX_STRESS
    if _BIG_STRESS is not None:
        return
    data = base64.b64decode((pathlib.Path(__file__).resolve().parent / "data" / "stress_dict.b64").read_text(encoding="ascii").replace("\n", ""))
    count = int.from_bytes(data[:4], "big")
    pos = 4
    buf = 0
    nbits = 0

    def get(n):
        nonlocal pos, buf, nbits
        while nbits < n:
            buf = (buf << 8) | data[pos]
            pos += 1
            nbits += 8
        nbits -= n
        v = (buf >> nbits) & ((1 << n) - 1)
        buf &= (1 << nbits) - 1
        return v

    table = {}
    prev = ""
    alpha = STRESS_ALPHABET
    for _ in range(count):
        plen = get(6)
        slen = get(6)
        st = get(5)
        chars = []
        for _ in range(slen):
            chars.append(alpha[get(5)])
        w = prev[:plen] + "".join(chars)
        table[w] = st
        prev = w
    _BIG_STRESS = table
    suf = {}
    for ln in (pathlib.Path(__file__).resolve().parent / "data" / "stress_suffix.txt").read_text(encoding="utf-8").splitlines():
        if "\t" in ln:
            s, b = ln.split("\t", 1)
            suf[s] = int(b)
    _SUFFIX_STRESS = suf


def lookup_stress(w):
    """Return 0-based vowel index for a clean lowercase word, or None."""
    if "ё" in w:
        return sum(1 for c in w[: w.index("ё")] if c in VOWELS)
    _load_stress_tables()
    w2 = w.replace("ё", "е")
    if w in _BIG_STRESS:
        return _BIG_STRESS[w]
    if w2 in _BIG_STRESS:
        return _BIG_STRESS[w2]
    if w in STRESS:
        return STRESS[w]
    if w2 in STRESS:
        return STRESS[w2]
    return None


def guess_stress(w):
    """Return 0-based vowel index of primary stress in a Russian word."""
    vs = [i for i, c in enumerate(w) if c in VOWELS]
    nv = len(vs)
    if nv <= 1:
        return 0
    if "ё" in w:
        return sum(1 for c in w[: w.index("ё")] if c in VOWELS)
    st = lookup_stress(w)
    if st is not None:
        return min(st, nv - 1)
    _load_stress_tables()
    for k in range(min(6, len(w)), 1, -1):
        s = w[-k:]
        if s in _SUFFIX_STRESS:
            back = _SUFFIX_STRESS[s]
            return max(0, min(nv - 1, nv - 1 - back))
    # Fixed-stress suffixes (offset from end in vowels).
    for suf, back in (
        ("овать", 1), ("евать", 1), ("ировать", 3), ("ация", 2), ("яция", 2),
        ("ение", 3), ("ание", 3), ("яние", 3), ("ость", 2), ("есть", 2),
        ("изм", 1), ("ист", 1), ("истк", 2), ("ическ", 3), ("тельн", 3),
        ("овка", 2), ("евка", 2), ("атор", 2), ("ятор", 2), ("метр", 2),
        ("граф", 2), ("ура", 2), ("ажа", 2), ("ент", 1), ("ант", 1),
        ("ия", 2), ("ие", 2), ("ию", 2), ("ии", 2), ("ое", 2), ("ая", 2),
        ("ые", 2), ("ие", 2), ("ться", 2), ("тся", 2), ("ить", 1), ("ать", 1),
        ("ять", 1), ("еть", 1), ("нуть", 2),
    ):
        if len(w) > len(suf) + 1 and w.endswith(suf):
            return max(0, nv - back)
    return max(0, nv - 2)

def _extract_marked(raw):
    """Parse explicit stress marks (U+0301 or '+') -> (clean_lower, stress_idx|None)."""
    chars = []
    stress = None
    vcount = 0
    pending = False
    for ch in raw:
        if ch == "\u0301":
            if vcount > 0:
                stress = vcount - 1
            continue
        if ch == "+":
            if chars and chars[-1] in VOWELS:
                stress = vcount - 1
            else:
                pending = True
            continue
        c = ch.lower()
        if c in VOWELS:
            if pending:
                stress = vcount
                pending = False
            vcount += 1
        chars.append(c)
    return "".join(chars), stress


def _parse_special_stress(sp):
    clean, sv, vi = [], 0, 0
    for c in sp:
        if c in UVOWELS:
            sv = vi
            clean.append(c.lower())
            vi += 1
        else:
            clean.append(c.lower())
            if c.lower() in VOWELS:
                vi += 1
    return "".join(clean), sv


def _map_special_origins(w0, sp):
    """Map phonetic-spelling letters to original word letter indices."""
    mapping = [[] for _ in range(len(sp))]
    if not w0:
        return mapping
    sm = difflib.SequenceMatcher(None, w0, sp)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(min(i2 - i1, j2 - j1)):
                mapping[j1 + k] = [i1 + k]
        elif tag in ("replace", "insert"):
            n, m = j2 - j1, i2 - i1
            for k in range(n):
                if m > 0:
                    mapping[j1 + k] = [min(i1 + (k * m) // n, i2 - 1)]
                else:
                    prev = max(0, min(len(w0) - 1, i1 - 1))
                    mapping[j1 + k] = [prev]
    # Any still-empty entry (unlikely) attaches to nearest previous origin
    for j in range(len(mapping)):
        if not mapping[j]:
            mapping[j] = mapping[j - 1] if j else [0]
    return mapping


def _replace_seq(seq, a, b):
    """Replace substring a -> b in seq=[(char, origins), ...], preserving origins."""
    res = []
    i = 0
    n = len(seq)
    la, lb = len(a), len(b)
    while i < n:
        if i + la <= n and "".join(ch for ch, _ in seq[i : i + la]) == a:
            seg = seq[i : i + la]
            if la == lb:
                for k, ch in enumerate(b):
                    res.append((ch, seg[k][1]))
            else:
                groups = [[] for _ in range(lb)]
                for k, (_, og) in enumerate(seg):
                    j = min(lb - 1, k * lb // la)
                    groups[j].extend(og)
                for k, ch in enumerate(b):
                    res.append((ch, groups[k]))
            i += la
        else:
            res.append(seq[i])
            i += 1
    return res


def _consonant_sym(ch, soft):
    tag = _TAG[ch]
    if soft and tag in _SOFT_PAIR:
        return tag.upper()
    return tag


def analyze_word(raw, next_first=""):
    """Convert one Russian word into a list of phone dicts.

    Each phone: {'sym', 'stressed', 'soft', 'gem', 'origins': [(letter_idx, weight)]}
    """
    w0, explicit = _extract_marked(raw)
    if not w0:
        return []
    stress = explicit
    special = w0 in SPECIAL
    clitic = explicit is None and not special and w0 in CLITIC

    seq = [(ch, [idx]) for idx, ch in enumerate(w0)]
    if special:
        sp = SPECIAL[w0]
        clean, sv = _parse_special_stress(sp)
        mapping = _map_special_origins(w0, clean)
        seq = [(ch, mapping[j]) for j, ch in enumerate(clean)]
        if stress is None:
            stress = sv
        w_cur = clean
    else:
        if stress is None and not clitic:
            stress = guess_stress(w0)
        w_cur = w0
        # Genitive -ого/-его -> -ово/-ево (except adverbs like много, долго).
        if len(w_cur) > 4 and w_cur not in NO_OGO and (
            w_cur.endswith("ого") or w_cur.endswith("его")
        ):
            idx = len(w_cur) - 2
            ch, og = seq[idx]
            seq[idx] = ("в", og)
            w_cur = "".join(ch for ch, _ in seq)
        # Reflexive verb endings -ться / -тся -> -ца.
        if len(w_cur) > 4 and w_cur.endswith("ться"):
            # last 4 chars: т, ь, с, я
            seg = seq[-4:]
            c_orig = seg[0][1] + seg[1][1] + seg[2][1]
            a_orig = seg[3][1]
            seq = seq[:-4] + [("ц", c_orig), ("а", a_orig)]
            w_cur = "".join(ch for ch, _ in seq)
        elif len(w_cur) > 3 and w_cur.endswith("тся"):
            seg = seq[-3:]
            c_orig = seg[0][1] + seg[1][1]
            a_orig = seg[2][1]
            seq = seq[:-3] + [("ц", c_orig), ("а", a_orig)]
            w_cur = "".join(ch for ch, _ in seq)
        # Common consonant simplifications.
        for a, b in (
            ("сч", "щ"), ("зч", "щ"), ("жч", "щ"), ("тс", "ц"), ("дс", "ц"),
            ("стн", "сн"), ("здн", "зн"), ("рдц", "рц"), ("лнц", "нц"),
            ("вств", "ств"), ("стл", "сл"), ("ндск", "нск"), ("нтск", "нск"),
            ("здц", "зц"),
        ):
            seq = _replace_seq(seq, a, b)
        w_cur = "".join(ch for ch, _ in seq)

    w = "".join(ch for ch, _ in seq)

    # Step 1: parse letters into units.
    # V unit: ['V', vowel_char, after_soft, origins]
    # C unit: ['C', cons_char, soft, gem, origins]
    units = []
    i, n = 0, len(w)
    while i < n:
        c = w[i]
        if c in "ьъ":
            i += 1
            continue
        if c in VOWELS:
            prev_c = w[i - 1] if i > 0 else ""
            iotated = c in _IOT
            orig = seq[i][1]
            if iotated and (i == 0 or prev_c in VOWELS or prev_c in "ьъ"):
                # Two phones from one letter: j glide + vowel
                units.append(["C", "й", True, False, [(o, 0.25) for o in orig]])
                units.append(["V", _IOT[c], True, [(o, 0.75) for o in orig]])
            else:
                after_hard = bool(
                    units and units[-1][0] == "C" and units[-1][1] in HARD_ONLY
                )
                if iotated:
                    base_v = _IOT[c]
                    if after_hard:
                        units.append(
                            ["V", "ы" if c == "е" else base_v, False, [(o, 1.0) for o in orig]]
                        )
                    else:
                        if units and units[-1][0] == "C":
                            units[-1][2] = True
                        units.append(["V", base_v, True, [(o, 1.0) for o in orig]])
                elif c == "и":
                    if after_hard:
                        units.append(["V", "ы", False, [(o, 1.0) for o in orig]])
                    else:
                        if units and units[-1][0] == "C":
                            units[-1][2] = True
                        units.append(["V", "и", True, [(o, 1.0) for o in orig]])
                else:
                    units.append(["V", c, False, [(o, 1.0) for o in orig]])
            i += 1
        elif c in CONS:
            orig = list(seq[i][1])
            gem = i + 1 < n and w[i + 1] == c and c not in "йцчщ"
            if gem:
                orig += seq[i + 1][1]
                i += 1
            nxt = w[i + 1] if i + 1 < n else ""
            soft = (c in SOFT_ONLY) or (c not in HARD_ONLY and nxt == "ь")
            units.append(["C", c, soft, gem, [(o, 1.0) for o in orig]])
            i += 1
        else:
            i += 1

    # Step 2: Russian regressive voicing assimilation and final devoicing.
    right_voice = None
    if next_first:
        if next_first in "бгджз":
            right_voice = "V"
        elif next_first in VOICELESS_OBS:
            right_voice = "U"
    for k in range(len(units) - 1, -1, -1):
        u = units[k]
        if u[0] == "V":
            right_voice = None
            continue
        ch = u[1]
        is_last = k == len(units) - 1
        if ch == "в":
            if right_voice == "U" or (
                is_last and w0 not in PROCLITICS and right_voice != "V"
            ):
                u[1] = "ф"
                right_voice = "U"
            else:
                right_voice = None
        elif ch in VOICED_OBS:
            if right_voice == "U" or (
                is_last and not (w0 in PROCLITICS and right_voice == "V")
            ):
                u[1] = DEVOICE[ch]
                right_voice = "U"
            else:
                right_voice = "V"
        elif ch in VOICELESS_OBS:
            if right_voice == "V" and ch in VOICE:
                u[1] = VOICE[ch]
                right_voice = "V"
            else:
                right_voice = "U"
        else:
            right_voice = None

    # Step 3: Vowel reduction (аканье & иканье) and final phone symbols.
    v_indices = [k for k, u in enumerate(units) if u[0] == "V"]
    nv = len(v_indices)
    if nv and stress is not None:
        stress = max(0, min(stress, nv - 1))
        s_unit = v_indices[stress]
        pretonic_unit = v_indices[stress - 1] if stress > 0 else -1
    else:
        s_unit = pretonic_unit = -1

    out = []
    for k, u in enumerate(units):
        if u[0] == "V":
            vc, after_soft, origins = u[1], u[2], u[3]
            is_str = k == s_unit
            is_pre = (k == pretonic_unit) or (k == 0) or (clitic and nv == 1)
            is_end = k == len(units) - 1
            if is_str:
                sym = {"а": "a", "о": "o", "у": "u", "э": "e", "и": "i"}.get(vc, "y")
            else:
                if vc in ("а", "о"):
                    if after_soft:
                        sym = "A" if is_end else "I"
                    elif is_pre:
                        sym = "A"
                    else:
                        sym = "@"
                elif vc == "э":
                    sym = "I" if after_soft else "@"
                elif vc == "и":
                    sym = "I"
                elif vc == "у":
                    sym = "u"
                else:
                    sym = "y"
            out.append(
                {
                    "sym": sym,
                    "stressed": is_str,
                    "soft": after_soft,
                    "gem": False,
                    "origins": origins,
                }
            )
        else:
            ch, soft, gem, origins = u[1], u[2], u[3], u[4]
            sym = _consonant_sym(ch, soft)
            out.append(
                {
                    "sym": sym,
                    "stressed": False,
                    "soft": bool(soft),
                    "gem": bool(gem),
                    "origins": origins,
                }
            )
    return out


def phones(ws, clean_ws=None):
    """Return 8-feature tuples per phone (compatible with train/fit.py features()).

    Tuple: (phone_id, begin, end, stress, last_word, weak, peak, word_index)
    """
    result = []
    if clean_ws is None:
        clean_ws = [_extract_marked(w)[0] for w in ws]
    for j, w in enumerate(ws):
        nxt_w = clean_ws[j + 1] if j + 1 < len(clean_ws) else ""
        nxt_c = nxt_w[:1]
        ps = analyze_word(w, nxt_c)
        if not ps:
            continue
        weak = clean_ws[j] in WEAK
        k = next((i for i, p in enumerate(ps) if p["stressed"]), -1)
        for i, p in enumerate(ps):
            in_str = (k >= 0 and abs(k - i) <= 1) or p["stressed"]
            result.append(
                (
                    P.index(p["sym"]),
                    (i == 0) - 0.5,
                    (i + 1 == len(ps)) - 0.5,
                    in_str - 0.5,
                    j == len(ws) - 1,
                    weak,
                    p["stressed"],
                    j,
                )
            )
    return result


def read(w):
    """Return readable transcription for a word."""
    ps = analyze_word(w)
    return " ".join(
        ("'" if p["sym"] in _CONS_SOFT else "") + p["sym"] + (":" if p["gem"] else "")
        if p["sym"] not in V
        else p["sym"].upper() if p["stressed"] else p["sym"]
        for p in ps
    )


# --- Text -> words/phrases (numbers, Latin translit) ---
_LAT = {
    "shch": "щ", "sch": "ш", "sh": "ш", "ch": "ч", "zh": "ж", "ts": "ц", "th": "с",
    "ph": "ф", "qu": "кв", "ck": "к", "kh": "х", "yo": "ё", "yu": "ю", "ya": "я",
    "ye": "е", "oo": "у", "ee": "и", "ai": "ай", "ay": "эй", "ey": "эй", "oy": "ой",
    "oi": "ой", "ou": "ау", "ow": "оу", "a": "а", "b": "б", "c": "к", "d": "д",
    "e": "э", "f": "ф", "g": "г", "h": "х", "i": "и", "j": "дж", "k": "к", "l": "л",
    "m": "м", "n": "н", "o": "о", "p": "п", "q": "к", "r": "р", "s": "с", "t": "т",
    "u": "у", "v": "в", "w": "в", "x": "кс", "y": "и", "z": "з",
}


def _translit(w):
    if w == "tts":
        return "тэтээс"
    if w == "python":
        return "пайтон"
    if w == "ai":
        return "эйай"
    out, i = [], 0
    while i < len(w):
        hit = ""
        for k in (4, 3, 2, 1):
            if w[i : i + k] in _LAT:
                hit = _LAT[w[i : i + k]]
                i += k
                break
        if hit:
            out.append(hit)
        else:
            i += 1
    return "".join(out)


_N0 = "ноль один два три четыре пять шесть семь восемь девять".split()
_N0F = "ноль одна две три четыре пять шесть семь восемь девять".split()
_N10 = (
    "десять одиннадцать двенадцать тринадцать четырнадцать "
    "пятнадцать шестнадцать семнадцать восемнадцать девятнадцать"
).split()
_N20 = (
    "  двадцать тридцать сорок пятьдесят шестьдесят семьдесят "
    "восемьдесят девяносто"
).split(" ")
_N100 = (
    " сто двести триста четыреста пятьсот шестьсот семьсот "
    "восемьсот девятьсот"
).split(" ")


def _triad(n, fem=False):
    out = []
    h, r = divmod(n, 100)
    if h:
        out.append(_N100[h])
    if 10 <= r < 20:
        out.append(_N10[r - 10])
    else:
        t, u = divmod(r, 10)
        if t >= 2:
            out.append(_N20[t])
        if u:
            out.append((_N0F if fem else _N0)[u])
    return out


def _unit_form(n, forms):
    r = n % 100
    if 11 <= r <= 19:
        return forms[2]
    u = r % 10
    return forms[0] if u == 1 else forms[1] if 2 <= u <= 4 else forms[2]


def _unit_form_str(s, forms):
    r = int(s[-2:]) if len(s) >= 2 else int(s)
    if 11 <= r <= 19:
        return forms[2]
    u = r % 10
    return forms[0] if u == 1 else forms[1] if 2 <= u <= 4 else forms[2]


def num_words(s, fem=False):
    if not s:
        return []
    if (len(s) > 1 and s[0] == "0") or len(s) > 9:
        return [_N0[int(c)] for c in s]
    n = int(s)
    if n == 0:
        return ["ноль"]
    out = []
    m, r = divmod(n, 1000000)
    th, r = divmod(r, 1000)
    if m:
        out.extend(_triad(m, False))
        out.append(_unit_form(m, ("миллион", "миллиона", "миллионов")))
    if th:
        out.extend(_triad(th, True))
        out.append(_unit_form(th, ("тысяча", "тысячи", "тысяч")))
    if r:
        out.extend(_triad(r, fem))
    return out


def _ru_decimal_words(ip, fp):
    out = num_words(ip, fem=True)
    if not out:
        out = ["ноль"]
    n_last = int(ip[-1]) if ip else 0
    out.append("целая" if n_last == 1 else "целых")
    if len(fp) <= 3:
        ftxt = fp.lstrip("0") or "0"
        out.extend(num_words(ftxt, fem=True))
        singular = fp[-1] == "1" and not fp.endswith("11")
        if len(fp) == 1:
            out.append("десятая" if singular else "десятых")
        elif len(fp) == 2:
            out.append("сотая" if singular else "сотых")
        else:
            out.append("тысячная" if singular else "тысячных")
    else:
        out.append("точка")
        out.extend(_N0[int(c)] for c in fp)
    return out


def _ru_percent_words(tok):
    neg = tok.startswith("-")
    if neg:
        tok = tok[1:]
    if "." in tok or "," in tok:
        ip, fp = re.split(r"[.,]", tok, 1)
        out = _ru_decimal_words(ip, fp) + ["процента"]
    else:
        out = num_words(tok, False)
        out.append(_unit_form_str(tok, ("процент", "процента", "процентов")))
    if neg:
        out = ["минус"] + out
    return out


def _ru_number_token(tok):
    neg = tok.startswith("-")
    if neg:
        tok = tok[1:]
    if "." in tok or "," in tok:
        ip, fp = re.split(r"[.,]", tok, 1)
        out = _ru_decimal_words(ip, fp)
    else:
        out = num_words(tok, False)
    if neg:
        out = ["минус"] + out
    return out


_RU_PCT_RE = re.compile(r"(?<![\w\d])(-?)(\d+(?:[.,]\d+)?)\s*%")
_RU_NUM_RE = re.compile(r"(?<![\w\d])(-?)(\d+(?:[.,]\d+)?)")



def _read_digits_ru(num: str):
    """Read digits individually for phone numbers."""
    digit_map = {
        '0': 'ноль', '1': 'один', '2': 'два', '3': 'три', '4': 'четыре',
        '5': 'пять', '6': 'шесть', '7': 'семь', '8': 'восемь', '9': 'девять',
        '+': 'плюс', '-': 'дефис', '(': '', ')': '', ' ': ''
    }
    words = []
    for c in num:
        if c in digit_map and digit_map[c]:
            words.append(digit_map[c])
    return words


def _read_date_ru(num: str):
    """Read date as 'день месяц год'."""
    sep = '.' if '.' in num else '/'
    day, month, year = num.split(sep)
    day_w = num_words(day)
    month_names = ['', 'января', 'февраля', 'марта', 'апреля', 'мая', 'июня',
                   'июля', 'августа', 'сентября', 'октября', 'ноября', 'декабря']
    month_w = [month_names[int(month)]]
    year_w = num_words(year)
    return day_w + month_w + num_words(year)


def _read_year_ru(year: str):
    """Read year properly - as a number for 19XX/20XX."""
    return num_words(year)


def _read_phone_ru(num: str):
    """Read phone number digit by digit."""
    return _read_digits_ru(num)


def _read_percent_ru(num: str):
    """Read percentage with decimal."""
    return _ru_percent_words(num) + ['процента']



def _expand_all_numbers_ru(text: str):
    """Expand ALL numbers in text to Russian words (for Russian context).
    Handles: plain numbers, decimals, percentages, phone numbers, dates, years.
    """
    # Phone numbers: +7..., 8-..., (XXX) XXX-XX-XX, etc.
    def phone_repl(m):
        return " ".join(_read_phone_ru(m.group(0)))
    
    phone_pattern = re.compile(
        r'(?<!\w\d)'  # Not preceded by word char or digit
        r'(?:\+?7|8|800|888)'    # +7, 8, or Russian toll-free codes 800, 888
        r'[\s\-\(\)]*'  # Optional separators
        r'\d{3}'         # 3 digits
        r'[\s\-\)]*'   # Optional separators
        r'\d{3}'         # 3 digits
        r'[\s\-]*'      # Optional separators
        r'\d{2}'         # 2 digits
        r'[\s\-]*'      # Optional separators
        r'\d{2}'         # 2 digits
        r'(?!\w\d)'     # Not followed by word char or digit
    )
    
    text = phone_pattern.sub(lambda m: " ".join(_read_phone_ru(m.group(0))), text)
    
    # Dates: DD.MM.YYYY or DD/MM/YYYY
    def date_repl(m):
        return " ".join(_read_date_ru(m.group(0)))
    
    date_pattern = re.compile(
        r'(?<!\w\d)'
        r'(?:0?[1-9]|[12]\d|3[01])'  # Day 1-31
        r'[./]'                        # Separator
        r'(?:0?[1-9]|1[0-2])'          # Month 1-12
        r'[./]'                        # Separator
        r'(?:19|20)\d{2}'             # Year 1900-2099
        r'(?!\w\d)'
    )
    
    text = date_pattern.sub(lambda m: " ".join(_read_date_ru(m.group(0))), text)
    
    # Years: 19XX or 20XX (standalone 4-digit numbers)
    year_pattern = re.compile(r'(?<!\w\d)(?:19|20)\d{2}(?!\w\d)')
    text = year_pattern.sub(lambda m: " ".join(num_words(m.group(0))), text)
    
    # Percentages with decimal: 12,5% or 0,5%
    pct_pattern = re.compile(r'(?<![\w\d])(-?)(\d+(?:[.,]\d+)?)\s*%')
    def pct_repl(m):
        return " ".join(_ru_percent_words(m.group(1) + m.group(2)))
    text = pct_pattern.sub(pct_repl, text)
    
    # Regular numbers and decimals (standalone)
    num_pattern = re.compile(r'(?<![\w\d])(-?)(\d+(?:[.,]\d+)?)(?![\w\d])')
    def num_repl(m):
        return " ".join(_ru_number_token(m.group(1) + m.group(2)))
    text = num_pattern.sub(num_repl, text)
    
    return text



def _expand_special_ru(text: str):
    """Pre-process special patterns (phones, dates, etc.) before general number expansion."""
    # Phone numbers: +7..., 8-..., (XXX) XXX-XX-XX, etc.
    def phone_repl(m):
        return " ".join(_read_phone_ru(m.group(0)))
    
    # Match phone numbers: +7..., 8-..., (XXX) XXX-XX-XX, 8 XXX XXX XX XX, etc.
    phone_pattern = re.compile(
        r'(?<!\w\d)'  # Not preceded by word char or digit
        r'(?:\+?7|8|800|888)'    # +7, 8, 800, or 888
        r'[\s\-\(\)]*'  # Optional separators
        r'\d{3}'         # 3 digits
        r'[\s\-\)]*'   # Optional separators
        r'\d{3}'         # 3 digits
        r'[\s\-]*'      # Optional separators
        r'\d{2}'         # 2 digits
        r'[\s\-]*'      # Optional separators
        r'\d{2}'         # 2 digits
        r'(?!\w\d)'     # Not followed by word char or digit
    )
    
    text = phone_pattern.sub(lambda m: " ".join(_read_phone_ru(m.group(0))), text)
    
    # Dates: DD.MM.YYYY or DD/MM/YYYY
    def date_repl(m):
        return " ".join(_read_date_ru(m.group(0)))
    
    date_pattern = re.compile(
        r'(?<!\w\d)'
        r'(?:0?[1-9]|[12]\d|3[01])'  # Day 1-31
        r'[./]'                        # Separator
        r'(?:0?[1-9]|1[0-2])'          # Month 1-12
        r'[./]'                        # Separator
        r'(?:19|20)\d{2}'             # Year 1900-2099
        r'(?!\w\d)'
    )
    
    text = date_pattern.sub(lambda m: " ".join(_read_date_ru(m.group(0))), text)
    
    # Years: 19XX or 20XX (standalone 4-digit numbers)
    year_pattern = re.compile(r'(?<!\w\d)(?:19|20)\d{2}(?!\w\d)')
    text = year_pattern.sub(lambda m: " ".join(num_words(m.group(0))), text)
    
    return text



def _expand_ru_numbers(text):
    def pct(m):
        return " ".join(_ru_percent_words(m.group(1) + m.group(2)))

    text = _RU_PCT_RE.sub(pct, text)

    def num(m):
        return " ".join(_ru_number_token(m.group(1) + m.group(2)))

    return _RU_NUM_RE.sub(num, text)


def phrases(text):
    """Split Russian text into (word_list, punctuation) phrases."""
    text = _expand_ru_numbers(text)
    ws, w = [], ""

    def flush_w():
        nonlocal w
        if w:
            if any("a" <= ch <= "z" for ch in w.lower()):
                w = _translit(w.lower())
            if w:
                ws.extend(w[i : i + 80] for i in range(0, len(w), 80))
            w = ""

    s = text.strip() + "."
    for idx, c in enumerate(s):
        cl = c.lower()
        if ("а" <= cl <= "я") or cl == "ё" or c == "\u0301" or ("a" <= cl <= "z"):
            w += c
        elif c == "+" and (w or (idx + 1 < len(s) and (s[idx + 1].lower() in VOWELS))):
            w += c
        elif c == "-" and w:
            flush_w()
        else:
            flush_w()
            if ws and (c in ".,!?;:\n—–…" or len(ws) > 26):
                punc = "," if c in "—–" else "." if c == "…" else c
                yield ws, punc
                ws = []
