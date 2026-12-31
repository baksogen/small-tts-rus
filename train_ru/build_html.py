"""Build standalone tts_ru.html (JS port of tts_ru.py) with embedded weights."""

import ast
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def extract_from_tts():
    src = (ROOT / "tts_ru.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    out = {
        "stress": None, "special": None, "stress_b64": None, "stress_suffix": None,
        "ru_b64": None, "ru_freq": None, "en_b64": None, "en_freq": None,
        "eq": None, "gain": None, "contour": None,
        "en_words": None, "en_rules": None,
    }
    ru_parts, en_parts = [], []
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        names = []
        for t in node.targets:
            if isinstance(t, ast.Name):
                names.append(t.id)
            elif isinstance(t, ast.Tuple):
                names.extend(e.id for e in t.elts if isinstance(e, ast.Name))
        if names == ["STRESS"]:
            out["stress"] = ast.literal_eval(node.value)
        elif names == ["SPECIAL"]:
            out["special"] = ast.literal_eval(node.value)
        elif names == ["STRESS_B64"]:
            out["stress_b64"] = ast.literal_eval(node.value)
        elif names == ["STRESS_SUFFIX"]:
            out["stress_suffix"] = ast.literal_eval(node.value)
        elif names == ["EQ"]:
            out["eq"] = ast.literal_eval(node.value)
        elif names == ["OUT_GAIN"]:
            out["gain"] = ast.literal_eval(node.value)
        elif names == ["CONTOUR"]:
            out["contour"] = ast.literal_eval(node.value)
        elif names == ["EN_WORDS_SRC"]:
            out["en_words"] = ast.literal_eval(node.value)
        elif names == ["EN_RULES_SRC"]:
            out["en_rules"] = ast.literal_eval(node.value)
        elif (
            isinstance(node.value, ast.Call)
            and getattr(node.value.func, "id", "") == "unpack"
        ):
            args = node.value.args
            if names == ["A", "U", "O", "H"]:
                for arg in args[:-1]:
                    ru_parts.append(ast.literal_eval(arg))
                out["ru_freq"] = ast.literal_eval(args[-1])
            elif names == ["AE", "UE", "OE", "HE"]:
                for arg in args[:-2]:
                    en_parts.append(ast.literal_eval(arg))
                out["en_freq"] = ast.literal_eval(args[-2])
    out["ru_b64"] = base64.b64encode(b"".join(ru_parts)).decode("ascii")
    out["en_b64"] = base64.b64encode(b"".join(en_parts)).decode("ascii")
    return out


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>small-tts Russian — демо в браузере</title>
<style>
  :root { color-scheme: light dark; }
  body { font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif; margin: 0; padding: 24px; max-width: 760px; }
  h1 { font-size: 1.4rem; margin: 0 0 4px; }
  p.lead { margin: 0 0 18px; opacity: .75; font-size: .92rem; }
  textarea { width: 100%; box-sizing: border-box; min-height: 90px; font: inherit; padding: 10px; border-radius: 8px; border: 1px solid #8884; resize: vertical; }
  .row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-top: 12px; }
  button { font: inherit; padding: 9px 16px; border-radius: 8px; border: 1px solid #8884; cursor: pointer; background: #5511ff14; }
  button:disabled { opacity: .5; cursor: progress; }
  .presets { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; }
  .presets button { padding: 5px 10px; font-size: .85rem; background: transparent; }
  #status { font-size: .9rem; opacity: .8; }
  code { font-size: .85em; }
  footer { margin-top: 28px; font-size: .82rem; opacity: .65; }
</style>
</head>
<body>
<h1>small-tts Russian</h1>
<p class="lead">Русский и английский синтез речи (включая смешанные тексты) целиком в браузере: G2P, сети, вокодер и Web Audio на чистом JavaScript. Без сервера и зависимостей.</p>
<textarea id="text" spellcheck="false">Привет, как дела?</textarea>
<div class="row">
  <button id="speakBtn">Синтезировать и проиграть</button>
  <button id="wavBtn" disabled>Скачать WAV</button>
  <span id="status"></span>
</div>
<div class="presets">
  <button data-t="Привет, как дела?">Привет, как дела?</button>
  <button data-t="Сегодня хорошая погода.">Погода</button>
  <button data-t="Ты слышишь мой голос?">Вопрос</button>
  <button data-t="Москва — столица России.">Москва</button>
  <button data-t="Я люблю читать книги.">Книги</button>
  <button data-t="Hello, world! 50% ready?">English + %</button>
  <button data-t="Привет, hello! Цена 50% от 100 рублей.">Mixed + %</button>
</div>
<footer>Работает офлайн после загрузки страницы. Модель обучена на синтетическом корпусе TeraTTS (ru_m5); это база, возможны артефакты.</footer>
<script>
// ===================== Russian G2P =====================
const VOWELS_P = 'aA@oueiIy';
const CONS_HARD = 'pbtdkgfvszxmnlr';
const CONS_SOFT = 'PBTDKGFVSZXMNLR';
const HARD_ONLY_P = 'qwc';
const SOFT_ONLY_P = 'CWJ';
const P = ' ' + VOWELS_P + CONS_HARD + CONS_SOFT + HARD_ONLY_P + SOFT_ONLY_P;
const V = VOWELS_P;
const N = P.length;
const PITCH_REF = 120;

const VOWELS = 'аеёиоуыэюя';
const UVOWELS = 'АЕЁИОУЫЭЮЯ';
const CONS = 'бвгджзйклмнпрстфхцчшщ';
const HARD_ONLY = 'жшц';
const SOFT_ONLY = 'чщй';
const VOICED_OBS = 'бвгджз';
const VOICELESS_OBS = 'пфктшсхцчщ';
const DEVOICE = { 'б': 'п', 'в': 'ф', 'г': 'к', 'д': 'т', 'ж': 'ш', 'з': 'с' };
const VOICE = { 'п': 'б', 'ф': 'в', 'к': 'г', 'т': 'д', 'ш': 'ж', 'с': 'з' };
const NO_OGO = new Set('много строго долго дорого немного убого благо иго танго манго'.split(' '));
const WEAK = new Set(('в во на с со к ко по о об обо от ото до из изо за у при про под подо над без безо ' +
  'для и а но да не ни бы б же ж ли ль то как').split(' '));
const PROCLITICS = new Set('в во с со к ко об от из под над без через перед'.split(' '));
const STRESS = @STRESS@;
const STRESS_B64 = @STRESS_B64@;
const STRESS_SUFFIX = @STRESS_SUFFIX@;
const SPECIAL = @SPECIAL@;
const EQ = @EQ@;
const OUT_GAIN = @OUT_GAIN@;
const CONTOUR = @CONTOUR@;
const EN_WORDS_SRC = @EN_WORDS_SRC@;
const EN_RULES_SRC = @EN_RULES_SRC@;
const CLITIC = new Set('и а о у во со ко по за на до не ни бы же ли то от из об при про под над без для'.split(' '));

const TAG = { 'п': 'p', 'б': 'b', 'т': 't', 'д': 'd', 'к': 'k', 'г': 'g', 'ф': 'f', 'в': 'v',
  'с': 's', 'з': 'z', 'ш': 'w', 'ж': 'q', 'щ': 'W', 'х': 'x', 'ч': 'C', 'м': 'm',
  'н': 'n', 'л': 'l', 'р': 'r', 'й': 'J', 'ц': 'c' };
const SOFT_PAIR = new Set('pbtdkgfvszxmnlr'.split(''));
const IOT = { 'я': 'а', 'ё': 'о', 'ю': 'у', 'е': 'э' };
const VOWEL_SYMS = { 'а': 'a', 'о': 'o', 'у': 'u', 'э': 'e', 'и': 'i' };

function has(obj, k) { return Object.prototype.hasOwnProperty.call(obj, k); }

function extractMarked(raw) {
  const chars = []; let stress = null, vcount = 0, pending = false;
  for (const ch of raw) {
    if (ch === '\u0301') { if (vcount > 0) stress = vcount - 1; continue; }
    if (ch === '+') {
      if (chars.length && VOWELS.includes(chars[chars.length - 1])) stress = vcount - 1;
      else pending = true;
      continue;
    }
    const c = ch.toLowerCase();
    if (VOWELS.includes(c)) { if (pending) { stress = vcount; pending = false; } vcount++; }
    chars.push(c);
  }
  return [chars.join(''), stress];
}

const STRESS_ALPHABET = 'абвгдежзийклмнопрстуфхцчшщъыьэюя';
let STRESS_BIG = null;
let STRESS_SUFFIX_MAP = null;

function loadStressTables() {
  if (STRESS_BIG !== null) return;
  const data = b64ToBytes(STRESS_B64);
  const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const count = dv.getUint32(0, false);
  let pos = 4, buf = 0, nbits = 0;
  function get(n) {
    while (nbits < n) { buf = (buf << 8) | data[pos++]; nbits += 8; }
    nbits -= n;
    const v = (buf >>> nbits) & ((1 << n) - 1);
    buf &= (1 << nbits) - 1;
    return v;
  }
  const table = Object.create(null);
  let prev = [];
  for (let i = 0; i < count; i++) {
    const plen = get(6), slen = get(6), st = get(5);
    const chars = [];
    for (let j = 0; j < slen; j++) chars.push(STRESS_ALPHABET[get(5)]);
    const w = prev.slice(0, plen).concat(chars);
    table[w.join('')] = st;
    prev = w;
  }
  STRESS_BIG = table;
  const suf = Object.create(null);
  for (const ln of STRESS_SUFFIX.split('\n')) {
    const k = ln.indexOf('\t');
    if (k >= 0) suf[ln.slice(0, k)] = parseInt(ln.slice(k + 1), 10);
  }
  STRESS_SUFFIX_MAP = suf;
}

function lookupStress(w) {
  if (w.includes('ё')) {
    let cnt = 0; const pre = w.slice(0, w.indexOf('ё'));
    for (const c of pre) if (VOWELS.includes(c)) cnt++;
    return cnt;
  }
  loadStressTables();
  const w2 = w.replace(/ё/g, 'е');
  if (has(STRESS_BIG, w)) return STRESS_BIG[w];
  if (has(STRESS_BIG, w2)) return STRESS_BIG[w2];
  if (has(STRESS, w)) return STRESS[w];
  if (has(STRESS, w2)) return STRESS[w2];
  return null;
}

const STRESS_SUFFIXES = [
  ['овать', 1], ['евать', 1], ['ировать', 3], ['ация', 2], ['яция', 2],
  ['ение', 3], ['ание', 3], ['яние', 3], ['ость', 2], ['есть', 2],
  ['изм', 1], ['ист', 1], ['истк', 2], ['ическ', 3], ['тельн', 3],
  ['овка', 2], ['евка', 2], ['атор', 2], ['ятор', 2], ['метр', 2],
  ['граф', 2], ['ура', 2], ['ажа', 2], ['ент', 1], ['ант', 1],
  ['ия', 2], ['ие', 2], ['ию', 2], ['ии', 2], ['ое', 2], ['ая', 2],
  ['ые', 2], ['ие', 2], ['ться', 2], ['тся', 2], ['ить', 1], ['ать', 1],
  ['ять', 1], ['еть', 1], ['нуть', 2],
];

function guessStress(w) {
  let nv = 0; for (const c of w) if (VOWELS.includes(c)) nv++;
  if (nv <= 1) return 0;
  if (w.includes('ё')) {
    let cnt = 0; for (const c of w.slice(0, w.indexOf('ё'))) if (VOWELS.includes(c)) cnt++;
    return cnt;
  }
  const st = lookupStress(w);
  if (st !== null) return Math.min(st, nv - 1);
  loadStressTables();
  for (let k = Math.min(6, w.length); k >= 2; k--) {
    const suf = w.slice(w.length - k);
    if (has(STRESS_SUFFIX_MAP, suf)) {
      const back = STRESS_SUFFIX_MAP[suf];
      return Math.max(0, Math.min(nv - 1, nv - 1 - back));
    }
  }
  for (const [suf, back] of STRESS_SUFFIXES) {
    if (w.length > suf.length + 1 && w.endsWith(suf)) return Math.max(0, nv - back);
  }
  return Math.max(0, nv - 2);
}

function parseSpecialStress(sp) {
  let clean = [], sv = 0, vi = 0;
  for (const c of sp) {
    if (UVOWELS.includes(c)) { sv = vi; clean.push(c.toLowerCase()); vi++; }
    else { clean.push(c.toLowerCase()); if (VOWELS.includes(c.toLowerCase())) vi++; }
  }
  return [clean.join(''), sv];
}

function consonantSym(ch, soft) {
  const tag = TAG[ch];
  if (soft && SOFT_PAIR.has(tag)) return tag.toUpperCase();
  return tag;
}

const SIMPLIFY = [
  ['сч', 'щ'], ['зч', 'щ'], ['жч', 'щ'], ['тс', 'ц'], ['дс', 'ц'],
  ['стн', 'сн'], ['здн', 'зн'], ['рдц', 'рц'], ['лнц', 'нц'], ['вств', 'ств'],
  ['стл', 'сл'], ['ндск', 'нск'], ['нтск', 'нск'], ['здц', 'зц'],
];

function analyzeWord(raw, next_first) {
  next_first = next_first || '';
  const [w0r, stress0] = extractMarked(raw);
  const w0 = w0r;
  if (!w0) return [];
  let stress = stress0;
  let w;
  const special = has(SPECIAL, w0);
  const clitic = stress === null && !special && CLITIC.has(w0);
  if (special) {
    const [clean, sv] = parseSpecialStress(SPECIAL[w0]);
    w = clean;
    if (stress === null) stress = sv;
  } else {
    if (stress === null && !clitic) stress = guessStress(w0);
    w = w0;
    if (w.length > 4 && !NO_OGO.has(w) && (w.endsWith('ого') || w.endsWith('его'))) {
      w = w.slice(0, -2) + 'во';
    }
    if (w.length > 4 && w.endsWith('ться')) w = w.slice(0, -4) + 'ца';
    else if (w.length > 3 && w.endsWith('тся')) w = w.slice(0, -3) + 'ца';
    for (const [a, b] of SIMPLIFY) w = w.split(a).join(b);
  }

  // units: ['V', vc, after_soft] | ['C', ch, soft, gem]
  const units = [];
  let i = 0; const n = w.length;
  while (i < n) {
    const c = w[i];
    if (c === 'ь' || c === 'ъ') { i++; continue; }
    if (VOWELS.includes(c)) {
      const prev_c = i > 0 ? w[i - 1] : '';
      const iotated = has(IOT, c);
      if (iotated && (i === 0 || VOWELS.includes(prev_c) || prev_c === 'ь' || prev_c === 'ъ')) {
        units.push(['C', 'й', true, false]);
        units.push(['V', IOT[c], true]);
      } else {
        const lastU = units.length ? units[units.length - 1] : null;
        const after_hard = !!(lastU && lastU[0] === 'C' && HARD_ONLY.includes(lastU[1]));
        if (iotated) {
          const base_v = IOT[c];
          if (after_hard) {
            units.push(['V', c === 'е' ? 'ы' : base_v, false]);
          } else {
            if (lastU && lastU[0] === 'C') lastU[2] = true;
            units.push(['V', base_v, true]);
          }
        } else if (c === 'и') {
          if (after_hard) units.push(['V', 'ы', false]);
          else {
            if (lastU && lastU[0] === 'C') lastU[2] = true;
            units.push(['V', 'и', true]);
          }
        } else {
          units.push(['V', c, false]);
        }
      }
      i++;
    } else if (CONS.includes(c)) {
      let gem = (i + 1 < n && w[i + 1] === c && !'йцчщ'.includes(c));
      if (gem) i++;
      const nxt = i + 1 < n ? w[i + 1] : '';
      const soft = SOFT_ONLY.includes(c) || (!HARD_ONLY.includes(c) && nxt === 'ь');
      units.push(['C', c, soft, gem]);
      i++;
    } else {
      i++;
    }
  }

  // voicing assimilation / final devoicing
  let right_voice = null;
  if (next_first) {
    if ('бгджз'.includes(next_first)) right_voice = 'V';
    else if (VOICELESS_OBS.includes(next_first)) right_voice = 'U';
  }
  for (let k = units.length - 1; k >= 0; k--) {
    const u = units[k];
    if (u[0] === 'V') { right_voice = null; continue; }
    const ch = u[1];
    const is_last = k === units.length - 1;
    if (ch === 'в') {
      if (right_voice === 'U' || (is_last && !PROCLITICS.has(w0) && right_voice !== 'V')) {
        u[1] = 'ф'; right_voice = 'U';
      } else right_voice = null;
    } else if (VOICED_OBS.includes(ch)) {
      if (right_voice === 'U' || (is_last && !(PROCLITICS.has(w0) && right_voice === 'V'))) {
        u[1] = DEVOICE[ch]; right_voice = 'U';
      } else right_voice = 'V';
    } else if (VOICELESS_OBS.includes(ch)) {
      if (right_voice === 'V' && has(VOICE, ch)) { u[1] = VOICE[ch]; right_voice = 'V'; }
      else right_voice = 'U';
    } else right_voice = null;
  }

  // vowel reduction + output phones
  const v_indices = [];
  for (let k = 0; k < units.length; k++) if (units[k][0] === 'V') v_indices.push(k);
  const nv = v_indices.length;
  let s_unit = -1, pretonic_unit = -1;
  if (nv && stress !== null) {
    stress = Math.max(0, Math.min(stress, nv - 1));
    s_unit = v_indices[stress];
    pretonic_unit = stress > 0 ? v_indices[stress - 1] : -1;
  }
  const out = [];
  for (let k = 0; k < units.length; k++) {
    const u = units[k];
    if (u[0] === 'V') {
      const vc = u[1], after_soft = u[2];
      const is_str = k === s_unit;
      const is_pre = (k === pretonic_unit) || (k === 0) || (clitic && nv === 1);
      const is_end = k === units.length - 1;
      let sym;
      if (is_str) sym = has(VOWEL_SYMS, vc) ? VOWEL_SYMS[vc] : 'y';
      else {
        if (vc === 'а' || vc === 'о') {
          if (after_soft) sym = is_end ? 'A' : 'I';
          else if (is_pre) sym = 'A';
          else sym = '@';
        } else if (vc === 'э') sym = after_soft ? 'I' : '@';
        else if (vc === 'и') sym = 'I';
        else if (vc === 'у') sym = 'u';
        else sym = 'y';
      }
      out.push({ sym, stressed: is_str, soft: !!after_soft, gem: false });
    } else {
      const ch = u[1], soft = u[2], gem = u[3];
      out.push({ sym: consonantSym(ch, soft), stressed: false, soft: !!soft, gem: !!gem });
    }
  }
  return out;
}

function phones(ws) {
  const result = [];
  const clean_ws = ws.map(w => extractMarked(w)[0]);
  for (let j = 0; j < ws.length; j++) {
    const nxt_w = j + 1 < clean_ws.length ? clean_ws[j + 1] : '';
    const nxt_c = nxt_w.slice(0, 1);
    const ps = analyzeWord(ws[j], nxt_c);
    if (!ps.length) continue;
    const weak = WEAK.has(clean_ws[j]);
    let k = -1;
    for (let i = 0; i < ps.length; i++) if (ps[i].stressed) { k = i; break; }
    for (let i = 0; i < ps.length; i++) {
      const p = ps[i];
      const in_str = (k >= 0 && Math.abs(k - i) <= 1) || p.stressed;
      result.push([
        P.indexOf(p.sym),
        (i === 0 ? 1 : 0) - 0.5,
        (i + 1 === ps.length ? 1 : 0) - 0.5,
        (in_str ? 1 : 0) - 0.5,
        j === ws.length - 1 ? 1 : 0,
        weak ? 1 : 0,
        p.stressed ? 1 : 0,
        j,
      ]);
    }
  }
  return result;
}

const LAT = {
  'shch': 'щ', 'sch': 'ш', 'sh': 'ш', 'ch': 'ч', 'zh': 'ж', 'ts': 'ц', 'th': 'с',
  'ph': 'ф', 'qu': 'кв', 'ck': 'к', 'kh': 'х', 'yo': 'ё', 'yu': 'ю', 'ya': 'я',
  'ye': 'е', 'oo': 'у', 'ee': 'и', 'ai': 'ай', 'ay': 'эй', 'ey': 'эй', 'oy': 'ой',
  'oi': 'ой', 'ou': 'ау', 'ow': 'оу', 'a': 'а', 'b': 'б', 'c': 'к', 'd': 'д',
  'e': 'э', 'f': 'ф', 'g': 'г', 'h': 'х', 'i': 'и', 'j': 'дж', 'k': 'к', 'l': 'л',
  'm': 'м', 'n': 'н', 'o': 'о', 'p': 'п', 'q': 'к', 'r': 'р', 's': 'с', 't': 'т',
  'u': 'у', 'v': 'в', 'w': 'в', 'x': 'кс', 'y': 'и', 'z': 'з',
};

function translit(w) {
  if (w === 'tts') return 'тэтээс';
  if (w === 'python') return 'пайтон';
  if (w === 'ai') return 'эйай';
  let out = '', i = 0;
  while (i < w.length) {
    let hit = '';
    for (const k of [4, 3, 2, 1]) {
      const sub = w.slice(i, i + k);
      if (has(LAT, sub)) { hit = LAT[sub]; i += k; break; }
    }
    if (hit) out += hit; else i++;
  }
  return out;
}

const N0 = 'ноль один два три четыре пять шесть семь восемь девять'.split(' ');
const N0F = 'ноль одна две три четыре пять шесть семь восемь девять'.split(' ');
const N10 = ('десять одиннадцать двенадцать тринадцать четырнадцать ' +
  'пятнадцать шестнадцать семнадцать восемнадцать девятнадцать').split(' ');
const N20 = ['', '', 'двадцать', 'тридцать', 'сорок', 'пятьдесят', 'шестьдесят', 'семьдесят', 'восемьдесят', 'девяносто'];
const N100 = ['', 'сто', 'двести', 'триста', 'четыреста', 'пятьсот', 'шестьсот', 'семьсот', 'восемьсот', 'девятьсот'];

function triad(n, fem) {
  fem = !!fem;
  const out = [];
  const h = Math.floor(n / 100), r = n % 100;
  if (h) out.push(N100[h]);
  if (r >= 10 && r < 20) out.push(N10[r - 10]);
  else {
    const t = Math.floor(r / 10), u = r % 10;
    if (t >= 2) out.push(N20[t]);
    if (u) out.push((fem ? N0F : N0)[u]);
  }
  return out;
}
function unitForm(n, forms) {
  const r = n % 100;
  if (r >= 11 && r <= 19) return forms[2];
  const u = r % 10;
  return u === 1 ? forms[0] : (u >= 2 && u <= 4) ? forms[1] : forms[2];
}
function unitFormStr(s, forms) {
  const r = s.length >= 2 ? parseInt(s.slice(-2), 10) : parseInt(s, 10);
  if (r >= 11 && r <= 19) return forms[2];
  const u = r % 10;
  return u === 1 ? forms[0] : (u >= 2 && u <= 4) ? forms[1] : forms[2];
}
function numWords(s, fem) {
  fem = !!fem;
  if (!s) return [];
  if ((s.length > 1 && s[0] === '0') || s.length > 9) return [...s].map(c => N0[+c]);
  const n = parseInt(s, 10);
  if (n === 0) return ['ноль'];
  const out = [];
  let m = Math.floor(n / 1000000), r = n % 1000000;
  const th = Math.floor(r / 1000); r = r % 1000;
  if (m) { out.push(...triad(m, false)); out.push(unitForm(m, ['миллион', 'миллиона', 'миллионов'])); }
  if (th) { out.push(...triad(th, true)); out.push(unitForm(th, ['тысяча', 'тысячи', 'тысяч'])); }
  if (r) out.push(...triad(r, fem));
  return out;
}
function ruDecimalWords(ip, fp) {
  let out = numWords(ip, true);
  if (!out.length) out = ['ноль'];
  const nLast = ip ? +ip[ip.length - 1] : 0;
  out.push(nLast === 1 ? 'целая' : 'целых');
  if (fp.length <= 3) {
    const ftxt = fp.replace(/^0+/, '') || '0';
    out.push(...numWords(ftxt, true));
    const singular = fp[fp.length - 1] === '1' && !fp.endsWith('11');
    if (fp.length === 1) out.push(singular ? 'десятая' : 'десятых');
    else if (fp.length === 2) out.push(singular ? 'сотая' : 'сотых');
    else out.push(singular ? 'тысячная' : 'тысячных');
  } else {
    out.push('точка');
    for (const c of fp) out.push(N0[+c]);
  }
  return out;
}
function ruPercentWords(tok) {
  let neg = tok.startsWith('-');
  if (neg) tok = tok.slice(1);
  let out;
  if (tok.includes('.') || tok.includes(',')) {
    const p = tok.split(/[.,]/);
    out = ruDecimalWords(p[0], p[1]).concat(['процента']);
  } else {
    out = numWords(tok, false);
    out.push(unitFormStr(tok, ['процент', 'процента', 'процентов']));
  }
  if (neg) out = ['минус', ...out];
  return out;
}
function ruNumberToken(tok) {
  let neg = tok.startsWith('-');
  if (neg) tok = tok.slice(1);
  let out;
  if (tok.includes('.') || tok.includes(',')) {
    const p = tok.split(/[.,]/);
    out = ruDecimalWords(p[0], p[1]);
  } else {
    out = numWords(tok, false);
  }
  if (neg) out = ['минус', ...out];
  return out;
}
const RU_PCT_RE = /(?<![\p{L}\p{N}_])(-?)(\d+(?:[.,]\d+)?)\s*%/gu;
const RU_NUM_RE = /(?<![\p{L}\p{N}_])(-?)(\d+(?:[.,]\d+)?)/gu;
function expandRuNumbers(text) {
  text = text.replace(RU_PCT_RE, (m, neg, num) => ruPercentWords(neg + num).join(' '));
  return text.replace(RU_NUM_RE, (m, neg, num) => ruNumberToken(neg + num).join(' '));
}

function phrases(text) {
  text = expandRuNumbers(text);
  const result = [];
  let ws = [], w = '';
  const flush_w = () => {
    if (w) {
      if (/[a-z]/.test(w.toLowerCase())) w = translit(w.toLowerCase());
      if (w) { for (let i = 0; i < w.length; i += 80) ws.push(w.slice(i, i + 80)); }
      w = '';
    }
  };
  const s = text.trim() + '.';
  for (let idx = 0; idx < s.length; idx++) {
    const c = s[idx], cl = c.toLowerCase();
    if ((cl >= 'а' && cl <= 'я') || cl === 'ё' || c === '\u0301' || (cl >= 'a' && cl <= 'z')) {
      w += c;
    } else if (c === '+' && (w || (idx + 1 < s.length && VOWELS.includes(s[idx + 1].toLowerCase())))) {
      w += c;
    } else if (c === '-' && w) { flush_w(); }
    else {
      flush_w();
      if (ws.length && ('.,!?;:\n—–…'.includes(c) || ws.length > 26)) {
        const punc = (c === '—' || c === '–') ? ',' : (c === '…' ? '.' : c);
        result.push([ws.slice(), punc]);
        ws = [];
      }
    }
  }
  return result;
}

// ===================== weights (base-92 rANS) =====================
const PACKED_B64 = @PACKED_B64@;
const PACKED_FREQ = @PACKED_FREQ@;
const EN_B64 = @EN_B64@;
const EN_FREQ = @EN_FREQ@;
function b64ToBytes(b64) {
  const bin = atob(b64.replace(/\s+/g, ''));
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
function unpack(data, freq, shapes) {
  shapes = shapes || [[235, 44], [40, 44], [41, 40], [156, 18]];
  const lut = [];
  for (let i = 0; i < freq.length; i++) {
    const n = freq[i];
    const start = lut.length;
    for (let k = 0; k < n; k++) lut.push([i - 31, n, start]);
  }
  let state = 0, pos = 0;
  function row(size) {
    const out = [];
    for (let k = 0; k < size; k++) {
      while (state < (1 << 24)) {
        const c = data[pos++];
        state = state * 92 + c - 33 - (c > 34 ? 1 : 0) - (c > 92 ? 1 : 0);
      }
      const block = Math.floor(state / 4096), offset = state % 4096;
      const e = lut[offset];
      state = block * e[1] + offset - e[2];
      out.push(e[0]);
    }
    return out;
  }
  return shapes.map(([m, nn]) => { const mat = []; for (let r = 0; r < m; r++) mat.push(row(nn)); return mat; });
}
const [A, U, O, H] = unpack(b64ToBytes(PACKED_B64), PACKED_FREQ);
const [AE, UE, OE, HE] = unpack(b64ToBytes(EN_B64), EN_FREQ, [[210, 44], [40, 44], [41, 40], [141, 18]]);

// ===================== synthesis engine =====================
function dot(x, y) { let s = 0; for (let i = 0; i < x.length; i++) s += x[i] * y[i]; return s; }
function tanh(x) { return 2 / (1 + Math.pow(2.718281828, -2 * x)) - 1; }
function pyRound(x) {
  const f = Math.floor(x), d = x - f;
  if (d < 0.5) return f;
  if (d > 0.5) return f + 1;
  return (f % 2 === 0) ? f : f + 1;
}
function v1jReal(x) { return Math.cos(Math.PI / 2 * x); }
function v1jImag(x) { return Math.sin(Math.PI / 2 * x); }

function plan(ws, punc) {
  const ps = phones(ws);
  const spans = [], pitch = [], beats = [];
  for (let i = 0; i < ps.length; i++) {
    const [c, b, e, s, last, weak, peak, j] = ps[i];
    const l = i ? ps[i - 1][0] : 0;
    const d = ps.length - 1 - i;
    const r = d ? ps[i + 1][0] : 0;
    const q = punc === '?' ? 1 : 0;
    const g = [b, e, s, last, weak, peak, j === 0 ? 1 : 0, i / ps.length - 0.5,
      1 / (1 + i * 0.4), 1 / (1 + d * 0.4), d < 3 ? 1 : 0, q, q / (1 + d * 0.3), V.includes(P[c]) ? 1 : 0, 1];
    const rows = [H[c], H[N + l], H[2 * N + r], ...H.slice(3 * N, H.length - 3)];
    const h = [];
    for (let jj = 0; jj < 18; jj++) {
      let acc = rows[0][jj] + rows[1][jj] + rows[2][jj];
      for (let kk = 3; kk < rows.length; kk++) acc += rows[kk][jj] * g[kk - 3];
      h.push(tanh(acc / 16));
    }
    const logdur = dot(h, H[H.length - 3]) / 16;
    const a = dot(h, H[H.length - 2]) / 16;
    const u = dot(h, H[H.length - 1]) / 16;
    const n = Math.max(7, Math.min(47, pyRound(16 * Math.pow(2, logdur / 1.7) * (1 - 0.14 * weak) + 1.5)));
    spans.push([l, c, r, b, e, s, n, weak]);
    if (peak && !weak) beats.push([pitch.length + n * 0.47, v1jReal(j * 1.38)]);
    for (let k = 0; k < n; k++) pitch.push(a + (u - a) * ((k + 0.5) / n - 0.26) * 2);
  }
  const size = pitch.length;
  if (!size) return [spans, pitch];
  for (let pass = 0; pass < 3; pass++) {
    const ext = [];
    for (let k = 0; k < 6; k++) ext.push(pitch[0]);
    for (const v of pitch) ext.push(v);
    for (let k = 0; k < 6; k++) ext.push(pitch[pitch.length - 1]);
    const np = new Array(size);
    for (let jj = 0; jj < size; jj++) {
      let s = 0;
      for (let k = 0; k < 13; k++) s += ext[jj + k];
      np[jj] = s / 13;
    }
    pitch.length = 0; pitch.push(...np);
  }
  for (const [pos, y] of beats) {
    const lo = Math.max(0, Math.trunc(pos) - 61), hi = Math.min(size, Math.trunc(pos) + 62);
    for (let k = lo; k < hi; k++) pitch[k] += (0.18 + 0.41 * y) * Math.pow(2.71828, -Math.pow((k - pos) / 25, 2));
  }
  return [spans, pitch];
}

function predict(l, c, r, b, e, s, d, t) {
  const rows = [A[c], A[N + c], A[2 * N + c], A[3 * N + l], A[4 * N + r], ...A.slice(5 * N)];
  const h = [];
  for (let j = 0; j < 44; j++) {
    const x = rows[0][j], y = rows[1][j], w = rows[2][j], u = rows[3][j], v = rows[4][j];
    const a = rows[5][j], f = rows[6][j], g = rows[7][j], m = rows[8][j], jj = rows[9][j];
    const val = x + y * t + w * t * t + u * (1 - t) * (1 - t) / 4 + v * (1 + t) * (1 + t) / 4 +
      0.65 * (b * a + e * f + s * g) + d * m + jj;
    h.push(tanh(val * 2.2 / 15));
  }
  const h2 = U.map(row => tanh(dot(row, h) * 1.45 / 15));
  return O.map(row => dot(row, h2) * 1.7 / 15);
}

const VOICELESS = 'ptkfswcxPTKFSXCW';
function spectrum(c, t, s, out) {
  const v = VOICELESS.includes(c) ? 0 : Math.min(1, Math.max(0, (out[0] / 7 + 0.5) * 1.14 - 0.066)) * 0.85;
  const x = [];
  for (let i = 0; i < 40; i++) {
    x.push(out[1 + i] - Math.min((i + 1) * 0.39 + 1.75, 6.3) + EQ[i]);
  }
  let sum = 0;
  for (const a of x) sum += Math.pow(4, a);
  const rms = Math.pow(Math.sqrt(sum) + 0.3, -0.15);
  return [v, x, rms];
}

function phrase(ws, punc) {
  const [spans, pitch] = plan(ws, punc);
  const frames = [];
  let i = 0;
  for (const span of spans) {
    const [l, c, r, b, e, s, n, weak] = span;
    let g = n / 17, j = 0;
    while (g < 0.7) { g *= 2; j -= 1; }
    while (g > 1.4) { g /= 2; j += 1; }
    const d = 0.46 * (j + 2.88539 * (g - 1) / (g + 1));
    for (let k = 0; k < n; k++) {
      const t = (k + 0.5) / n;
      const left = pitch.length - i;
      let f = PITCH_REF - 1 + pitch[i] * 20 + 4 * v1jImag(i * 0.036);
      f += Math.pow(Math.max(0, 1 - left / 69), 1.6) * (CONTOUR[punc] !== undefined ? CONTOUR[punc] : 16.0);
      const [v, x, rms0] = spectrum(P[c], t, s, predict(l, c, r, b, e, s, d, t * 2 - 1));
      let rms = rms0;
      const si = v1jImag(i * 0.029);
      rms *= 0.87 + 0.19 * si * si;
      rms *= 1 - 0.24 * weak + 0.094 * pitch[i] + 0.1 * s;
      frames.push([Math.min(300, Math.max(60, f)), v, x, rms * (1 - 0.55 * Math.pow(Math.max(0, 1 - left / 32), 2))]);
      i += 1;
    }
  }
  return frames;
}

function frames(text) {
  const pause = [183, 0, null, 0];
  const out = [];
  for (let k = 0; k < 20; k++) out.push(pause);
  let found = false;
  for (const [ws, punc] of phrases(text)) {
    found = true;
    out.push(...phrase(ws, punc));
    const np = ',;:'.includes(punc) ? 31 : 57;
    for (let k = 0; k < np; k++) out.push(pause);
  }
  if (!found) throw new Error('expected Russian text or digits');
  return out;
}

// ===================== vocoder =====================
const rev = [];
for (let i = 0; i < 256; i++) {
  let v = i, r = 0;
  for (let k = 0; k < 8; k++) { r = (r << 1) | (v & 1); v >>= 1; }
  rev.push(r);
}
const stages = [1, 2, 4, 8, 16, 32, 64, 128].map(n => {
  const roots = [];
  for (let i = 0; i < n; i++) roots.push([Math.cos(Math.PI * i / n), Math.sin(Math.PI * i / n)]);
  return roots;
});
const windowArr = [];
for (let i = 0; i < 256; i++) windowArr.push(Math.sin(Math.PI * i / 256));

function fft(x) {
  const y = new Array(256);
  for (let i = 0; i < 256; i++) { const c = x[rev[i]] || [0, 0]; y[i] = [c[0], c[1]]; }
  for (const roots of stages) {
    const n = roots.length;
    for (let j = 0; j < 256; j += 2 * n) {
      for (let k = 0; k < n; k++) {
        const z = roots[k];
        const ia = j + k, ib = ia + n;
        const a = y[ia], b = y[ib];
        const br = b[0] * z[0] - b[1] * z[1];
        const bi = b[0] * z[1] + b[1] * z[0];
        y[ia] = [a[0] + br, a[1] + bi];
        y[ib] = [a[0] - br, a[1] - bi];
      }
    }
  }
  return y;
}

const bands = (() => {
  const edges = [];
  for (let f = 0; f <= 3200; f += 100) edges.push(f);
  edges.push(3500, 3800, 4150, 4600, 5200, 5900, 6700, 7600, 8000);
  const res = [];
  let i = 0;
  for (let j = 0; j < 129; j++) {
    const f = 16000 * j / 256;
    while (edges[i + 1] < f) i++;
    const a = (f - edges[i]) / (edges[i + 1] - edges[i]);
    const damp = 0.998 - Math.min(0.31, 0.30 * Math.pow(f / 3500, 2)) - 0.54 * Math.min(1, Math.pow(f / 4800, 2));
    res.push([i, 1 - a, a, damp]);
  }
  return res;
})();

function filterFrame(w, prev, x, nxt, v) {
  const prevX = prev || x, nxtX = nxt || x;
  const xs = [];
  for (let i = 0; i < x.length; i++) xs.push(xs.length === -1 ? 0 : (0.30 * prevX[i] + 0.4 * x[i] + 0.30 * nxtX[i]));
  const arr = [xs[0] - 2, ...xs, xs[xs.length - 1] - 1.6];
  const g = bands.map(([i, l, h]) => arr[i] * l + arr[i + 1] * h);
  const cep = fft([...g, ...[...g.slice(1, 128)].reverse()].map(z => [z, 0]));
  const envIn = [];
  envIn.push([cep[0][0] / 256, cep[0][1] / 256]);
  for (let i = 1; i < 128; i++) envIn.push([cep[i][0] / 128, 0]);
  envIn.push([cep[128][0] / 256, cep[128][1] / 256]);
  for (let i = 0; i < 127; i++) envIn.push([0, 0]);
  const env = fft(envIn);
  const sig = fft(Array.from({ length: 256 }, (_, i) => {
    const wi = w[i] || [0, 0];
    return [windowArr[i] * wi[0], windowArr[i] * wi[1]];
  }));
  const band = [[0, 0]];
  for (let i = 1; i < 129; i++) {
    const a = sig[i];
    const src = sig[256 - i];
    const b = [src[0], -src[1]];
    const q = bands[i][3] * Math.pow(v, 0.73);
    const sq = Math.sqrt(q), sn = Math.sqrt(1 - q);
    const re = (a[0] + b[0]) * sq + (a[1] - b[1]) * sn;
    const im = (a[1] + b[1]) * sq - (a[0] - b[0]) * sn;
    const mag = Math.pow(2, env[i][0]);
    const ang = env[i][1] * Math.LN2;
    const wr = mag * Math.cos(ang), wi = mag * Math.sin(ang);
    band.push([re * wr - im * wi, re * wi + im * wr]);
  }
  const full = [...band];
  for (let k = 127; k >= 1; k--) full.push([band[k][0], -band[k][1]]);
  return fft(full);
}


// ===================== English engine (from tts.py) =====================
const EN_WORDS = (() => {
  const o = Object.create(null);
  for (const pair of EN_WORDS_SRC.split(/\s+/)) {
    if (!pair) continue;
    const k = pair.indexOf(':');
    if (k >= 0) o[pair.slice(0, k)] = pair.slice(k + 1);
  }
  return o;
})();
const EN_RULES = (() => {
  const o = Object.create(null);
  for (const pair of EN_RULES_SRC.split(/\s+/)) {
    if (!pair) continue;
    const k = pair.indexOf(':');
    if (k >= 0) o[pair.slice(0, k)] = pair.slice(k + 1);
  }
  return o;
})();
const EN_P = ' iIeaAOoUuV@REywrlmnNszSZfvTDhpbtdkgYWQBC';
const EN_V = 'iIeaAOoUuV@REYWQ';

function enRead(w) {
  if (has(EN_WORDS, w)) return EN_WORDS[w];
  if (w.endsWith('s') && (has(EN_WORDS, w.slice(0, -1)) || (w.length > 4 && (w.endsWith('es') || w.endsWith('ings'))
      && !(w.endsWith('ches') || w.endsWith('shes') || w.endsWith('xes') || w.endsWith('sses') || w.endsWith('zes'))))) {
    const p = enRead(w.slice(0, -1));
    return p + ('ptkfT'.includes(p[p.length - 1]) ? 's' : 'szSZBC'.includes(p[p.length - 1]) ? 'Iz' : 'z');
  }
  if (w.length > 4 && w.endsWith('ing')) {
    const r = w.slice(0, -3);
    if (has(EN_WORDS, r) || r.endsWith('y')) return enRead(r) + 'IN';
    if (has(EN_WORDS, r + 'e') || ('vnz'.includes(r[r.length - 1]) && 'io'.includes(r[r.length - 2]))) return enRead(r + 'e') + 'IN';
  }
  if (w.length > 4 && w.endsWith('ed') && !'aeiouy'.includes(w[w.length - 3])) {
    const r = w.slice(0, -2);
    const p = enRead(has(EN_WORDS, r + 'e') ? r + 'e' : r);
    return p + ('td'.includes(p[p.length - 1]) ? 'Id' : 'pkfsSTB'.includes(p[p.length - 1]) ? 't' : 'd');
  }
  let out = '';
  w = w + '_';
  while (w.length > 1) {
    const a = w[0], b = w[1] || ' ', c = w[2] || ' ', d = w[3] || ' ';
    let n = 1;
    for (const k of [4, 3, 2]) { if (w.slice(0, k) in EN_RULES) { n = k; break; } }
    const prev = out.slice(-1);
    const seen = [...out].some(v => EN_V.includes(v));
    let p;
    if (n > 1) p = EN_RULES[w.slice(0, n)];
    else if ('aeiou'.includes(a) && b && !'aeiouywx'.includes(b) && ((c === 'e' && '_ds'.includes(d)) || (c === 'y' && d === '_') || w.slice(1, 5) === 'tion')) {
      p = ['E', 'i', 'Y', 'o', 'yu']['aeiou'.indexOf(a)];
    } else if ('cg'.includes(a) && 'eiy'.includes(b)) p = a === 'c' ? 's' : 'C';
    else if (a === 'e' && 'sd'.includes(b) && c === '_' && seen) p = ('szSBCZ'.includes(prev) && b === 's' || 'td'.includes(prev) && b === 'd') ? 'I' : '';
    else if (w === 's_' && (EN_V + 'ndgbvylmrN').includes(prev)) p = 'z';
    else if (a === 'y' && b && !'aeiou_'.includes(b)) p = 'I';
    else if (w === 'y_') p = seen ? 'i' : 'Y';
    else if (w === 'le_' && !(EN_V + 'y').includes(prev)) p = '@l';
    else { p = has(EN_RULES, a) ? EN_RULES[a] : a; if (a === b) n++; }
    out += p;
    w = w.slice(n);
  }
  return out;
}

const EN_SPECIAL_STRESS = 'computer about before hello believe remember behind connection without today together tomorrow tonight example around because begin repeat above'.split(' ');
const EN_WEAK = new Set('a an the of and or to as is it on at in with for by are has that can will was from be do could would should were'.split(' '));
function enPhones(ws) {
  const result = [];
  for (let j = 0; j < ws.length; j++) {
    const w = ws[j];
    const p = enRead(w);
    const vs = [];
    for (let i = 0; i < p.length; i++) if (EN_V.includes(p[i])) vs.push(i);
    let k = 0;
    if (vs.length) {
      k = vs.find(i => p[i] !== '@');
      if (k === undefined) k = vs[0];
    }
    if (vs.length > 1 && EN_SPECIAL_STRESS.includes(w)) k = vs[1];
    const weak = EN_WEAK.has(w);
    for (let i = 0; i < p.length; i++) {
      const dist = x => Math.abs(x - i) + 0.3 * (x < i);
      const stress = Math.abs(k - i) <= 2 && p[k] !== '@' && vs.slice(0, 4).every(x => dist(x) >= dist(k));
      result.push([EN_P.indexOf(p[i]), (i === 0 ? 1 : 0) - 0.5, (i + 1 === p.length ? 1 : 0) - 0.5,
        (stress ? 1 : 0) - 0.5, j === ws.length - 1 ? 1 : 0, weak ? 1 : 0, i === k ? 1 : 0, j]);
    }
  }
  return result;
}

const EN_ONES = 'zero one two three four five six seven eight nine'.split(' ');
const EN_TEENS = 'ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(' ');
const EN_TENS = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety'];
const EN_SCALES = [[1e12, 'trillion'], [1e9, 'billion'], [1e6, 'million'], [1e3, 'thousand']];
function enUnder1000(n) {
  const out = [];
  const h = Math.floor(n / 100), r = n % 100;
  if (h) out.push(EN_ONES[h] + ' hundred');
  if (r >= 10 && r < 20) out.push(EN_TEENS[r - 10]);
  else {
    const t = Math.floor(r / 10), u = r % 10;
    if (t >= 2) out.push(EN_TENS[t]);
    if (u) out.push(EN_ONES[u]);
  }
  return out;
}
function enIntWords(n) {
  if (n === 0) return ['zero'];
  const out = [];
  for (const [scale, name] of EN_SCALES) {
    if (n >= scale) {
      const q = Math.floor(n / scale); n = n % scale;
      out.push(...enIntWords(q));
      out.push(name);
    }
  }
  if (n) out.push(...enUnder1000(n));
  return out;
}
function enNumberToken(tok) {
  let neg = tok.startsWith('-');
  if (neg) tok = tok.slice(1);
  let out;
  if (tok.includes('.') || tok.includes(',')) {
    const p = tok.split(/[.,]/);
    const ip = p[0], fp = p[1];
    if (ip.length > 1 && ip[0] === '0') out = [...ip].map(c => EN_ONES[+c]);
    else out = enIntWords(parseInt(ip, 10));
    out.push('point');
    for (const c of fp) out.push(EN_ONES[+c]);
  } else if ((tok.length > 1 && tok[0] === '0') || tok.length > 12) {
    out = [...tok].map(c => EN_ONES[+c]);
  } else {
    out = enIntWords(parseInt(tok, 10));
  }
  if (neg) out = ['minus', ...out];
  return out;
}
const EN_PCT_RE = /(?<![\p{L}\p{N}_])(-?)(\d+(?:[.,]\d+)?)\s*%/gu;
const EN_NUM_RE = /(?<![\p{L}\p{N}_])(-?)(\d+(?:[.,]\d+)?)/gu;
function expandEnNumbers(text) {
  text = text.replace(EN_PCT_RE, (m, neg, num) => enNumberToken(neg + num).concat(['percent']).join(' '));
  return text.replace(EN_NUM_RE, (m, neg, num) => enNumberToken(neg + num).join(' '));
}
function enPhrases(text) {
  text = expandEnNumbers(text);
  const result = [];
  let ws = [], w = '';
  const s = text.toLowerCase().trim() + '.';
  for (let idx = 0; idx < s.length; idx++) {
    const c = s[idx];
    if (c >= 'a' && c <= 'z') w += c;
    else if (c !== "'" && c !== '’') {
      if (w) { for (let i = 0; i < w.length; i += 80) ws.push(w.slice(i, i + 80)); w = ''; }
      if (ws.length && ('.,!?;:\n—–…'.includes(c) || ws.length > 28)) {
        const punc = (c === '—' || c === '–') ? ',' : (c === '…' ? '.' : c);
        result.push([ws.slice(), punc]);
        ws = [];
      }
    }
  }
  return result;
}

function enPlan(ws, punc) {
  const ps = enPhones(ws);
  const spans = [], pitch = [], beats = [];
  for (let i = 0; i < ps.length; i++) {
    const [c, b, e, s, last, weak, peak, j] = ps[i];
    const l = i ? ps[i - 1][0] : 0;
    const d = ps.length - 1 - i;
    const r = d ? ps[i + 1][0] : 0;
    const q = punc === '?' ? 1 : 0;
    const g = [b, e, s, last, weak, peak, j === 0 ? 1 : 0, i / ps.length - 0.5,
      1 / (1 + i * 0.4), 1 / (1 + d * 0.4), d < 3 ? 1 : 0, q, q / (1 + d * 0.3), EN_V.includes(EN_P[c]) ? 1 : 0, 1];
    const rows = [HE[c], HE[41 + l], HE[82 + r], ...HE.slice(123, HE.length - 3)];
    const h = [];
    for (let jj = 0; jj < 18; jj++) {
      let acc = rows[0][jj] + rows[1][jj] + rows[2][jj];
      for (let kk = 3; kk < rows.length; kk++) acc += rows[kk][jj] * g[kk - 3];
      h.push(tanh(acc / 16));
    }
    const logdur = dot(h, HE[HE.length - 3]) / 16;
    const a = dot(h, HE[HE.length - 2]) / 16;
    const u = dot(h, HE[HE.length - 1]) / 16;
    let n = Math.max(7, Math.min(47, pyRound(16 * Math.pow(2, logdur / 1.7) * (1 - 0.14 * weak) + 1.5)));
    if (EN_P[c] === 'v') n += 4;
    if (EN_P[c] === 't') n = Math.max(8, pyRound(n * 0.77));
    spans.push([l, c, r, b, e, s, n, weak]);
    if (peak && !weak) beats.push([pitch.length + n * 0.47, v1jReal(j * 1.38)]);
    for (let k = 0; k < n; k++) pitch.push(a + (u - a) * ((k + 0.5) / n - 0.26) * 2);
  }
  const size = pitch.length;
  if (!size) return [spans, pitch];
  for (let pass = 0; pass < 3; pass++) {
    const ext = [];
    for (let k = 0; k < 6; k++) ext.push(pitch[0]);
    for (const v of pitch) ext.push(v);
    for (let k = 0; k < 6; k++) ext.push(pitch[pitch.length - 1]);
    const np = new Array(size);
    for (let jj = 0; jj < size; jj++) {
      let s = 0;
      for (let k = 0; k < 13; k++) s += ext[jj + k];
      np[jj] = s / 13;
    }
    pitch.length = 0; pitch.push(...np);
  }
  for (const [pos, y] of beats) {
    const lo = Math.max(0, Math.trunc(pos) - 61), hi = Math.min(size, Math.trunc(pos) + 62);
    for (let k = lo; k < hi; k++) pitch[k] += (0.18 + 0.41 * y) * Math.pow(2.71828, -Math.pow((k - pos) / 25, 2));
  }
  return [spans, pitch];
}

function enPredict(l, c, r, b, e, s, d, t) {
  const rows = [AE[c], AE[41 + c], AE[82 + c], AE[123 + l], AE[164 + r], ...AE.slice(205)];
  const h = [];
  for (let j = 0; j < 44; j++) {
    const x = rows[0][j], y = rows[1][j], w = rows[2][j], u = rows[3][j], v = rows[4][j];
    const a = rows[5][j], f = rows[6][j], g = rows[7][j], m = rows[8][j], jj = rows[9][j];
    const val = x + y * t + w * t * t + u * (1 - t) * (1 - t) / 4 + v * (1 + t) * (1 + t) / 4 +
      0.65 * (b * a + e * f + s * g) + d * m + jj;
    h.push(tanh(val * 2.2 / 15));
  }
  const h2 = UE.map(row => tanh(dot(row, h) * 1.45 / 15));
  return OE.map(row => dot(row, h2) * 1.7 / 15);
}

const EN_EQ = [-120,-95,-64,-34,-4,17,33,50,66,77,84,93,102,109,112,113,116,118,119,119,
  121,124,126,129,135,140,145,149,148,147,146,146,146,129,102,89,69,57,48,34];

function enSpectrum(c, t, s, out) {
  let v = 'psSktTfhB'.includes(c) ? 0 : Math.min(1, Math.max(0, (out[0] / 7 + 0.5) * 1.14 - 0.066)) * 0.85;
  const x = [];
  for (let i = 0; i < 40; i++) x.push(out[1 + i] - Math.min((i + 1) * 0.39 + 1.75, 6.3) + EN_EQ[i] * 0.0084);
  const y = [x[0], x[0], x[0], x[0], ...x, x[39], x[39], x[39], x[39]];
  let gain = 'ptkdbgfThvD'.includes(c) ? 0.95 : 'szSZBC'.includes(c) ? 0.15 : 'mnlN'.includes(c) ? 0.08 : 0;
  if (s < 0) gain -= 0.35;
  for (let i = 0; i < 40; i++) {
    let sm = 0; for (let k = 0; k < 9; k++) sm += y[i + k];
    x[i] = x[i] + gain + 0.235 * (x[i] - sm / 9);
  }
  if ('szS'.includes(c)) for (let i = 0; i < 40; i++) x[i] += 0.27;
  if ('nm'.includes(c)) {
    v = 0.95;
    for (let i = 0; i < 40; i++) x[i] += (i < 4 ? 0.32 : i > 11 ? 0.28 : 0.45);
  }
  if (c === 'a') { const D = [-0.61, -0.65, -0.02, 0.97, 1.4, 0.86, 0.28]; for (let i = 0; i < 7; i++) x[4 + i] += D[i]; }
  if (c === 'e') for (let i = 5; i < 8; i++) x[i] += 0.23;
  if ('bdg'.includes(c)) {
    const release = Math.max(-0.5, 0.93 - 8 * Math.abs(t - 0.78));
    const lo = c === 'd' ? 0.51 : -0.47, hi = c === 'd' ? -0.41 : 0.38;
    for (let i = 0; i < 40; i++) x[i] += release + (i < 5 ? lo : i > 11 ? hi : 0);
  }
  if ('pb'.includes(c)) {
    for (let i = 0; i < 40; i++) x[i] += Math.max(0, 1 - 5 * Math.abs(t - 0.68)) * (i > 5 && i < 14 ? 1.2 : i > 17 ? -1 : 0.38);
  }
  if ('pk'.includes(c)) for (let i = 0; i < 40; i++) x[i] += Math.max(-0.65, 1.02 - 8 * Math.abs(t - 0.68));
  if (c === 'p') for (let i = 0; i < 40; i++) x[i] += (i >= 3 && i < 12 ? -0.6 : 0.58);
  if (c === 'v') {
    const h = Math.max(0, 1 - 5 * Math.pow(t - 0.5, 2));
    v = Math.min(v, 1 - 0.38 * h);
    for (let i = 0; i < 40; i++) x[i] = i < 6 ? x[i] - 0.28 * h : Math.max(x[i], -5.2 - Math.pow((i - 32) / 10, 2) + 3.8 * (h - 1));
  }
  if ('Ii'.includes(c)) for (let i = 0; i < 40; i++) x[i] += (i < 5 ? 0.53 : i > 10 ? -0.42 : -0.3);
  if (c === 'T') for (let i = 26; i < 40; i++) x[i] += 0.42;
  if (c === 't') {
    const g = Math.max(-5, -27 * Math.abs(t - 0.57));
    for (let i = 0; i < 8; i++) x[i] += 0.3;
    for (let i = 8; i < 40; i++) x[i] = Math.min(x[i] + g * 0.18 + 0.25, -1.72 + g);
    for (let i = 24; i < 40; i++) x[i] = Math.max(x[i], g - 1.86 - Math.max(0, 36 - i) * 0.07);
  }
  let sum = 0;
  for (const a of x) sum += Math.pow(4, a);
  return [v, x, Math.pow(Math.sqrt(sum) + 0.3, -0.15)];
}

const EN_CONTOUR = { '?': 49.0, ',': 24.0, '!': 16.0, ';': 24.0, ':': 24.0 };
function enPhrase(ws, punc) {
  const [spans, pitch] = enPlan(ws, punc);
  const frames = [];
  let i = 0;
  for (const span of spans) {
    const [l, c, r, b, e, s, n, weak] = span;
    let g = n / 17, j = 0;
    while (g < 0.7) { g *= 2; j -= 1; }
    while (g > 1.4) { g /= 2; j += 1; }
    const d = 0.46 * (j + 2.88539 * (g - 1) / (g + 1));
    for (let k = 0; k < n; k++) {
      const t = (k + 0.5) / n;
      const left = pitch.length - i;
      let f = 179 + pitch[i] * 20 + 4 * v1jImag(i * 0.036);
      f += Math.pow(Math.max(0, 1 - left / 69), 1.6) * (EN_CONTOUR[punc] !== undefined ? EN_CONTOUR[punc] : -8.0);
      const [v, x, rms0] = enSpectrum(EN_P[c], t, s, enPredict(l, c, r, b, e, s, d, t * 2 - 1));
      let rms = rms0;
      const si = v1jImag(i * 0.029);
      rms *= 0.87 + 0.19 * si * si;
      rms *= 1 - 0.24 * weak + 0.094 * pitch[i] + 0.1 * s;
      frames.push([Math.min(259, Math.max(117, f)), v, x, rms * (1 - 0.55 * Math.pow(Math.max(0, 1 - left / 32), 2))]);
      i += 1;
    }
  }
  return frames;
}

function enFrames(text) {
  const pause = [183, 0, null, 0];
  const out = [];
  for (let k = 0; k < 20; k++) out.push(pause);
  let found = false;
  for (const [ws, punc] of enPhrases(text)) {
    found = true;
    out.push(...enPhrase(ws, punc));
    const np = ',;:'.includes(punc) ? 31 : 57;
    for (let k = 0; k < np; k++) out.push(pause);
  }
  if (!found) throw new Error('expected English text or digits');
  return out;
}

function renderSamples(framesArr, gain) {
  let z = 123, phase = 0, step = 1;
  let w = [];
  for (let i = 0; i < 128; i++) w.push([0, 0]);
  let y = new Array(256).fill(0);
  let buf = [];
  const out = [];
  for (const frame of framesArr) {
    buf.push(frame);
    if (buf.length > 4) buf.shift();
    for (let k = 0; k < 80; k++) {
      z = (z * 48271) % 2147483647;
      w.push([0, (z / 1073741824 - 1) * 1.73205]);
      phase += frame[0] / 16000;
      if (phase >= step) {
        phase -= step;
        step = 1 + 0.008 * (z / 1073741824 - 1);
        const t = phase * 16000 / frame[0];
        const a = Math.sqrt(16000 / frame[0]) * (0.90 + 0.20 * z / 2147483648);
        w[w.length - 1][0] += a * (1 - t);
        w[w.length - 2][0] += a * t;
      }
    }
    if (buf.length < 3) continue;
    const fr = buf[buf.length - 3];
    const v = fr[1], x = fr[2], r = fr[3];
    if (x) {
      const cur = filterFrame(w, buf[0][2], x, buf[buf.length - 2][2], v);
      for (let i = 0; i < 256; i++) {
        const c = cur[i === 0 ? 0 : 256 - i];
        y[i] += windowArr[i] * c[0] * r * 80 / (256 * 256);
      }
    }
    for (let i = 0; i < 80; i++) {
      let a = y[i] * (1.74 * gain);
      a = Math.min(0.995, Math.max(-0.995, a / (1 + 0.18 * a * a)));
      out.push(Math.trunc(a * 31700));
    }
    y = y.slice(80).concat(new Array(80).fill(0));
    w = w.slice(80);
  }
  return out;
}

function speakRussianSamples(text) {
  return renderSamples(frames(text), OUT_GAIN);
}
function speakEnglishSamples(text) {
  return renderSamples(enFrames(text), 1.0);
}

function scriptLang(ch) {
  if (ch >= 'а' && ch <= 'я' || ch === 'ё') return 'ru';
  if (ch >= 'a' && ch <= 'z') return 'en';
  return null;
}
function nextLetterLang(text, i) {
  const n = text.length;
  while (i < n) {
    const lang = scriptLang(text[i].toLowerCase());
    if (lang) return lang;
    i += 1;
  }
  return 'ru';
}
function splitSegments(text) {
  const segs = [];
  let pending = '';
  const n = text.length;
  const add = (lang, piece) => {
    if (!piece) return;
    piece = pending + piece;
    pending = '';
    if (segs.length && segs[segs.length - 1][0] === lang) segs[segs.length - 1][1] += piece;
    else segs.push([lang, piece]);
  };
  let i = 0;
  while (i < n) {
    const c = text[i];
    if ((c >= '0' && c <= '9') || (c === '-' && i + 1 < n && text[i + 1] >= '0' && text[i + 1] <= '9'
        && (i === 0 || !/[0-9a-zа-яёA-ZА-ЯЁ]/.test(text[i - 1])))) {
      let j = i;
      if (text[j] === '-') j += 1;
      while (j < n && text[j] >= '0' && text[j] <= '9') j += 1;
      if (j < n && (text[j] === '.' || text[j] === ',') && j + 1 < n && text[j + 1] >= '0' && text[j + 1] <= '9') {
        j += 1;
        while (j < n && text[j] >= '0' && text[j] <= '9') j += 1;
      }
      const num = text.slice(i, j);
      let k = j;
      while (k < n && /\s/.test(text[k])) k += 1;
      const isPct = k < n && text[k] === '%';
      if (isPct) k += 1;
      const lang = segs.length ? segs[segs.length - 1][0] : nextLetterLang(text, k);
      let words;
      if (isPct) words = lang === 'en' ? enNumberToken(num).concat(['percent']) : ruPercentWords(num);
      else words = lang === 'en' ? enNumberToken(num) : ruNumberToken(num);
      add(lang, words.join(' '));
      i = isPct ? k : j;
      continue;
    }
    const lang = scriptLang(c.toLowerCase());
    if (lang) {
      let j = i + 1;
      while (j < n) {
        const cj = text[j];
        if (scriptLang(cj.toLowerCase()) === lang) j += 1;
        else if (lang === 'en' && (cj === "'" || cj === '’')) j += 1;
        else break;
      }
      add(lang, text.slice(i, j));
      i = j;
      continue;
    }
    if (segs.length) segs[segs.length - 1][1] += c;
    else pending += c;
    i += 1;
  }
  const out = [];
  for (const [lang, txt] of segs) {
    const t = txt.trim();
    if (t) out.push([lang, t]);
  }
  return out;
}
function trimAudio(samples, gapSec) {
  const n = samples.length;
  let a = 0, b = n;
  while (a < n && Math.abs(samples[a]) < 120) a += 1;
  while (b > a && Math.abs(samples[b - 1]) < 120) b -= 1;
  if (a >= b) return [];
  a = Math.max(0, a - 80);
  b = Math.min(n, b + 80);
  const out = samples.slice(a, b);
  const gap = Math.round(gapSec * 16000);
  for (let k = 0; k < gap; k++) out.push(0);
  return out;
}
function speakSamples(text) {
  const segs = splitSegments(text);
  if (!segs.length) throw new Error('expected Russian or English text or digits');
  if (segs.length === 1) {
    const [lang, chunk] = segs[0];
    return lang === 'en' ? speakEnglishSamples(chunk) : speakRussianSamples(chunk);
  }
  const out = new Array(Math.round(0.06 * 16000)).fill(0);
  const last = segs.length - 1;
  for (let idx = 0; idx < segs.length; idx++) {
    const [lang, chunk] = segs[idx];
    const pcm = lang === 'en' ? speakEnglishSamples(chunk) : speakRussianSamples(chunk);
    const tail = chunk.trimEnd().slice(-1);
    let gap;
    if (idx === last) gap = 0.0;
    else if ('.!?…'.includes(tail)) gap = 0.24;
    else if (',;:—–'.includes(tail)) gap = 0.12;
    else gap = 0.025;
    out.push(...trimAudio(pcm, gap));
  }
  for (let k = 0; k < Math.round(0.12 * 16000); k++) out.push(0);
  return out;
}

function speak(text) {
  const samples = speakSamples(text);
  const pcm = new Int16Array(samples.length);
  for (let i = 0; i < samples.length; i++) pcm[i] = samples[i];
  return pcm;
}

function pcmToWavBlob(pcm) {
  const dataLen = pcm.length * 2;
  const buf = new ArrayBuffer(44 + dataLen);
  const dv = new DataView(buf);
  const wstr = (o, s) => { for (let i = 0; i < s.length; i++) dv.setUint8(o + i, s.charCodeAt(i)); };
  wstr(0, 'RIFF'); dv.setUint32(4, 36 + dataLen, true); wstr(8, 'WAVE');
  wstr(12, 'fmt '); dv.setUint32(16, 16, true); dv.setUint16(20, 1, true);
  dv.setUint16(22, 1, true); dv.setUint32(24, 16000, true); dv.setUint32(28, 32000, true);
  dv.setUint16(32, 2, true); dv.setUint16(34, 16, true);
  wstr(36, 'data'); dv.setUint32(40, dataLen, true);
  new Int16Array(buf, 44).set(pcm);
  return new Blob([buf], { type: 'audio/wav' });
}

// ===================== UI =====================
if (typeof document !== 'undefined') {
  const $ = id => document.getElementById(id);
  const textEl = $('text'), statusEl = $('status'), speakBtn = $('speakBtn'), wavBtn = $('wavBtn');
  let lastPcm = null, ctx = null;

  document.querySelectorAll('.presets button').forEach(b => {
    b.addEventListener('click', () => { textEl.value = b.dataset.t; });
  });

  speakBtn.addEventListener('click', () => {
    const text = textEl.value.trim();
    if (!text) { statusEl.textContent = 'Введите текст'; return; }
    speakBtn.disabled = true; wavBtn.disabled = true;
    statusEl.textContent = 'Синтез…';
    setTimeout(() => {
      try {
        const t0 = performance.now();
        const pcm = speak(text);
        lastPcm = pcm;
        const sec = pcm.length / 16000;
        statusEl.textContent = `Готово: ${sec.toFixed(2)} с (${Math.round(performance.now() - t0)} мс)`;
        wavBtn.disabled = false;
        if (!ctx) ctx = new (window.AudioContext || window.webkitAudioContext)();
        if (ctx.state === 'suspended') ctx.resume();
        const f32 = new Float32Array(pcm.length);
        for (let i = 0; i < pcm.length; i++) f32[i] = pcm[i] / 32768;
        const buffer = ctx.createBuffer(1, pcm.length, 16000);
        buffer.copyToChannel(f32, 0);
        const src = ctx.createBufferSource();
        src.buffer = buffer;
        src.connect(ctx.destination);
        src.start();
      } catch (e) {
        statusEl.textContent = 'Ошибка: ' + e.message;
      } finally {
        speakBtn.disabled = false;
      }
    }, 10);
  });

  wavBtn.addEventListener('click', () => {
    if (!lastPcm) return;
    const blob = pcmToWavBlob(lastPcm);
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = 'voice_ru.wav';
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  });
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { phrases, phones, analyzeWord, plan, predict, spectrum, phrase, frames, speak, speakSamples, speakRussianSamples, speakEnglishSamples, splitSegments, enPhrases, enPhones, enRead, pcmToWavBlob, filterFrame, fft, bands, windowArr, P, V, A, U, O, H, AE, UE, OE, HE, STRESS, SPECIAL, EQ, OUT_GAIN, CONTOUR, EN_EQ, EN_CONTOUR };
}
</script>
</body>
</html>
"""


def main():
    d = extract_from_tts()
    html = (
        HTML_TEMPLATE
        .replace("@STRESS@", json.dumps(d["stress"], ensure_ascii=False))
        .replace("@STRESS_B64@", json.dumps(d["stress_b64"], ensure_ascii=False))
        .replace("@STRESS_SUFFIX@", json.dumps(d["stress_suffix"], ensure_ascii=False))
        .replace("@SPECIAL@", json.dumps(d["special"], ensure_ascii=False))
        .replace("@PACKED_B64@", json.dumps(d["ru_b64"]))
        .replace("@PACKED_FREQ@", json.dumps(d["ru_freq"]))
        .replace("@EN_B64@", json.dumps(d["en_b64"]))
        .replace("@EN_FREQ@", json.dumps(d["en_freq"]))
        .replace("@EQ@", json.dumps(d["eq"]))
        .replace("@OUT_GAIN@", repr(d["gain"]))
        .replace("@CONTOUR@", json.dumps(d["contour"]))
        .replace("@EN_WORDS_SRC@", json.dumps(d["en_words"], ensure_ascii=False))
        .replace("@EN_RULES_SRC@", json.dumps(d["en_rules"], ensure_ascii=False))
    )
    out = ROOT / "tts_ru.html"
    out.write_text(html, encoding="utf-8")
    print("wrote", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
