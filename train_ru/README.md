# train_ru — русский датасет и обучение для small-tts

Адаптация пайплайна `train/` под русский язык. Результат — standalone
`tts_ru.py` (46-телефонный русский движок с обученными весами).

## Структура

```
train_ru/
├── data/
│   ├── phrases.txt      # 440 обучающих фраз
│   ├── test.txt         # 30 контрольных фраз (hold-out)
│   └── stress.tsv       # словарь ударений для слов корпуса (из Koziev/NLP_Datasets)
├── audio/               # 440 + 30 WAV (44.1 кГц моно), голос TeraTTS ru_m5
├── manifest.csv         # file,text,split
├── generate_audio.py    # генерация аудио через TeraTTS Gradio API (resumable, --workers)
├── g2p.py               # русский G2P + 46-фонемный алфавит P
├── build_stress.py      # сборка компактного словаря ударений (Koziev CC0)
├── data/stress_dict.b64 # 120k словоформ с ударением (front-coded base64)
├── data/stress_suffix.txt # 4223 суффикса для OOV-ударений
├── teacher.py           # выравнивание wav2vec2 CTC + F0 (YIN) + 40 полос спектра
├── prepare.py           # собирает build/labels.npz и labels_test.npz
├── fit.py               # обучение H (длительность/тон) и A,U,O (спектр)
├── evaluate.py          # MAE длительности/тона на labels_test.npz
├── engine.py            # русский движок синтеза (загружает weights.npz)
├── pack.py              # упаковка весов в build_ru/tts_ru.py
├── build_html.py        # сборка tts_ru.html (JS-порт + веса + Web Audio)
├── samples/             # демо-фразы синтезированные tts_ru.py
└── build/               # labels, weights, sample (не коммитится)
```

## Пайплайн

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r train/requirements.txt
python -m pip install torch torchaudio transformers

python train_ru/prepare.py --split train   # ~1.5 мин: wav2vec2 alignment + F0 + спектр
python train_ru/prepare.py --split test
python train_ru/fit.py                     # ~2.4 c: обучение весов (чистый numpy)
python train_ru/pack.py                    # -> build_ru/tts_ru.py
python train_ru/evaluate.py                # MAE на hold-out
```

### Алфавит и G2P
- `g2p.P` — 46 символов: `' '` (тишина), 9 гласных с редукцией
  (`a A @ o u e i I y`), 15 твёрдых + 15 мягких согласных,
  всегда твёрдые `q(ж) w(ш) c(ц)`, всегда мягкие `C(ч) W(щ) J(й)`.
- Ударение: словарь `data/stress.tsv` (Koziev all_accents) + правило `ё` +
  эвристика `guess_stress`; поддержка явных `+`/U+0301.
- Орфоэпия и ассимиляция портированы из tts_ru (webprizma): `-ого/-его`,
  `-ться/-тся`, упрощения согласных, глухозвонкость, редукция.
- `analyze_word()` хранит `origins` (привязка телефонов к буквам) для
  распределения длительностей выравнивания.

### Цели учителя (из WAV TeraTTS)
- `teacher.py`: русская wav2vec2 CTC-модель
  (`jonatasgrosman/wav2vec2-large-xlsr-53-russian`) даёт char-спаны,
  `g2p`-origins раскладывают их на телефоны (5 мс фреймы).
- F0 — YIN (60–320 Гц), сглаживание log-F0 σ=3 фрейма.
- Спектр — 40 полос log2-амплитуды (окно 256, hop 80, сглаживание по частоте σ=2 и по времени σ=1.6,
  offset −2.0; 9 точек сэмплируются по АБСОЛЮТНЫМ временам телефона, не по сетке без пауз между словами).
- `PITCH_REF=120`, `PITCH_SCALE=14` (средний F0 голоса ≈120 Гц).

### Обучение (fit.py)
- `H` (156×18) — длительность/тон, 8500 шагов.
- `A` (235×44), `U` (40×44), `O` (41×40) — спектр, 30000 шагов, lr 0.01,
  init std 0.2, freeze с 0.5, с нуля (английские `nova/ear/segment` несовместимы по фонемам).
- Веса квантуются: акустика 15 уровней, H 31 уровень.

### Результаты (первый прогон)
- train: 10 181 телефон / 590 фраз; test: 925 / 42.
- duration MAE 12.87 ms; pitch MAE 25.89 Hz; acoustic test corr 0.886; ASR CER ~0.19 (5 фраз).
- `tts_ru.py` синтезирует без зависимостей (`python -I -S tts_ru.py`),
  пишет `voice_ru.wav`.
- Калибровка под датасет (LTAS-форма + RMS): hold-out test RMS +0.4 дБ,
  наклон спектра ±0.04 log2, суммарная длительность 1.007 от эталона;
  ASR CER 0.217 (10 test-фраз) против 0.224 до калибровки. Подробности —
  `docs/russian-pipeline.md` §6, грабли — `docs/pitfalls.md`.
- Ударения: словарь 120k словоформ + суффиксный фолбэк (точность OOV ~60%);
  безударные клитики (`и`, `а`, `не`, предлоги). Числа/проценты с грамматикой
  (`5% → пять процентов`, `12,5% → двенадцать целых пять десятых процента`),
  отдельный контур для `!`.
- Английский и смешанный текст: в `tts_ru.py` встроен английский движок из
  `tts.py`; `speak(text)` сам выбирает русский/английский движок по скрипту
  (числа/проценты — по контексту). CER на 10 hold-out: 0.198 (было 0.235).
- Дребезжание снижено домножением voicing `v *= 0.85` (HNR 0.521 → ~0.46
  при эталоне 0.478); RMS/наклон спектра сохранены.
- Браузерное демо: `python train_ru/build_html.py` → `tts_ru.html`
  (`docs/js-port.md`), ~710 КБ; PCM Python/JS совпадает побитово на 15
  фразах (русский, английский, смешанный, проценты, числа, знаки).

### Kaggle
- Датасеты: `olegbrailean/small-tts-ru` (аудио+манифест),
  `olegbrailean/small-tts-ru-code` (код).
- Ноутбук: `olegbrailean/small-tts-russian-training` (script kernel, GPU,
  internet) — полностью воспроизводит prepare+fit+pack.

### Ограничения базы
- Данных мало (15.4 мин), pitch-корреляция пока ~0.3 (30 Гц MAE);
  расширение корпуса и/или teacher-модель улучшат интонацию.
- Standalone `tts_ru.py` использует `difflib` (stdlib) для SPECIAL-маппинга.
