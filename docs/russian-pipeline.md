# Русский пайплайн: как устроен и как повторять

## 1. Данные

- Фразы: `train_ru/data/phrases.txt` (440 строк → 590 фраз после разбиения по пунктуации), `train_ru/data/test.txt` (30 строк → 42 фразы hold-out).
- Аудио: `train_ru/audio/*.wav` — синтез через TeraTTS Space (`https://huggingface.co/spaces/TeraTTS/TTS`), голос **`ru_m5` («★ Best: Russian Male 5»)**, модель `distilled`, `stress_mode=full`, `duration_scale=1.0`.
- Выход TeraTTS — WAV 44.1 кГц моно 16 бит; для движка и анализа ресемплится в 16 кГц (в `teacher.py`).
- Манифест: `train_ru/manifest.csv` (колонки `file,text,split`). Имена содержат текст фразы: `001_Привет_как_дела.wav`, test: `test_001_...wav`.
- Генерация: `train_ru/generate_audio.py all --workers 6` (идемпотентно — существующие файлы пропускает; API: POST `/gradio_api/call/v2/synthesize` с `text="<ru>…</ru>"`, затем GET `/gradio_api/call/synthesize/{event_id}` (SSE), скачивание `FileData.url`). Схема: `GET https://teratts-tts.hf.space/gradio_api/info`.
- Ударения: `train_ru/data/stress.tsv` — слово → индекс ударной гласной, собрано из `Koziev/NLP_Datasets` `Stress/all_accents.zip` (формат `слово\tзам^ок`, индекс = число гласных до `^`). Слова с `ё` обрабатываются правилом.

## 2. Фонемный алфавит (46 символов)

`train_ru/g2p.py`: `P = ' ' + 'aA@oueiIy' + 'pbtdkgfvszxmnlr' + 'PBTDKGFVSZXMNLR' + 'qwc' + 'CWJ'`

- `' '` (индекс 0) — тишина (контекст на границах).
- Гласные (9, с редукцией): `a` (ударное а), `A` (предударное/конечное а/о после твёрдого), `@` (шва), `o` (ударное о), `u`, `e` (ударное э), `i` (ударное и), `I` (безударное и/э после мягкого), `y` (ы).
- Согласные: 15 твёрдых (`p b t d k g f v s z x m n l r`) и 15 мягких — заглавные (`P B T D K G F V S Z X M N L R`); всегда твёрдые `q(ж) w(ш) c(ц)`; всегда мягкие `C(ч) W(щ) J(й)`.
- G2P: орфоэпия (`-ого/-его → -ово/-ево`, `-ться/-тся → -ца`, упрощения `стн/сч/...`, `SPECIAL` словарь), палатализация от `ь` и гласных, иотация (й+гласная), ассимиляция глухозвонкости и оглушение, редукция гласных.
- Для выравнивания `analyze_word()` возвращает у каждого телефона `origins` = [(индекс буквы, вес)]; иотация делит одну букву на `J` 0.25 и гласную 0.75; удвоенные согласные суммируют длительности обеих букв; «неиспользованные» буквы (ь/ъ/выпадения) распределяются пропорционально между телефонами слова.
- `phones(ws)` возвращает 8-признаковые кортежи `(phone_id, begin, end, stress, last_word, weak, peak, word_idx)` — формат как в английском `tts.py`.

## 3. Извлечение целей (`teacher.py`, `prepare.py`)

- Модель выравнивания: `jonatasgrosman/wav2vec2-large-xlsr-53-russian` (CTC, vocab — русские буквы + `|` + `-` + `ё`). Нужны `torch`, `torchaudio`, `transformers` (только для `prepare`).
- Текст для выравнивания: слова из `g2p.phrases(text)`, склеенные через пробел → `|`; символы не из словаря выбрасываются. CTC-ранты (непрерывные участки ненулевых токенов) → спаны букв; границы между буквами — середина между концом предыдущего и началом следующего ранта.
- Спаны букв переносятся на телефоны через `origins` (взвешенное распределение; остаток — пропорционально).
- `duration` — длительность телефона в 5-мс кадрах (`сек * 200`).
- `pitch`: YIN (окно 640 сэмплов, hop 80 = 5 мс, диапазон 60–320 Гц), лог-интерполяция через невокализованные кадры, сглаживание σ=3 кадра, exp.
- `spectrum`: лог2|FFT| окна 256 (half-sine), hop 80; **сглаживание по частоте σ=2 бина** (чтобы убрать гармоники и получить оболочку) и по времени σ=1.6; затем интерполяция на 40 частот `[100..3200 step 100, 3500, 3800, 4150, 4600, 5200, 5900, 6700, 7600]`; `SPECTRUM_OFFSET = -2.0`.
- 9 точек на телефон берутся по **абсолютным временам телефона** (`s + (e-s)*linspace(0.056..0.94)`), с переводом в 5-мс фреймы. Целевые массивы: `duration (N,)`, `pitch (N,9)`, `voiced (N,9)`, `spectrum (N,9,40)`, `question`, `phrase`. Сохраняются в `train_ru/build/labels.npz` и `labels_test.npz`.

## 4. Обучение (`fit.py`)

- Матрицы (N=46): `A (235,44) = 5*N+5`, `U (40,44)` (сеть: `u (44,40)`, хранимая = `u.T`), `O (41,40)` (`out (40,41)`, хранимая = `out.T`), `H (156,18) = 3*N+15+3`.
- `prosody(x, data)`: 8500 шагов, 18 скрытых; таргеты `log2(duration/16)*1.7`, `(pitch-120)/14` (средние по колонкам 1:4 и 5:8); квантование в целые [-31,31] (шаг 1/16).
- `acoustic(x, context, data)`: таргеты 41 канал: канал 0 = `7*(voiced-0.5)`, каналы 1..40 = `spectrum[:, ::2, :] + offset` (offset = `min((i+1)*0.39+1.75, 6.3)`). **Случайная инициализация std=0.2** (английские `nova/ear/segment` несовместимы по фонемам и размерам, классификаторы не используются), **30000 шагов, lr 0.01, freeze с progress 0.5**, Adam, huber-градиент, квантование в [-15,15] (шаги scale `[2.2,1.45,1.7]/15`).
- Сохраняет `train_ru/build/weights.npz` (`A,U,O,H`).

## 5. Упаковка и движок

- `pack.py` кодирует `A,U,O,H` base-92 rANS (схемы `((235,44),(40,44),(41,40),(156,18))`) и подставляет в копию `tts_ru.py` → `build_ru/tts_ru.py`; оригинал `tts_ru.py` не меняется (для обновления root: `cp build_ru/tts_ru.py tts_ru.py`).
- `engine.py`/`tts_ru.py`: та же архитектура что в `tts.py`, но с N=46 и `PITCH_REF=120` (в `phrase()` частота `f = 119 + pitch*20`, clamp 60..300). `spectrum()` — упрощённая: `v` из канала 0 (`0` для глухих согласных), `x = out[1:] - offset + high_boost`, где **`high_boost = +0.5` для полос i>=28** (чуть ярче, ниже CER). `rms = (sum(4**a)**0.5 + .3)**-0.15`.
- Вокодер `speak()`/`filter_frame()` скопирован из `tts.py` (256-точечный FFT, cepstral minimum-phase, pulse+noise). CLI: `python3 tts_ru.py` пишет `voice_ru.wav` (не перезаписывает — `voice_ru1.wav`…); `python -I -S tts_ru.py` работает.

## 6. Метрики (текущая база)

- `python train_ru/evaluate.py`: duration MAE **12.87 мс**, pitch MAE **25.89 Гц** (test, 925 телефонов).
- Акустика: corr train **0.921**, test **0.886**; ch0 (voicing) test corr **0.747**.
- ASR-контроль (тем же wav2vec2, greedy CTC): CER ~**0.18–0.19** на 5 демо-фразах, **~0.26** на 15 тестовых строках.
- Длительность корпуса ~15.4 мин (440+30 фраз), 10181 train телефонов / 925 test.

## 7. Команды (из корня репозитория)

```sh
python3.12 -m venv .venv && . .venv/bin/activate
python -m pip install -r train/requirements.txt
python -m pip install torch torchaudio transformers

python train_ru/prepare.py --split train   # ~85 c (wav2vec2 alignment + features)
python train_ru/prepare.py --split test    # ~7 c
python train_ru/fit.py                     # ~11 c -> build/weights.npz
python train_ru/pack.py                    # -> build_ru/tts_ru.py
cp build_ru/tts_ru.py tts_ru.py            # обновить root при необходимости
python train_ru/evaluate.py

python3 tts_ru.py                          # интерактивно или echo 'Привет!' | python3 tts_ru.py
python3 -m unittest                        # английские тесты
```

## 8. Ограничения и что дальше

- Корпус мал (~15 мин); расширение до ~1000+ фраз через TeraTTS (тот же `generate_audio.py`) должно поднять качество/интонацию.
- Акустика учится с нуля; английские `nova.npz`/`ear.npz`/`segment.npz` не подходят (другие алфавит/размерности) — warm-start с маппингом пробовали, без выигрыша.
- Вокодер — фиксированный pulse+noise; лёгкий high-boost помогает яркости. Другие эвристики (EQ, gain, контраст, низкочастотный срез) CER не улучшали.
