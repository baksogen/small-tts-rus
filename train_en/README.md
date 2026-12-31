# train_en — английский голос голосом TeraTTS ru_m5

Английская модель обучается на TeraTTS-аудио, сгенерированном **тем же
голосом `ru_m5`**, что и русская (`train_ru/`). Поэтому русский и
английский синтез звучат одним голосом.

## Структура

```
train_en/
├── generate_audio_en.py  # генерация английских абзацев через TeraTTS ru_m5 (<en>)
├── g2p_en.py             # английский G2P из tts_ru + привязка телефонов к буквам (DP origins)
├── prepare_en.py         # wav2vec2-base-960h forced alignment + YIN + 40-полосный спектр
├── fit_en.py             # обучение H (141x18) и A,U,O (N=41), как в train_ru
├── evaluate_en.py        # duration/pitch MAE на test-абзацах
├── pack_en.py            # упаковка весов в AE,UE,OE,HE в tts_ru.py
├── manifest.csv          # file,text,split
├── audio/                # train_XXX.wav / test_XXX.wav (44.1 кГц, не коммитится)
└── build/                # labels.npz, labels_test.npz, weights.npz (не коммитится)
```

## Пайплайн

```sh
. .venv/bin/activate
python train_en/generate_audio_en.py
python train_en/prepare_en.py --split train
python train_en/prepare_en.py --split test
python train_en/fit_en.py
python train_en/pack_en.py
python train_ru/pack.py       # обновить build_ru/tts_ru.py
python train_ru/build_html.py # пересобрать tts_ru.html
python train_en/evaluate_en.py
```

- Текст: `train/data/phrases.txt` (400 фраз = 40 абзацев по 10) и
  `train/data/test.txt` (30 фраз = 3 абзаца).
- Голос: TeraTTS `ru_m5`, текст оборачивается в `<en>...</en>`.
- Выравнивание: `facebook/wav2vec2-base-960h` (char CTC), спаны букв
  раскладываются по телефонам через DP-origins (`g2p_en.word_origins`).
- Цели/обучение: те же, что в `train_ru` (5 мс кадры, YIN F0, 40 полос
  log2-спектра, `PITCH_REF=120`, `PITCH_SCALE=14`, 8500/30000 шагов).
- Движок: тот же процесс, что у русского (`_en_spectrum` использует
  калиброванные `EN_EQ`/`EN_GAIN`, общий вокодер и сглаживание кадров).

## Результаты

- train: 400 фраз / 40 абзацев, **8074 телефона**; test: 30 фраз / 3 абзаца, 726 телефонов.
- `evaluate_en.py`: duration MAE **18.45 мс**, pitch MAE **28.77 Гц**.
- Калибровка `EN_EQ`/`EN_GAIN` (0.491141) по TeraTTS ru_m5: на train RMS сошёлся, на test 0.135 vs 0.121 (+1 дБ), shape RMS 0.06; контуры `?=41.1, .=27.9`.
- Whisper-tiny CER на test-абзацах: эталон TeraTTS **0.004**, синтез **0.265**.
- Гладкость (доля модуляции 20–80 Гц): **0.062** (русский 0.057); HNR 0.468 (русский 0.457) — английский звучит так же мягко, как русский, и тем же голосом ru_m5.
