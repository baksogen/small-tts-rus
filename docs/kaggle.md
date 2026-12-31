# Kaggle: воспроизведение обучения

## Что лежит на Kaggle
- Датасет аудио: `olegbrailean/small-tts-ru` — `audio/*.wav` (470), `manifest.csv`, `phrases.txt`, `test.txt`.
- Датасет кода: `olegbrailean/small-tts-ru-code` — `g2p.py`, `teacher.py`, `prepare.py`, `fit.py`, `engine.py`, `pack.py`, `tts_ru.py`, `stress.tsv`.
- Ноутбук-скрипт: `olegbrailean/small-tts-ru-train` — выполняет `prepare train`, `prepare test`, `fit`, `pack` и проверяет standalone-синтез.

## Настройка локально
- Токен сохранён в `~/.kaggle/access_token` (права 600). Kaggle CLI установлен в `.venv` (`pip install kaggle`), версия 2.2.6.
- Проверка: `. .venv/bin/activate && kaggle datasets list --mine && kaggle kernels list --mine`.

## Обновление кода на Kaggle
```sh
cp train_ru/{g2p.py,teacher.py,prepare.py,fit.py,engine.py,pack.py} tts_ru.py train_ru/data/stress.tsv train_ru/kaggle_code/
. .venv/bin/activate
kaggle datasets version -p train_ru/kaggle_code -m "..." -r zip
kaggle kernels push -p train_ru/kaggle_kernel
kaggle kernels status olegbrailean/small-tts-ru-train
mkdir -p /tmp/kout && kaggle kernels output olegbrailean/small-tts-ru-train -p /tmp/kout
```
- `train_ru/kaggle_kernel/main.py` сам находит входные папки через `/kaggle/input/**/manifest.csv` и `**/g2p.py` (раскладка `/kaggle/input/datasets/...`).
- `kernel-metadata.json`: `kernel_type: script`, `enable_gpu: true`, `enable_internet: true`, `dataset_sources` оба датасета. `title` должен совпадать со slug (иначе Kaggle делает другой slug из title).
- Если `transformers`/`torchaudio` отсутствуют в образе — `main.py` доустанавливает их через pip.

## Проверенный результат
- Ноутбук завершился `COMPLETE`; `weights.npz` и `build_ru/tts_ru.py` совпали с локальными по MD5 (сиды фиксированы: prosody 804, acoustic 3254).
- Полное время ~3 мин (скачивание wav2vec2 + prepare train/test + fit + pack + standalone-проверка).
