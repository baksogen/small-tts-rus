# Документация small-tts (русский пайплайн)

Индекс:
- [russian-pipeline.md](russian-pipeline.md) — полное описание русского датасета, G2P, выравнивания, целей, обучения, движка и метрик.
- [pitfalls.md](pitfalls.md) — грабли и исправления (что ломалось и почему), чтобы не повторять ошибки.
- [kaggle.md](kaggle.md) — как всё воспроизвести на Kaggle (датасеты, ноутбук, CLI).
- [js-port.md](js-port.md) — порт движка на JavaScript в один HTML-файл (`tts_ru.html`).

Коротко:
- Английский движок: `tts.py` (41 телефон, веса HTS SLT, тесты `test_tts.py`).
- Русский движок: `tts_ru.py` (46 телефонов, веса обучены на датасете TeraTTS ru_m5).
- Обучение: `train_ru/` (`g2p.py`, `teacher.py`, `prepare.py`, `fit.py`, `evaluate.py`, `pack.py`, `engine.py`).
- Браузерная версия: `tts_ru.html` (самодостаточный HTML+JS с воспроизведением через Web Audio).
