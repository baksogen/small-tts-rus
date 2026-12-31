# small-tts

Offline text-to-speech for English and Russian. Each voice is a single
self-contained file: no dependencies, no server, no model downloads.

| Voice | File | Size | How to run |
| --- | --- | --- | --- |
| English | [tts.py](tts.py) | 26 KiB | Python, imports nothing |
| Russian + English | [tts_ru.py](tts_ru.py) | ~695 KB | Python, stdlib only |
| Russian + English, in the browser | [tts_ru.html](tts_ru.html) | ~715 KB | Open in a browser |

Sizes include the network weights and the Russian stress dictionary. All
voices produce 16 kHz mono 16-bit PCM.

## Try the Russian + English voice in the browser

Open [tts_ru.html](https://baksogen.github.io/small-tts-rus/tts_ru.html).
It is one standalone HTML file: G2P (Russian and English, including mixed
text), networks, the vocoder and playback via Web Audio all run in the
browser. It works offline (you can also open the file locally by
double-clicking it) and can download the result as `voice_ru.wav`.

## English

```sh
echo 'The rain has stopped, and the sun is coming out again.' | python3 tts.py
```

The command writes `voice.wav`. If it already exists, you get `voice1.wav`,
`voice2.wav`, and so on. Run `python3 tts.py` to type a line or
`python3 tts.py < story.txt` to read a file.

From Python, `tts.speak("Hello.")` returns raw 16 kHz mono PCM, signed
16-bit little-endian. The whole recording stays in memory, so split long
texts into paragraphs.

## Russian

```sh
echo 'Привет, как дела?' | python3 tts_ru.py
```

Writes `voice_ru.wav` (then `voice_ru1.wav`, `voice_ru2.wav`, … if the name
is taken). Run `python3 tts_ru.py` for interactive input or pipe a file.
From Python, `tts_ru.speak("Привет.")` returns the same raw PCM bytes.
Stress is marked automatically with a 120k-form stress dictionary plus a
suffix fallback; you can also mark it explicitly with `+` before a vowel
(e.g. `зам+ок`). Latin text is read with an English engine trained on the
same TeraTTS `ru_m5` voice as the Russian model (so Russian and English,
including mixed sentences, sound like one voice); `%` is read as
«процент(а/ов)», and question/exclamation marks have different intonation.

The browser version, [tts_ru.html](tts_ru.html), is a JavaScript port of
`tts_ru.py` with the same weights and gives bit-identical audio (Russian,
English, mixed, numbers and `%`). It is rebuilt from `tts_ru.py` by
`python train_ru/build_html.py`.

## How it works

A small dictionary and spelling rules turn words into sounds. One network
decides how long each sound lasts and where the pitch goes. A second
predicts the spectrum every 5 ms. A pulse train and some filtered noise
supply the voice.

The English voice has 15,178 weights in [tts.py](tts.py); the Russian voice
uses the same architecture with a 46-phone alphabet (9 vowels with
reduction, hard/soft consonant pairs) and its own weights in
[tts_ru.py](tts_ru.py).

Both sound synthetic; rare words and names are a gamble. Numbers and
percentages are expanded into words (Russian grammar for `%` is handled).

## Quality

The Russian voice was trained on a small synthetic corpus generated with
TeraTTS (`ru_m5`): 440 training phrases and 30 held-out phrases, about
15 minutes of audio in total. On the held-out set:

- duration MAE 12.9 ms, pitch MAE 25.9 Hz;
- acoustic prediction correlation 0.886 (mel-band spectrum);
- ASR character error rate 0.151 on 10 held-out sentences (the reference
  recordings score 0.008); temporal smoothing of predicted spectral frames
  reduces roughness from 0.080 to 0.057 (English 0.060);
- loudness and spectral tilt are calibrated to the training voice: RMS
  within 0.4 dB and tilt within ±0.04 (log2), so the output is not too
  quiet or muffled.

Intonation is the weakest part (pitch correlation ~0.3) because the corpus
is small. Details and numbers are in [docs/russian-pipeline.md](docs/russian-pipeline.md).

## Tests and rebuilding

Run `python3 -m unittest` for the English voice tests.

- [train/](train/) — rebuild the English voice; writes `build/tts.py`.
- [train_ru/](train_ru/) — Russian dataset, training pipeline and browser
  build; writes `build_ru/tts_ru.py` and `tts_ru.html`.
- [train_en/](train_en/) — English model on the same TeraTTS `ru_m5` voice
  (generation, alignment, training, packing).
- [docs/](docs/) — full notes index: Russian pipeline, pitfalls, Kaggle
  reproduction and the JS port.

Based on Vox Lilt, adapted from the HTS Working Group’s
[CMU ARCTIC SLT 1.05](https://hts-engine.sourceforge.net/) voice
([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)).
See [HTS-COPYING.txt](HTS-COPYING.txt) for credits and terms.
