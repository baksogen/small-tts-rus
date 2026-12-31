# small-tts — agent notes

English text-to-speech in one dependency-free Python file (`tts.py`). Runs offline, imports nothing.

## Runtime
- `echo 'text' | python3 tts.py` — writes `voice.wav` (or `voice1.wav`, `voice2.wav`… if it already exists)
- `python3 tts.py` — type a line interactively; `python3 tts.py < story.txt` — read a file
- From Python: `tts.speak("Hello.")` returns raw 16 kHz mono PCM, signed 16-bit little-endian bytes

## Tests
- `python3 -m unittest` — runs `test_tts.py` (no pytest, no CI config)
- Includes a standalone check that runs `tts.py` with `python -I -S` in a temp dir

## Rebuilding the voice (`train/`)
- Needs Python 3.12; only training/evaluation need NumPy + SciPy (`train/requirements.txt`)
- Run from the repo root:
  ```sh
  python3.12 -m venv .venv
  . .venv/bin/activate
  python -m pip install -r train/requirements.txt
  python -m train.prepare
  python -m train.fit
  python -m train.pack
  python -m train.evaluate --rebuilt
  ```
- `python -m train.evaluate` checks the shipped voice against `train/data/test.txt`
- Output goes to `build/tts.py`; the checked-in `tts.py` is left untouched
- Floating-point rounding can change some weights across machines

## Layout
- `tts.py` — synthesizer + CLI entrypoint
- `test_tts.py` — tests
- `train/` — voice training pipeline (`prepare`, `fit`, `pack`, `evaluate`)
- `train/data/` — teacher voice (`slt.htsvoice`), seed weights (`nova.npz`), test sentences
- `train_ru/` — Russian TTS dataset + training pipeline
  - `train_ru/data/phrases.txt` — 440 Russian training phrases
  - `train_ru/data/test.txt` — 30 Russian hold-out phrases
  - `train_ru/data/stress.tsv` — word stress dict for corpus (from Koziev NLP_Datasets)
  - `train_ru/audio/` — generated WAV audio files (gitignored)
  - `train_ru/manifest.csv` — file,text,split mapping
  - `train_ru/generate_audio.py` — batch generation via TeraTTS Gradio API (resumable, `--workers N`)
  - `train_ru/g2p.py` — Russian G2P + 46-phone alphabet `P` (silence + 9 reduced vowels + 36 consonants incl. soft pairs)
  - `train_ru/teacher.py` — wav2vec2 Russian CTC forced alignment + YIN F0 + 40-band log2 spectrum
  - `train_ru/prepare.py` — builds `train_ru/build/labels.npz` / `labels_test.npz`
  - `train_ru/fit.py` — trains weights `A(235,44) U(40,44) O(41,40) H(156,18)` (pure numpy)
  - `train_ru/evaluate.py` — duration/pitch MAE on held-out test labels
  - `train_ru/engine.py` — Russian synthesis engine (loads `weights.npz`)
  - `train_ru/pack.py` — packs trained weights into `build_ru/tts_ru.py`
  - `train_ru/README.md` — full pipeline docs and results
  - `train_ru/build_stress.py` — builds `data/stress_dict.b64` / `data/stress_suffix.txt` from Koziev `all_accents.zip` + `term2freq.dat` (CC0; raw inputs not committed, set `STRESS_SRC_DIR`)
- `tts_ru.py` — standalone Russian synthesizer (G2P + engine + packed weights). CLI writes `voice_ru.wav`; `python -I -S tts_ru.py` works
- `tts_ru.html` — single-file browser demo (~710 KB: JS port of `tts_ru.py` incl. English engine, stress dict 120k, mixed text, Web Audio playback + WAV download); rebuilt by `python train_ru/build_html.py`, which extracts `STRESS`, `STRESS_B64`, `STRESS_SUFFIX`, `SPECIAL`, `EQ`, `OUT_GAIN`, `CONTOUR`, `EN_WORDS_SRC`, `EN_RULES_SRC` + both weight sets (`A,U,O,H` / `AE,UE,OE,HE`) from `tts_ru.py`. Rebuild after ANY `tts_ru.py` change.
- `docs/README.md` — full notes index: `russian-pipeline.md`, `pitfalls.md`, `kaggle.md`, `js-port.md` (read before re-doing Russian work)
- `train_en/` — English model on the SAME TeraTTS ru_m5 voice: `generate_audio_en.py` (40 train + 3 test paragraphs, `<en>` tags), `g2p_en.py` (DP letter origins), `prepare_en.py` (wav2vec2-base-960h alignment), `fit_en.py` (N=41), `pack_en.py` (replaces `AE,UE,OE,HE` in `tts_ru.py`), `evaluate_en.py`; data `manifest.csv`, results `train_en/README.md`. `train_en/audio/` and `train_en/build/` are gitignored.
- `.gitignore`: `.venv/`, `__pycache__/`, `*.wav`, `build/`, `build_ru/`, `train_ru/build/`, `train_ru/kaggle_*`, `.DS_Store`
- License: adapted from Vox Lilt, based on HTS Working Group CMU ARCTIC SLT 1.05 (CC BY 3.0); see `HTS-COPYING.txt`

## Training the Russian voice (`train_ru/`) — WORKING
- Needs Python 3.12 venv with `train/requirements.txt` (numpy/scipy) and `torch torchaudio transformers` (only for alignment).
- Steps (from repo root):
  ```sh
  python train_ru/prepare.py --split train   # ~1.5 min wav2vec2 alignment + features
  python train_ru/prepare.py --split test
  python train_ru/fit.py                     # ~2.4 s numpy fit -> train_ru/build/weights.npz
  python train_ru/pack.py                    # -> build_ru/tts_ru.py
  python train_ru/evaluate.py
  ```
- Alignment model: `jonatasgrosman/wav2vec2-large-xlsr-53-russian`; char spans mapped to phones via `g2p.analyze_word(...)['origins']` (letter weights; iotated vowel splits j 0.25 / vowel 0.75).
- Targets: duration in 5 ms frames; spectrum is 40 log2 bands + offset -2.0 (frequency-smoothed envelope σ=2 bins, time σ=1.6; sampled at absolute phone times, not gap-less grid); pitch `(hz - 120) / 14`.
- `fit.py` acoustic training: 30000 steps, lr 0.01, init std 0.2, freeze from 0.5; random init (English `nova/ear/segment` incompatible with 46-phone alphabet), no classifier regularizers.
- Current baseline: duration MAE 12.87 ms, pitch MAE 25.89 Hz; acoustic test corr 0.886; ASR CER ~0.19–0.26; 10,181 train phones / 590 phrases.
- Audio calibration vs dataset WAVs: `EQ[40]`, `OUT_GAIN=0.454166`, `CONTOUR={'?':25, ',':14, '!':38, ';':14, ':':14}` default `16`, `v *= 0.85` in `spectrum()`/`_en_spectrum()` (less buzzy) in `engine.py`/`tts_ru.py`; hold-out test RMS 0.156 vs 0.151, spectral tilt within ±0.04 (log2), ASR CER 0.198 on 10 hold-out sentences (was 0.235 before stress/v changes). Details: `docs/russian-pipeline.md` §6, §10.
- Russian G2P: 120,039-word stress dictionary + 4223 suffix OOV table (`train_ru/data/stress_*`); unstressed clitics `CLITIC` incl. «и», «а», «не» (but not «как»); numbers and `%` expanded with grammar (`12,5% → двенадцать целых пять десятых процента`).
- Bilingual support: `tts_ru.py` embeds an English engine trained on the SAME TeraTTS ru_m5 voice (`_en_*`, weights `AE,UE,OE,HE`, `train_en/`); `speak(text)` handles Russian, English and mixed via `split_segments`, `speak_ru`, `speak_en`; English shares the unified `_render`/smoothing/processing. Old `tts.py` is a separate SLT English voice and its PCM no longer matches `tts_ru` for English.
- JS port verified bit-exact with Python on 15 phrases (Russian stress cases, English, mixed, %, numbers, punctuation); details `docs/js-port.md`. `pack.py` updated to pick the Russian `A,U,O,H` unpack call when two weight sets exist; `train_en/pack_en.py` replaces `AE,UE,OE,HE`.
- Smoothness: temporal Gaussian smoothing of predicted spectral frames (sigma=2, radius 8) in `_smooth_frames`/`smoothFrames` for both languages; Russian CER 0.151 (was 0.235), roughness 0.057 (English old 0.060); `v *= 0.85`; HTS analysis and rejected experiments in `docs/pitfalls.md` §19.
- English model (same TeraTTS ru_m5 voice): `EN_EQ`, `EN_GAIN=0.491141`, `EN_CONTOUR={'?':41.1, '.':27.9, '!':50, ',':14, ';':14, ':':14}`, `EN_PITCH_REF=120`, unified `_en_spectrum`; test duration MAE 18.45 ms / pitch MAE 28.77 Hz, synth CER 0.265 (reference 0.004), roughness 0.062; details `docs/russian-pipeline.md` §10.
- Old English `tts.py` remains untouched and is a separate (SLT) voice; `tts_ru.py` no longer matches its PCM for English (unified new model/processing).
- Kaggle: datasets `olegbrailean/small-tts-ru` (audio) and `olegbrailean/small-tts-ru-code` (code); kernel `olegbrailean/small-tts-russian-training` reproduces prepare+fit+pack. Kaggle CLI token in `~/.kaggle/access_token`.

## Generating Russian audio via TeraTTS (train_ru/audio/) — WORKING/MODERATE
- Space: `https://huggingface.co/spaces/TeraTTS/TTS`; direct API works with no token/auth.
- API schema: `GET https://teratts-tts.hf.space/gradio_api/info` (endpoint `/synthesize`).
- Call: `POST https://teratts-tts.hf.space/gradio_api/call/v2/synthesize` with JSON:
  `{"text": "<ru>…</ru>", "voice": "ru_m5", "diffusion_model": "distilled", "stress_mode": "full", "duration_scale": 1.0}`
  → returns `{"event_id": "..."}`; then poll `GET https://teratts-tts.hf.space/gradio_api/call/synthesize/{event_id}` (SSE; the final `event: complete` data is `[FileData, normalized_text]`; download `FileData.url`).
- **Text MUST be wrapped in `<ru>…</ru>`** language tags; `<en>…</en>` for English. Unsupported chars are skipped.
- **Voice `ru_m5` = "★ Best: Russian Male 5"** (the one requested for the dataset); `ru_f1` is female default; full enum: `ru_f1, ru_m5, ru_f2, ru_m1, eng_f3, eng_f4_whisper, eng_f5, eng_m2_whisper, eng_m3, eng_m4`.
- Output is WAV 44.1 kHz mono 16-bit (not 16 kHz — resample if feeding the 16 kHz engine).
- Stress is marked automatically (visible as `+` in returned normalized text); `stress_mode` can be `full | dictionary | off`.
- `train_ru/generate_audio.py` implements this; file names include phrase text (`NNN_Текст_фразы.wav`, test: `test_NNN_...wav`).

### ElevenLabs quirks (previous approach; logged-out limit blocks bulk generation)
- URL: `https://elevenlabs.io/app/speech-synthesis/text-to-speech`; voice Paul Koss - Professional Russian, model Eleven v4.
- Server-side caching by text (identical text → identical MD5); bypass via zero-width space. Input is `contenteditable` (click + `page.keyboard.type`, not `page.fill`). Capture audio from `<audio>.src` (`data:audio/mpeg;base64,...`), not the Download button. Logged-out users hit a generation limit after a few phrases.

