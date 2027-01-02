# ksae-tone-ai

Training pipeline, decoder, and API for the Ksae Tone chord-detection model: data preparation,
training on Kaggle, ONNX export, versioned releases on Hugging Face, and a FastAPI server.

The model predicts structured chords every ~93 ms using three heads — **root** (13 classes: `N` +
12 notes), **quality** (14 classes: `N`, `maj`, `min`, `7`, `maj7`, `min7`, `sus2`, `sus4`, `dim`,
`dim7`, `hdim7`, `aug`, `6`, `min6`), and **bass** (13 classes for slash chords like `G/B`). One
exported `model.onnx` powers both **Basic** (major/minor) and **Rich** (7ths, sus, dim, aug, slash)
chord modes.

## Layout

| Path | Contents |
| --- | --- |
| `notebooks/` | Kaggle notebooks: `01_prepare_data`, `02_train_export` |
| `src/ksae_tone/` | The pipeline, structured model, ONNX exporter, and Basic/Rich decoder |
| `api/` | FastAPI Android chord API, bilingual KH/EN web player, wish queue, and Admin/Mod console |
| `tests/` | Unit tests, API tests, and an end-to-end run on synthetic audio |
| `data/` | Local datasets (not committed) |

## Data format

Audio files (`.wav`, `.mp3`, `.flac`, `.ogg`) and one `.lab` file per song, with the same
relative path and name:

```
audio/album/song.mp3
labels/album/song.lab
```

Each `.lab` line is `start end label`, in seconds, with
[Harte](https://ismir2005.ismir.net/proceedings/1080.pdf) chord labels:

```
0.00 2.10 N
2.10 4.35 C
4.35 6.60 G/3
6.60 8.85 A:min7
```

Extended chords reduce to their base quality (`A:min9` to `Am7`, `G:13` to `G7`). Slash degrees
resolve to bass notes (`G/3` to `G/B`, `F#:min/b3` to `F#m/A`). Power chords (`G:5`) and bare
intervals (`C:(1,5)`) are left out of training and scoring. Shorthand such as `Am` is rejected.

### AAM (Artificial Audio Multitracks)

[AAM](https://zenodo.org/records/5794629) (CC BY 4.0, credit required) provides 3,000 full-band
tracks (drums, bass, piano, guitars) with `.arff` chord annotations. Convert them to `.lab` files
named after the full audio mixes (`0001_mix.mp3`):

```sh
ksae-tone aam aam-annotations/ labels_aam/
```

### GuitarSet

[GuitarSet](https://zenodo.org/records/3371780) (CC BY 4.0, credit required) has its own `.jams`
annotations. Convert them to `.lab` files named after the microphone recordings:

```sh
ksae-tone guitarset annotation/ labels_guitarset/
```

This uses the lead-sheet chords of the 180 comping excerpts (about 90 minutes). The 180 solo
excerpts are skipped, because they are melodies that do not play the chords. `prepare` reports
them as files without a partner. With the default `--group-by auto`, GuitarSet excerpts are grouped
by progression so takes of the same progression stay in either training or validation.

### Combining datasets, vocals, and MV non-music (`N`)

Combine multiple datasets in one `prepare` run and optionally mix open-license solo vocals onto
training songs (for vocal-heavy ballads) and include speech/ambient/silence clips labeled `N` (for
MV talking intros):

```sh
ksae-tone prepare data/features \
  --dataset aam=data/aam_audio:data/labels_aam \
  --dataset guitarset=data/guitarset_audio:data/labels_guitarset \
  --vocals-dir data/open_vocals \
  --non-music-dir data/mv_speech_silence
```

## Train on Kaggle

1. Upload your audio and labels as Kaggle datasets (e.g. AAM and/or GuitarSet).
2. Import `notebooks/01_prepare_data.ipynb`, attach the datasets, set the paths, and save a version.
3. Import `notebooks/02_train_export.ipynb`, attach the output of step 2, and run it on a GPU.
4. To publish, add a Kaggle secret `HF_TOKEN` and set `HF_REPO_ID` and `VERSION` in the notebook.

The notebooks install this package from the `main` branch; change `REF` to use another one.

## Run locally

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,api]"
pytest
ruff check .

ksae-tone prepare data/audio data/labels data/features
ksae-tone train data/features runs/first
ksae-tone train data/khmer_features runs/khmer --from-checkpoint runs/first/best.pt --learning-rate 3e-4
ksae-tone export runs/first/best.pt models/first
ksae-tone predict song.mp3 models/first --mode both
ksae-tone eval data/test_audio data/test_labels models/first
```

`predict` and `eval` enable **Viterbi HMM stability** (`--hmm-penalty 2.0`) and **beat-synced
decoding** by default (disable with `--hmm-penalty 0 --no-beat-sync`). If you install optional
`demucs`, pass `--separate` to strip vocals and drums before chord inference on dense studio mixes.

### Run the HTTP API (`api/`)

See [api/README.md](api/README.md) for endpoint details and Android integration.

```sh
KSAE_MODEL_DIR=models/first uvicorn api.app:app --host 0.0.0.0 --port 8000
```

## Model versions

Model files are not kept in git. Each release is a tag (`v0.1.0`, `v0.2.0`, ...) in one
Hugging Face model repo, and publishing refuses to reuse a tag. New repos are private unless
you pass `--public`. Set `HF_TOKEN` first.

```sh
ksae-tone push models/first YOUR-NAME/ksae-tone v0.1.0
ksae-tone pull YOUR-NAME/ksae-tone v0.1.0 models/v0.1.0
```

A release holds `model.onnx` and `config.json` (structured vocabulary, feature settings, metrics).

## Running the model

`model.onnx` takes raw audio. Feature extraction is built in, so an app only supplies samples.

| | Name | Type | Shape |
| --- | --- | --- | --- |
| Input | `audio` | float32 | `(batch, samples)`, e.g. `(1, 220500)` for 10 seconds |
| Output 1 | `root_logits` | float32 | `(batch, frames, 13)` |
| Output 2 | `quality_logits` | float32 | `(batch, frames, 14)` |
| Output 3 | `bass_logits` | float32 | `(batch, frames, 13)` |

- Audio must be **mono at 22,050 Hz**. The model cannot detect a wrong sample rate; it would
  just return wrong chords. Resample 44.1 or 48 kHz audio with a proper (low-pass) resampler.
- Any length works. Volume does not matter, because each clip is scaled by its own peak.
- There are `(samples - 1) / 2048 + 1` frames (integer division). Frame `i` is centred on
  `i * 2048 / 22050` seconds.
- Class orders (`roots`, `qualities`, `basses`) are stored in `vocab` inside `config.json`.
- Use `ksae_tone.decode` to smooth frame probabilities into `[start, end, basic, rich]` segments
  with optional transpose/capo.
- The model was trained on whole songs. The lowest notes need about a second of audio and the
  network looks about 3 seconds each way, so send whole songs or overlapping chunks.
