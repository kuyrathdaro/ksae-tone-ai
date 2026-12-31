# pleng-chords-ai

Training pipeline for the Pleng Chords chord-detection model: data preparation, training on
Kaggle, ONNX export, and versioned releases on Hugging Face.

The model labels each ~93 ms audio frame with one of 25 classes: 12 major triads, 12 minor
triads, or no chord (`N`).

## Layout

| Path | Contents |
| --- | --- |
| `notebooks/` | Kaggle notebooks: `01_prepare_data`, `02_train_export` |
| `src/pleng_chords/` | The pipeline code that the notebooks and the command line use |
| `tests/` | Unit tests and an end-to-end run on synthetic audio |
| `data/` | Local datasets (not committed) |
| `api/` | Empty, reserved for the backend |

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
4.35 6.60 A:min
```

Extended chords reduce to their triad (`A:min7` to `Am`). Chords that are neither major nor
minor (sus, dim, aug) are left out of training and scoring. Shorthand such as `Am` is rejected.

### GuitarSet

[GuitarSet](https://zenodo.org/records/3371780) (CC BY 4.0, credit required) has its own `.jams`
annotations. Convert them to `.lab` files named after the microphone recordings:

```sh
pleng-chords guitarset annotation/ labels/
pleng-chords prepare audio_mono-mic/ labels/ data/features
```

This uses the lead-sheet chords of the 180 comping excerpts (about 90 minutes). The 180 solo
excerpts are skipped, because they are melodies that do not play the chords. `prepare` reports
them as files without a partner. Notebook 1 has an optional cell that does the same conversion.

`prepare` splits by file at random, so the same player and progression can be in both training
and validation. Validation accuracy on GuitarSet is therefore too optimistic.

## Train on Kaggle

1. Upload your audio and labels as a Kaggle dataset.
2. Import `notebooks/01_prepare_data.ipynb`, attach the dataset, set the paths, and save a version.
3. Import `notebooks/02_train_export.ipynb`, attach the output of step 2, and run it on a GPU.
4. To publish, add a Kaggle secret `HF_TOKEN` and set `HF_REPO_ID` and `VERSION` in the notebook.

The notebooks install this package from the `main` branch; change `REF` to use another one.

## Run locally

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest
ruff check .

pleng-chords prepare data/audio data/labels data/features
pleng-chords train data/features runs/first
pleng-chords export runs/first/best.pt models/first
```

## Model versions

Model files are not kept in git. Each release is a tag (`v0.1.0`, `v0.2.0`, ...) in one
Hugging Face model repo, and publishing refuses to reuse a tag. New repos are private unless
you pass `--public`. Set `HF_TOKEN` first.

```sh
pleng-chords push models/first YOUR-NAME/pleng-chords v0.1.0
pleng-chords pull YOUR-NAME/pleng-chords v0.1.0 models/v0.1.0
```

A release holds `model.onnx` and `config.json` (labels, feature settings, metrics).

## Running the model

`model.onnx` takes raw audio. Feature extraction is built in, so an app only supplies samples.

| | Name | Type | Shape |
| --- | --- | --- | --- |
| Input | `audio` | float32 | `(batch, samples)`, e.g. `(1, 220500)` for 10 seconds |
| Output | `logits` | float32 | `(batch, frames, 25)` |

- Audio must be **mono at 22,050 Hz**. The model cannot detect a wrong sample rate; it would
  just return wrong chords. Resample 44.1 or 48 kHz audio with a proper (low-pass) resampler.
- Any length works. Volume does not matter, because each clip is scaled by its own peak.
- There are `(samples - 1) / 2048 + 1` frames (integer division). Frame `i` is centred on
  `i * 2048 / 22050` seconds.
- The chord of a frame is the index of its largest logit, looked up in `labels` in `config.json`.
- The model was trained on whole songs. The lowest notes need about a second of audio and the
  network looks about 3 seconds each way, so send whole songs or overlapping chunks.
