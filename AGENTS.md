# Instructions for coding agents

Training pipeline for the Pleng Chords chord-detection model: it turns audio and chord labels
into features, trains a small network on Kaggle, exports it to ONNX, and publishes versions on
Hugging Face. [README.md](README.md) has the layout, data format, Kaggle steps, release commands
and model input and output. Read it first, and update it when a change makes it wrong.

## Set up and check

Python 3.10 or newer.

```sh
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

pytest                       # everything: about 30 seconds on a CPU, no GPU, data or token needed
pytest tests/test_chords.py  # one file
ruff check .
```

- Run `pytest` and `ruff check .` before you open a pull request. There is no CI to catch a miss.
- Do not run `ruff format`. The code is not formatted with it, so it would rewrite unrelated lines.

## Working rules

- Changes reach `main` only through a pull request.
- Merge only when the repository owner has said so in their own typed words.
- Do not deploy anything yet.
- Never put tokens or secrets, such as `HF_TOKEN` or `kaggle.json`, in the repository or in a
  notebook, including its saved output. Notebooks read `HF_TOKEN` from Kaggle secrets.
- Do not delete anything automatically, and do not write code that does.

## Easy to break

- **The notebooks run `main`.** They install this package from GitHub at `REF = "main"`, so a
  merge changes the next Kaggle run. If you rename or change a function that a notebook calls,
  update the notebook in the same pull request.
- **Features are shared.** `LogCQT` in `features.py` prepares the training data and is built into
  `model.onnx`. After changing it or `FeatureConfig`, features must be prepared again and the
  model retrained. Keep to operations that export to ONNX.
- **Class order is fixed.** `LABELS` in `chords.py` gives the meaning of each model output, so
  reordering it breaks existing checkpoints.
- **Dependencies are lower bounds only.** Kaggle ships its own CUDA build of torch, and a pinned
  version could replace it.
- **Data and models stay out of git.** Datasets, features, checkpoints and ONNX files are ignored
  by `.gitignore`. Tests make their own synthetic audio.
- **Published versions are final.** `push` refuses to reuse a tag. Keep that check.
