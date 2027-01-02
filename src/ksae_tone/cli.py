"""Command line: ksae-tone aam | guitarset | prepare | train | export | predict | push | pull."""

import argparse
import json


def _parse_dataset_spec(spec: str) -> tuple[str, str, str]:
    """Parse ``name=audio_dir:labels_dir`` into ``(name, audio_dir, labels_dir)``."""
    if "=" not in spec:
        raise argparse.ArgumentTypeError("Expected NAME=AUDIO_DIR:LABELS_DIR")
    name, paths = spec.split("=", 1)
    if ":" not in paths:
        raise argparse.ArgumentTypeError("Expected NAME=AUDIO_DIR:LABELS_DIR")
    audio_dir, labels_dir = paths.split(":", 1)
    if not name.strip() or not audio_dir.strip() or not labels_dir.strip():
        raise argparse.ArgumentTypeError("Expected non-empty NAME=AUDIO_DIR:LABELS_DIR")
    return (name.strip(), audio_dir.strip(), labels_dir.strip())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ksae-tone", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("aam", help="AAM .arff chord annotations to .lab files")
    p.add_argument("annotation_dir")
    p.add_argument("labels_dir")
    p.add_argument(
        "--audio-suffix",
        default="mix",
        help="audio filename suffix to pair with (default: 'mix' for 0001_mix.mp3)",
    )

    p = commands.add_parser("guitarset", help="GuitarSet .jams annotations to .lab files")
    p.add_argument("annotation_dir")
    p.add_argument("labels_dir")
    p.add_argument("--audio", choices=("mic", "mix"), default="mic",
                   help="the recording that the labels are named after")

    p = commands.add_parser("prepare", help="audio + .lab files to training features")
    p.add_argument("audio_dir", nargs="?", default=None)
    p.add_argument("labels_dir", nargs="?", default=None)
    p.add_argument("out_dir")
    p.add_argument(
        "--dataset",
        action="append",
        type=_parse_dataset_spec,
        default=[],
        help="repeatable NAME=AUDIO_DIR:LABELS_DIR to combine multiple datasets",
    )
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--group-by", choices=("auto", "song", "parent", "guitarset"), default="auto")
    p.add_argument("--non-music-dir", default=None,
                   help="folder of speech/ambient/silence audio labeled as N")
    p.add_argument("--vocals-dir", default=None,
                   help="folder of solo singing vocals mixed onto training songs")
    p.add_argument("--vocal-copies", type=int, default=1)

    p = commands.add_parser("train", help="train or fine-tune on prepared features")
    p.add_argument("data_dir")
    p.add_argument("out_dir")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--from-checkpoint", default=None,
                   help="optional existing best.pt checkpoint to fine-tune from")
    p.add_argument("--tuning-jitter", dest="tuning_jitter_bins", type=float, default=0.6,
                   help="max fractional CQT bin shift (0.6 bins ~= +-30 cents)")
    p.add_argument("--feature-noise", type=float, default=0.05)
    p.add_argument("--silence-prob", type=float, default=0.03)

    p = commands.add_parser("export", help="checkpoint to ONNX")
    p.add_argument("checkpoint")
    p.add_argument("out_dir")

    p = commands.add_parser("predict", help="predict Basic & Rich chords for an audio or MV file")
    p.add_argument("input_path")
    p.add_argument("model_dir")
    p.add_argument("--mode", choices=("both", "basic", "rich"), default="both")
    p.add_argument("--transpose", type=int, default=0,
                   help="shift output chords by N semitones (use negative for capo)")
    p.add_argument("--smooth-frames", type=int, default=5)
    p.add_argument("--min-duration", type=float, default=0.35)
    p.add_argument("--bass-threshold", type=float, default=0.5)
    p.add_argument("--hmm-penalty", type=float, default=2.0,
                   help="Viterbi transition penalty for chord stability (0 disables HMM)")
    p.add_argument("--no-beat-sync", dest="beat_sync", action="store_false",
                   help="disable beat-synced probability pooling")
    p.add_argument("--separate", action="store_true",
                   help="remove vocals/drums with optional demucs before predicting chords")
    p.add_argument("--json", dest="as_json", action="store_true", help="print JSON output")

    p = commands.add_parser("eval", help="score an ONNX model on paired audio + .lab songs")
    p.add_argument("audio_dir")
    p.add_argument("labels_dir")
    p.add_argument("model_dir")
    p.add_argument("--smooth-frames", type=int, default=5)
    p.add_argument("--min-duration", type=float, default=0.35)
    p.add_argument("--bass-threshold", type=float, default=0.5)
    p.add_argument("--hmm-penalty", type=float, default=2.0)
    p.add_argument("--no-beat-sync", dest="beat_sync", action="store_false")
    p.add_argument("--separate", action="store_true")
    p.add_argument("--json", dest="as_json", action="store_true", help="print full JSON report")

    p = commands.add_parser("push", help="publish a version to Hugging Face")
    p.add_argument("model_dir")
    p.add_argument("repo_id")
    p.add_argument("version")
    p.add_argument("--public", dest="private", action="store_false",
                   help="create the repo as public (no effect if it exists)")

    p = commands.add_parser("pull", help="download a version from Hugging Face")
    p.add_argument("repo_id")
    p.add_argument("version")
    p.add_argument("out_dir")

    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    # Imported here so that --help, aam, guitarset, predict, eval, and push/pull do not load torch.
    if command == "aam":
        from .aam import convert

        print(f"Wrote {len(convert(**args))} .lab files")
    elif command == "guitarset":
        from .guitarset import convert

        print(f"Wrote {len(convert(**args))} .lab files")
    elif command == "prepare":
        from .data import prepare, prepare_many

        datasets = args.pop("dataset")
        audio_dir = args.pop("audio_dir")
        labels_dir = args.pop("labels_dir")
        out_dir = args.pop("out_dir")
        if datasets:
            if audio_dir or labels_dir:
                parser.error("Pass either AUDIO_DIR LABELS_DIR OUT_DIR or --dataset ... OUT_DIR")
            prepare_many(datasets, out_dir, **args)
        else:
            if not audio_dir or not labels_dir:
                parser.error("prepare requires AUDIO_DIR LABELS_DIR OUT_DIR (or --dataset)")
            prepare(audio_dir, labels_dir, out_dir, **args)
    elif command == "train":
        from .train import train

        print(train(**args))
    elif command == "export":
        from .export import export_onnx

        print(export_onnx(**args))
    elif command == "predict":
        from .decode import ChordPredictor

        mode = args.pop("mode")
        as_json = args.pop("as_json")
        input_path = args.pop("input_path")
        model_dir = args.pop("model_dir")
        result = ChordPredictor(model_dir).predict_file(input_path, **args)
        if as_json:
            print(json.dumps(result, indent=2))
        else:
            for seg in result["chords"]:
                if mode == "both":
                    label = (
                        seg["basic"]
                        if seg["basic"] == seg["rich"]
                        else f"{seg['basic']}  (rich: {seg['rich']})"
                    )
                else:
                    label = seg[mode]
                print(f"{seg['start']:7.3f}  {seg['end']:7.3f}  {label}")
    elif command == "eval":
        from .evaluate import evaluate_directory

        as_json = args.pop("as_json")
        report = evaluate_directory(**args)
        if as_json:
            print(json.dumps(report, indent=2))
        else:
            ov = report["overall"]
            print(
                f"Evaluated {ov['songs']} song(s) ({ov['evaluated_seconds']:.1f}s) "
                f"with model {report['model_version']}:"
            )
            print(
                f"  Basic: {ov['basic_accuracy'] * 100:5.1f}%  |  "
                f"Rich: {ov['rich_accuracy'] * 100:5.1f}%  |  "
                f"Root: {ov['root_accuracy'] * 100:5.1f}%  |  "
                f"Bass: {ov['bass_accuracy'] * 100:5.1f}%"
            )
            if ov["n_accuracy"] is not None:
                print(f"  No-Chord (N): {ov['n_accuracy'] * 100:5.1f}%")
            print(
                f"  Segments: {ov['pred_segments']} predicted vs {ov['ref_segments']} reference"
            )
    elif command == "push":
        from .hub import push

        print(push(**args))
    else:
        from .hub import pull

        print(pull(**args))


if __name__ == "__main__":
    main()
