"""Command line: ksae-tone guitarset | prepare | train | export | predict | push | pull."""

import argparse
import json


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ksae-tone", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("guitarset", help="GuitarSet .jams annotations to .lab files")
    p.add_argument("annotation_dir")
    p.add_argument("labels_dir")
    p.add_argument("--audio", choices=("mic", "mix"), default="mic",
                   help="the recording that the labels are named after")

    p = commands.add_parser("prepare", help="audio + .lab files to training features")
    p.add_argument("audio_dir")
    p.add_argument("labels_dir")
    p.add_argument("out_dir")
    p.add_argument("--val-fraction", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)

    p = commands.add_parser("train", help="train on prepared features")
    p.add_argument("data_dir")
    p.add_argument("out_dir")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)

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
    p.add_argument("--json", dest="as_json", action="store_true", help="print JSON output")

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
    # Imported here so that --help, predict, and push/pull do not load torch.
    if command == "guitarset":
        from .guitarset import convert

        print(f"Wrote {len(convert(**args))} .lab files")
    elif command == "prepare":
        from .data import prepare

        prepare(**args)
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
    elif command == "push":
        from .hub import push

        print(push(**args))
    else:
        from .hub import pull

        print(pull(**args))


if __name__ == "__main__":
    main()
