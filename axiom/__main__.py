"""Local command line entry points."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="axiom")
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit")
    audit.add_argument("path", type=Path, nargs="?")
    audit.add_argument("--width", type=int, default=3)
    serve = commands.add_parser("serve")
    serve.add_argument("--port", type=int, default=8788)
    glyph = commands.add_parser("glyph", help="run the offline handwritten calibration demonstration")
    glyph.add_argument("--episode", type=int, default=0, help="episode index, 0 to 95")
    glyph.add_argument("--count", type=int, default=2, help="number of questions, 0 to 8")
    glyph.add_argument("--policy", default="short_information")
    glyph.add_argument("--reveal", action="store_true")
    glyph.add_argument("--corrupt", action="store_true")
    bench = commands.add_parser("benchmark")
    bench.add_argument("--profile", choices=("smoke", "pilot", "full"), default="smoke")
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--cc")
    args = parser.parse_args()
    if args.command == "benchmark":
        from benchmarks.run import run
        run(args.profile, args.output, args.cc)
    elif args.command == "serve":
        from axiom.server import serve as start
        start(args.port)
    elif args.command == "glyph":
        from axiom.lab import trial
        try:
            print(json.dumps(trial(vars(args)), indent=2))
        except ValueError as error:
            parser.error(str(error))
    else:
        if args.path and (args.path.suffix == ".axf" or (args.path / "model.axf").is_file()):
            from axiom.quantisation.fixed import inspect
            try:
                print(json.dumps(inspect(args.path), indent=2))
            except (ValueError, OSError) as error:
                parser.error(str(error))
            return
        if args.path and (args.path.suffix == ".axw" or (args.path / "model.axw").is_file()):
            from axiom.quantisation.courier import inspect
            try:
                print(json.dumps(inspect(args.path), indent=2))
            except (ValueError, OSError) as error:
                parser.error(str(error))
            return
        if args.path and (args.path.suffix == ".axj" or (args.path / "model.axj").is_file()):
            from axiom.quantisation.joint import inspect
            try:
                print(json.dumps(inspect(args.path), indent=2))
            except (ValueError, OSError) as error:
                parser.error(str(error))
            return
        if args.path and any((args.path / n).is_file() for n in ("glyph.axg", "voice.axs", "pen.axk")):
            from axiom.runtime.sensors import inspect
            try:
                print(json.dumps(inspect(args.path), indent=2))
            except (ValueError, OSError) as error:
                parser.error(str(error))
            return
        from axiom.auditing import verify_package, exhaust
        result = verify_package(args.path) if args.path else exhaust(args.width)
        print(json.dumps(result, indent=2))
        if not result["ok"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
