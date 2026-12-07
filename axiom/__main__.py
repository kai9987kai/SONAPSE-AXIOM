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
    else:
        from axiom.auditing import verify_package, exhaust
        result = verify_package(args.path) if args.path else exhaust(args.width)
        print(json.dumps(result, indent=2))
        if not result["ok"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
