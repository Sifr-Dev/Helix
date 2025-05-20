# Helix prototype entry point (the attention harness).
import argparse
import sys


def greet(name):
    return f"hello, {name}"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="Helix")
    parser.add_argument("--version", action="store_true")
    parser.add_argument("name", nargs="?")
    args = parser.parse_args(argv)
    if args.version:
        print("Helix 0.1.0-proto")
    elif args.name:
        print(greet(args.name))
    else:
        print("Helix: prototype ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())
