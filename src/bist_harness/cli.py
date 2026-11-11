"""Command-line entry point; research commands arrive in later milestones."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="bist-harness",
        description="BIST educational financial research harness (initial setup).",
    )
    parser.parse_args()
    parser.print_help()


if __name__ == "__main__":
    main()
