"""Grokking on modular addition: training, Fourier analysis, ablations and structured-holdout experiments."""

COMMANDS = {
    "train": "grokking.train",
    "plot": "grokking.plot",
    "compare": "grokking.compare",
    "fourier": "grokking.fourier",
    "ablate": "grokking.ablate",
    "ood": "grokking.ood",
    "experiments": "grokking.experiments",
    "controls": "grokking.controls",
    "batch": "grokking.batch",
}


def main(argv=None) -> None:
    """`grokking <command> [options]`: dispatch to the module's own command-line interface."""
    import importlib
    import sys

    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print("usage: grokking {" + ",".join(COMMANDS) + "} [options]\n"
              "Run `grokking <command> --help` for a command's options.")
        if argv and argv[0] not in ("-h", "--help"):
            print(f"unknown command {argv[0]!r}", file=sys.stderr)
            sys.exit(2)
        return
    rc = importlib.import_module(COMMANDS[argv[0]]).main(argv[1:])
    if isinstance(rc, int) and rc:
        sys.exit(rc)
