"""
detector.py  -  Main entry point for the URL Phishing Detection Tool
=======================================================================

Usage examples
--------------
  python detector.py --train
  python detector.py --url "http://paypal-secure.xyz/login/verify"
  python detector.py --file urls.txt
  python detector.py --interactive
  python detector.py --url "https://google.com" --verbose
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

from dataset_builder import build_dataset
from model_trainer   import train_model, load_model
from risk_scorer     import score_url, score_batch, print_report
from preprocessor    import load_scaler

DATASET_PATH = "phishing_dataset.csv"
MODEL_PATH   = "phishing_model.pkl"
SCALER_PATH  = "scaler.pkl"


def _ensure_trained():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        print("[INFO] No trained model found. Building dataset and training now...\n")
        _run_training()
    return load_model(MODEL_PATH), load_scaler(SCALER_PATH)


def _run_training():
    build_dataset(n_legit=2000, n_phish=2000, output_path=DATASET_PATH)
    train_model(csv_path=DATASET_PATH, model_path=MODEL_PATH, scaler_path=SCALER_PATH)


def cmd_train(args):
    print("=" * 60)
    print("PHISHING DETECTOR - TRAINING PIPELINE")
    print("=" * 60)
    _run_training()
    print("\nDone. Run with --url or --interactive to analyse URLs.")


def cmd_url(args):
    model, scaler = _ensure_trained()
    result = score_url(args.url, model, scaler)
    print_report(result, verbose=args.verbose)


def cmd_file(args):
    if not os.path.exists(args.file):
        print(f"[ERROR] File not found: {args.file}")
        sys.exit(1)

    with open(args.file, "r", encoding="utf-8") as f:
        urls = [line.strip() for line in f if line.strip()]

    if not urls:
        print("[ERROR] No URLs found in file.")
        sys.exit(1)

    model, scaler = _ensure_trained()
    results = score_batch(urls, model, scaler)

    print(f"\nAnalysed {len(results)} URL(s) - sorted by risk (highest first):\n")
    for r in results:
        print_report(r, verbose=args.verbose)

    print("\n" + "=" * 64)
    print(f"  {'Band':<12} {'Score':>6}  URL")
    print("  " + "-" * 60)
    for r in results:
        url_display = (r["url"][:52] + "...") if len(r["url"]) > 52 else r["url"]
        print(f"  {r['risk_emoji']} {r['risk_band']:<10} {r['risk_score']:>4}/100  {url_display}")


def cmd_interactive(args):
    model, scaler = _ensure_trained()
    print("\n" + "=" * 60)
    print("  Phishing Detector - Interactive Mode")
    print("  Type a URL and press Enter. Type 'quit' to exit.")
    print("=" * 60)

    while True:
        try:
            raw = input("\n> URL: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            break

        if raw.lower() in ("quit", "exit", "q"):
            print("Exiting.")
            break

        if not raw:
            continue

        result = score_url(raw, model, scaler)
        print_report(result, verbose=args.verbose)


def build_parser():
    parser = argparse.ArgumentParser(
        prog="detector",
        description="URL Phishing Detection Tool - powered by Scikit-learn",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python detector.py --train
  python detector.py --url "http://paypal-secure.xyz/login"
  python detector.py --file urls.txt --verbose
  python detector.py --interactive
        """,
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train",       action="store_true", help="Build dataset and train the model")
    mode.add_argument("--url",         metavar="URL",       help="Analyse a single URL")
    mode.add_argument("--file",        metavar="PATH",      help="Analyse URLs from a text file (one per line)")
    mode.add_argument("--interactive", action="store_true", help="Enter interactive prompt mode")

    parser.add_argument("--verbose", "-v", action="store_true", help="Show all 29 feature values")

    return parser


def main():
    parser = build_parser()
    args   = parser.parse_args()

    if args.train:
        cmd_train(args)
    elif args.url:
        cmd_url(args)
    elif args.file:
        cmd_file(args)
    elif args.interactive:
        cmd_interactive(args)


if __name__ == "__main__":
    main()