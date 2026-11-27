"""Ingestion : python scripts/ingest.py --corpus corpus/   (à implémenter)."""
import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", default="corpus/")
    args = p.parse_args()
    print(f"Ingestion pas encore implémentée (corpus : {args.corpus})")


if __name__ == "__main__":
    main()
