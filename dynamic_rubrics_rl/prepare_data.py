from __future__ import annotations

import argparse
from pathlib import Path

from .data import prepare_dataset
from .io_utils import sha256_file, write_json


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract RSTPReid and build the deterministic RDA attribute cache")
    parser.add_argument("--rstp-zip", required=True, help="Path to the RSTPReid archive")
    parser.add_argument("--rda-zip", required=True, help="Path to the ICL RDA annotation archive")
    parser.add_argument("--extract-dir", default="data/RSTPReid")
    parser.add_argument("--attribute-cache", default="artifacts/attribute_cache.json")
    parser.add_argument("--summary", default="artifacts/data_summary.json")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = prepare_dataset(args.rstp_zip, args.rda_zip, args.extract_dir, args.attribute_cache)
    summary["rstp_zip_sha256"] = sha256_file(args.rstp_zip)
    summary["rda_zip_sha256"] = sha256_file(args.rda_zip)
    write_json(args.summary, summary)
    print(f"Prepared RSTPReid at {summary['dataset_root']}")
    print(f"Attribute cache: {Path(args.attribute_cache).resolve()}")


if __name__ == "__main__":
    main()
