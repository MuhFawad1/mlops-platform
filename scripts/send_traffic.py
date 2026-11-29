"""Replay simulated applications against the scoring API (local demo helper).

uv run python scripts/send_traffic.py --rows 2000 --drift 0.7
"""

from __future__ import annotations

import argparse
import time

import httpx

from mlops_platform import data
from mlops_platform.schema import FEATURES


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8080/v1/predict")
    parser.add_argument("--rows", type=int, default=2_000)
    parser.add_argument("--batch", type=int, default=20)
    parser.add_argument("--drift", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    records = data.generate(args.rows, seed=args.seed, drift=args.drift)[FEATURES]
    payloads = records.to_dict(orient="records")
    sent = 0
    with httpx.Client(timeout=10) as client:
        for start in range(0, len(payloads), args.batch):
            batch = payloads[start : start + args.batch]
            client.post(args.url, json={"records": batch}).raise_for_status()
            sent += len(batch)
            time.sleep(0.05)
    print(f"sent {sent} records (drift={args.drift}) to {args.url}")


if __name__ == "__main__":
    main()
