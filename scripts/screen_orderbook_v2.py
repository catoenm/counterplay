"""Run only CPU scripted exchange checks and save a new immutable receipt."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from selfplay.orderbook_screen import screen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenarios", type=int, default=128)
    parser.add_argument("--predecessor", type=Path,
                        help="Optional earlier immutable preparation receipt; never overwritten")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("CPU evidence must be a new file")
    paths = ["selfplay/arena/market.py", "selfplay/arena/orderbook_v2.py",
             "selfplay/orderbook_screen.py", "scripts/screen_orderbook_v2.py"]
    before = {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}
    result = screen(scenarios=args.scenarios)
    if before != {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}:
        raise ValueError("Sources changed during CPU screen")
    result.update(at=datetime.now(timezone.utc).isoformat(), sources_sha256=before)
    if args.predecessor is not None:
        result.update(predecessor_receipt=str(args.predecessor),
                      predecessor_sha256=hashlib.sha256(args.predecessor.read_bytes()).hexdigest())
    data = (json.dumps(result, indent=2, allow_nan=False) + "\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        out.write(data); out.flush(); os.fsync(out.fileno())
    print(json.dumps({"receipt": str(args.output), "sha256": hashlib.sha256(data).hexdigest(),
                      "summaries": {k: {a: b for a, b in v.items() if a != "candidate_mean_pnl_by_scenario"}
                                    for k, v in result["summaries"].items()}}, indent=2))


if __name__ == "__main__":
    main()
