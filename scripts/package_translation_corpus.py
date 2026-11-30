"""Package the expanded corpus for browser training, preserving Tatoeba credits."""

import argparse
import gzip
import json
from pathlib import Path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    keys = ("km", "en", "split", "origin", "credits")
    with args.corpus.open(encoding="utf-8") as source:
        lines = []
        for line in source:
            pair = json.loads(line)
            record = {key: pair[key] for key in keys if key in pair}
            lines.append(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
    args.output.write_bytes(gzip.compress(("\n".join(lines) + "\n").encode(), mtime=0))
