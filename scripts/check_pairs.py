"""Show where titles you expect to match actually rank.

Usage: python -m scripts.check_pairs [--weight 0.6] [--pairs scripts/expected_pairs.txt]
Each line of the pairs file is "Source title | Expected title".
"""
import argparse
from pathlib import Path

import numpy as np

from app.config import BASE_DIR
from app.services.recommendation_service import RecommendationService


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=BASE_DIR / "scripts" / "expected_pairs.txt")
    parser.add_argument("--weights", type=float, nargs="+", default=[0.0, 0.3, 0.6, 0.8, 1.0])
    parser.add_argument("--top", type=int, default=10, help="count as a hit if within this rank")
    args = parser.parse_args()
    pairs = [tuple(p.strip() for p in line.split("|")) for line in args.pairs.read_text().splitlines()
             if "|" in line and not line.startswith("#")]
    print(f"Rank of the expected title among all titles (hit = top {args.top}); weight 0 = TF-IDF only")
    for weight in args.weights:
        service = RecommendationService.load(BASE_DIR / "artifacts", weight)
        if weight > 0 and not service.semantic_enabled:
            print("No embeddings in artifacts/: run python -m scripts.train_model first"); return
        ranks = []
        for source, expected in pairs:
            try:
                service.find(source), service.find(expected)
            except LookupError as exc:
                print(f"  skipped (title not found): {exc.query}")
                continue
            scores = service.similarities(service.find(source)[0])
            scores[service.find(source)[0]] = -1
            ranks.append(int((scores > scores[service.find(expected)[0]]).sum()) + 1)
        hits = sum(r <= args.top for r in ranks)
        print(f"weight {weight:.1f}: {hits}/{len(ranks)} hits  ranks={ranks}")


if __name__ == "__main__":
    main()
