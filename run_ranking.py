from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow `python run_ranking.py` from repo root.
ROOT = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from floor_match.config import EVAL_NOTES_PATH, OUTPUT_DIR, QUERY_DIR, SKU_DIR
from floor_match.evaluate import evaluate
from floor_match.rank import rank_all_queries
from floor_match.visualize import visualize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rank flooring products for room query images (N queries × M SKUs)."
    )
    parser.add_argument(
        "--query-dir",
        type=Path,
        default=QUERY_DIR,
        help="Folder of room photos (default: ./query)",
    )
    parser.add_argument(
        "--sku-dir",
        type=Path,
        default=SKU_DIR,
        help="Folder of product surface photos (default: ./sku)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Where to write rankings and visualizations (default: ./outputs)",
    )
    parser.add_argument(
        "--eval",
        action="store_true",
        help="Optional metrics vs eval/visual_notes.json (not used by ranking).",
    )
    parser.add_argument(
        "--eval-notes",
        type=Path,
        default=EVAL_NOTES_PATH,
        help="JSON of optional visual notes for --eval only.",
    )
    parser.add_argument(
        "--skip-viz",
        action="store_true",
        help="Skip contact-sheet visualizations.",
    )
    parser.add_argument(
        "--top-k-viz",
        type=int,
        default=0,
        help="Products to show on the ranking board (0 = entire catalog, most→least).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = rank_all_queries(
        query_dir=args.query_dir,
        sku_dir=args.sku_dir,
        output_dir=args.output_dir,
    )
    results_path = Path(payload["output_dir"]) / "ranked_results.json"
    if args.eval:
        evaluate(
            results_path=results_path,
            notes_path=args.eval_notes,
            output_dir=args.output_dir,
        )
    if not args.skip_viz:
        visualize(
            results_path=results_path,
            query_dir=args.query_dir,
            sku_dir=args.sku_dir,
            output_dir=args.output_dir,
            top_k=args.top_k_viz,
        )


if __name__ == "__main__":
    main()
