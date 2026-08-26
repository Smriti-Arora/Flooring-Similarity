from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import EVAL_NOTES_PATH, OUTPUT_DIR, WEIGHTS
from .similarity import fuse_weighted, rank_indices


def load_visual_notes(path: Path | None = None) -> dict[str, list[str]]:
    
    path = Path(path or EVAL_NOTES_PATH)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return {}
    notes = data.get("notes", data)
    return {
        str(key): [str(item) for item in value]
        for key, value in notes.items()
        if key != "note" and isinstance(value, list)
    }


ABLATIONS = [
    ("CLIP only", {"clip": 1.0}),
    ("Color only", {"color": 1.0}),
    ("Texture only", {"texture": 1.0}),
    ("Pattern only", {"pattern": 1.0}),
    ("CLIP + Color", {"clip": 0.50, "color": 0.20}),
    ("CLIP + Texture", {"clip": 0.50, "texture": 0.15}),
    ("CLIP + Pattern", {"clip": 0.50, "pattern": 0.10}),
    ("CLIP + Color + Texture", {"clip": 0.50, "color": 0.20, "texture": 0.15}),
    ("CLIP + Color + Pattern", {"clip": 0.50, "color": 0.20, "pattern": 0.10}),
    ("CLIP + Texture + Pattern", {"clip": 0.50, "texture": 0.15, "pattern": 0.10}),
    ("CLIP + Color + Texture + Pattern", {"clip": 0.50, "color": 0.20, "texture": 0.15, "pattern": 0.10}),
]


def precision_at_k(predicted: list[str], relevant: list[str], k: int) -> float:
    top = predicted[:k]
    if not top:
        return 0.0
    hits = sum(1 for item in top if item in relevant)
    return hits / k


def mean_reciprocal_rank(predicted: list[str], relevant: list[str]) -> float:
    for index, item in enumerate(predicted, start=1):
        if item in relevant:
            return 1.0 / index
    return 0.0


def _metrics_for_ranking(predicted: list[str], relevant: list[str]) -> dict:
    hits_at_5 = sum(1 for item in predicted[:5] if item in relevant)
    n_rel = max(len(relevant), 1)
    relevant_ranks = {
        sku: (predicted.index(sku) + 1 if sku in predicted else None) for sku in relevant
    }
    return {
        "precision_at_1": precision_at_k(predicted, relevant, 1),
        "precision_at_3": precision_at_k(predicted, relevant, 3),
        "precision_at_5": precision_at_k(predicted, relevant, 5),
        "recall_at_5": hits_at_5 / n_rel,
        "all_relevant_in_top5": hits_at_5 == len(relevant) and len(relevant) > 0,
        "relevant_ranks": relevant_ranks,
        "mrr": mean_reciprocal_rank(predicted, relevant),
        "top5": predicted[:5],
        "relevant": relevant,
    }


def _overall(per_query: dict) -> dict:
    keys = ("precision_at_1", "precision_at_3", "precision_at_5", "recall_at_5", "mrr")
    n = max(len(per_query), 1)
    overall = {key: sum(row[key] for row in per_query.values()) / n for key in keys}
    overall["queries_all_relevant_in_top5"] = sum(
        1 for row in per_query.values() if row.get("all_relevant_in_top5")
    )
    return overall


def _score_maps_from_results(results: dict) -> dict[str, tuple[list[str], dict[str, np.ndarray]]]:
    maps = {}
    for query_name, ranked in results.items():
        skus = [item["sku"] for item in ranked]
        maps[query_name] = (
            skus,
            {
                "clip": np.array([item["clip_score"] for item in ranked], dtype=np.float32),
                "color": np.array([item["color_score"] for item in ranked], dtype=np.float32),
                "texture": np.array([item["texture_score"] for item in ranked], dtype=np.float32),
                "pattern": np.array([item["pattern_score"] for item in ranked], dtype=np.float32),
                "material": np.array([item["material_score"] for item in ranked], dtype=np.float32),
            },
        )
    return maps


def _feature_separation(score_maps: dict, ground_truth: dict) -> dict:
    stats = {}
    for feat in ("clip", "color", "texture", "pattern", "material"):
        rel, nonrel = [], []
        for query_name, (skus, scores) in score_maps.items():
            relevant = set(ground_truth.get(query_name, []))
            for idx, sku in enumerate(skus):
                value = float(scores[feat][idx])
                if sku in relevant:
                    rel.append(value)
                else:
                    nonrel.append(value)
        if not rel or not nonrel:
            continue
        stats[feat] = {
            "mean_rel": float(np.mean(rel)),
            "mean_nrel": float(np.mean(nonrel)),
            "separation": float(np.mean(rel) - np.mean(nonrel)),
            "std_rel": float(np.std(rel)),
            "worst_rel": float(np.min(rel)),
            "best_nrel": float(np.max(nonrel)),
        }
    return stats


def _report_from_rankings(rankings: dict, ground_truth: dict) -> dict:
    per_query = {}
    for query_name, ranked in rankings.items():
        predicted = [item["sku"] if isinstance(item, dict) else item for item in ranked]
        per_query[query_name] = _metrics_for_ranking(predicted, ground_truth.get(query_name, []))
    return {"per_query": per_query, "overall": _overall(per_query)}


def run_ablations(results: dict, ground_truth: dict) -> dict:
    score_maps = _score_maps_from_results(results)
    report = {}
    print("\nPer-feature ablation (evaluation-only; does not change ranking)")
    print("=" * 72)
    for name, weights in ABLATIONS:
        per_query = {}
        for query_name, (skus, scores) in score_maps.items():
            active = {key: scores[key] for key in weights}
            fused, _, _ = fuse_weighted(active, weights)
            order = rank_indices(fused)
            predicted = [skus[int(idx)] for idx in order]
            per_query[query_name] = _metrics_for_ranking(predicted, ground_truth.get(query_name, []))
        overall = _overall(per_query)
        report[name] = {
            "weights": weights,
            "per_query": {
                query_name: {
                    "precision_at_1": row["precision_at_1"],
                    "precision_at_3": row["precision_at_3"],
                    "precision_at_5": row["precision_at_5"],
                    "mrr": row["mrr"],
                    "top5": row["top5"],
                }
                for query_name, row in per_query.items()
            },
            "overall": overall,
        }
        print(
            f"{name:<36} "
            f"P@1={overall['precision_at_1']:.3f}  "
            f"P@3={overall['precision_at_3']:.3f}  "
            f"P@5={overall['precision_at_5']:.3f}  "
            f"MRR={overall['mrr']:.3f}"
        )
    return report


def evaluate(
    results_path: Path | None = None,
    ground_truth: dict[str, list[str]] | None = None,
    *,
    notes_path: Path | None = None,
    output_dir: Path | None = None,
) -> dict:
    results_path = results_path or (OUTPUT_DIR / "ranked_results.json")
    output_dir = Path(output_dir or OUTPUT_DIR)
    ground_truth = ground_truth if ground_truth is not None else load_visual_notes(notes_path)

    payload = json.loads(results_path.read_text(encoding="utf-8"))
    results = payload["results"]
    fusion_name = payload.get("fusion") or "minmax"

    if not ground_truth:
        print("\nNo eval notes found; skip metrics (ranking is unchanged).")
        print(f"Place optional notes at {notes_path or EVAL_NOTES_PATH}")
        return {"note": "no eval labels", "per_query": {}, "overall": {}}

    per_query = {}
    print("\nOptional eval vs internal visual notes (not in the brief; unused by ranking)")
    print("=" * 72)

    for query_name, ranked in results.items():
        predicted = [item["sku"] for item in ranked]
        relevant = ground_truth.get(query_name, [])
        metrics = _metrics_for_ranking(predicted, relevant)
        per_query[query_name] = metrics
        print(f"\n{query_name}")
        print(
            f"  P@1={metrics['precision_at_1']:.2f}  "
            f"P@3={metrics['precision_at_3']:.2f}  "
            f"P@5={metrics['precision_at_5']:.2f}  "
            f"R@5={metrics['recall_at_5']:.2f}  "
            f"MRR={metrics['mrr']:.2f}"
        )
        print(f"  Top-5: {metrics['top5']}")
        print(f"  Relevant ranks: {metrics['relevant_ranks']}")

    overall = _overall(per_query)
    score_maps = _score_maps_from_results(results)
    separation = _feature_separation(score_maps, ground_truth)

    report = {
        "note": (
            "These labels are our visual notes, not provided in the assessment brief. "
            "Ranking does not use them."
        ),
        "fusion": fusion_name,
        "per_query": per_query,
        "overall": overall,
        "weights": payload.get("effective_weights") or payload.get("weights") or WEIGHTS,
        "configured_weights": payload.get("weights"),
        "material_active": payload.get("material_active"),
        "feature_separation": separation,
    }

    out_path = output_dir / "evaluation_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nOverall")
    print(
        f"  P@1={overall['precision_at_1']:.2f}  "
        f"P@3={overall['precision_at_3']:.2f}  "
        f"P@5={overall['precision_at_5']:.2f}  "
        f"R@5={overall['recall_at_5']:.2f}  "
        f"MRR={overall['mrr']:.2f}"
    )
    print(
        f"  All relevant in top-5: "
        f"{overall['queries_all_relevant_in_top5']}/{len(per_query)} queries"
    )
    print(f"Saved -> {out_path}")

    ablation = run_ablations(results, ground_truth)
    ablation_path = output_dir / "ablation_report.json"
    ablation_path.write_text(json.dumps(ablation, indent=2), encoding="utf-8")
    print(f"Saved ablation report -> {ablation_path}")
    return report
