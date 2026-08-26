from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .config import (
    OUTPUT_DIR,
    QUERY_DIR,
    SKU_COLOR_REGION_COUNT,
    SKU_DIR,
    UNIFORM_MIX_MAX,
    WEIGHTS,
)
from .features import (
    ClipEmbedder,
    color_similarity,
    extract_color_bundle,
    extract_material_features,
    extract_pattern_features,
    extract_texture_features,
    material_similarity,
    material_vectors_are_constant,
    pattern_similarity,
    pool_color_bundles,
    pool_texture_hists,
    texture_similarity,
)
from .floor_roi import extract_query_floor_patches, extract_sku_surface_patches, prepare_sku_surface
from .io_utils import bgr_to_pil, list_images, load_bgr
from .similarity import (
    apply_uniform_floor_priors,
    cosine_scores,
    fusion_formula_text,
    fuse_weighted,
    mix_adjusted_weights,
    rank_indices,
    scores_to_ranks,
)


QUERY_SOURCE = "floor_crop"
SKU_SOURCE = "product_surface"


def _build_sku_features(
    names: list[str],
    folder: Path,
    embedder: ClipEmbedder,
    *,
    extract_material: bool = False,
) -> dict:
    clips, colors, textures, patterns, materials = [], [], [], [], []
    for name in names:
        image = load_bgr(folder / name)
        surface = prepare_sku_surface(image)
        regions = extract_sku_surface_patches(image)[:SKU_COLOR_REGION_COUNT]
        # CLIP stays the original single product-surface embedding.
        clips.append(embedder.embed_pil([bgr_to_pil(surface)])[0])
        colors.append(pool_color_bundles([extract_color_bundle(patch) for _, patch in regions]))
        textures.append(extract_texture_features(surface))
        patterns.append(extract_pattern_features(surface))
        if extract_material:
            materials.append(extract_material_features(surface))

    return {
        "clip": np.stack(clips),
        "color": colors,
        "texture": np.stack(textures),
        "pattern": patterns,
        "material": materials,
        "source": SKU_SOURCE,
    }


def _build_query_features(
    names: list[str],
    folder: Path,
    embedder: ClipEmbedder,
    *,
    debug_dir: Path | None = None,
    extract_material: bool = False,
) -> dict:
    clip_patches, color_patches, texture_patches, pattern_patches, material_patches = [], [], [], [], []
    color_pooled, texture_pooled = [], []
    patch_names: list[list[str]] = []

    if debug_dir is not None:
        debug_dir.mkdir(parents=True, exist_ok=True)

    for name in names:
        image = load_bgr(folder / name)
        patches = extract_query_floor_patches(image)

        p_names, p_clips, p_colors, p_textures, p_patterns, p_materials = [], [], [], [], [], []
        for patch_name, patch in patches:
            p_names.append(patch_name)
            p_clips.append(embedder.embed_pil([bgr_to_pil(patch)])[0])
            p_colors.append(extract_color_bundle(patch))
            p_textures.append(extract_texture_features(patch))
            p_patterns.append(extract_pattern_features(patch))
            if extract_material:
                p_materials.append(extract_material_features(patch))
            if debug_dir is not None:
                cv2.imwrite(str(debug_dir / f"{Path(name).stem}_{patch_name}.jpg"), patch)

        clip_patches.append(np.stack(p_clips))
        color_patches.append(p_colors)
        texture_patches.append(np.stack(p_textures))
        pattern_patches.append(p_patterns)
        material_patches.append(p_materials)
        color_pooled.append(pool_color_bundles(p_colors))
        texture_pooled.append(pool_texture_hists(list(np.stack(p_textures))))
        patch_names.append(p_names)
        print(f"  {name}: {len(patches)} floor patches (LAB/HSV color, region LBP, no WB)")

    return {
        "clip_patches": clip_patches,
        "color_patches": color_patches,
        "color_pooled": color_pooled,
        "texture_patches": texture_patches,
        "texture_pooled": texture_pooled,
        "pattern_patches": pattern_patches,
        "material_patches": material_patches,
        "patch_names": patch_names,
        "source": QUERY_SOURCE,
    }


def _mean_clip_scores(query_patches: np.ndarray, sku_clips: np.ndarray) -> np.ndarray:
    per_patch = [cosine_scores(query_patches[i], sku_clips) for i in range(len(query_patches))]
    return np.mean(np.stack(per_patch), axis=0).astype(np.float32)


def _pooled_color_scores(query_bundle: dict, sku_bundles: list[dict]) -> np.ndarray:
    return np.array(
        [color_similarity(query_bundle, sku_bundle) for sku_bundle in sku_bundles],
        dtype=np.float32,
    )


def _mean_texture_scores(query_textures: np.ndarray, sku_textures: np.ndarray) -> np.ndarray:
    per_patch = []
    for i in range(len(query_textures)):
        per_patch.append(
            np.array(
                [texture_similarity(query_textures[i], sku) for sku in sku_textures],
                dtype=np.float32,
            )
        )
    return np.mean(np.stack(per_patch), axis=0).astype(np.float32)


def _max_pattern_scores(query_patterns: list[dict], sku_patterns: list[dict]) -> np.ndarray:
    scores = []
    for sku_pattern in sku_patterns:
        scores.append(max(pattern_similarity(query_pattern, sku_pattern) for query_pattern in query_patterns))
    return np.array(scores, dtype=np.float32)


def _max_material_scores(query_materials: list[dict], sku_materials: list[dict]) -> np.ndarray:
    scores = []
    for sku_material in sku_materials:
        scores.append(
            max(material_similarity(query_material, sku_material) for query_material in query_materials)
        )
    return np.array(scores, dtype=np.float32)


def _pair_feature_block(
    *,
    raw: float,
    normalized: float,
    rank: int,
    contribution: float,
    query_source: str,
    sku_source: str,
    per_region: dict | None = None,
) -> dict:
    block = {
        "raw": float(raw),
        "normalized": float(normalized),
        "rank": int(rank),
        "contribution": float(contribution),
        "query_source": query_source,
        "sku_source": sku_source,
    }
    if per_region is not None:
        block["per_region"] = per_region
    return block


def _per_region_color(query_bundles: list[dict], sku_bundle: dict, patch_names: list[str]) -> dict:
    return {
        name: float(color_similarity(bundle, sku_bundle))
        for name, bundle in zip(patch_names, query_bundles)
    }


def _per_region_texture(query_hists: np.ndarray, sku_hist: np.ndarray, patch_names: list[str]) -> dict:
    return {
        name: float(texture_similarity(query_hists[idx], sku_hist))
        for idx, name in enumerate(patch_names)
    }


def _per_region_pattern(query_patterns: list[dict], sku_pattern: dict, patch_names: list[str]) -> dict:
    return {
        name: float(pattern_similarity(query_pattern, sku_pattern))
        for name, query_pattern in zip(patch_names, query_patterns)
    }


def rank_all_queries(
    *,
    query_dir: Path = QUERY_DIR,
    sku_dir: Path = SKU_DIR,
    weights: dict[str, float] | None = None,
    output_dir: Path = OUTPUT_DIR,
) -> dict:
    weights = dict(weights or WEIGHTS)
    query_dir = Path(query_dir)
    sku_dir = Path(sku_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    query_names = list_images(query_dir)
    sku_names = list_images(sku_dir)
    if not query_names:
        raise FileNotFoundError(f"No query images in {query_dir}")
    if not sku_names:
        raise FileNotFoundError(f"No SKU images in {sku_dir}")

    n_queries = len(query_names)
    n_products = len(sku_names)
    sku_index = {name: i for i, name in enumerate(sku_names)}
    extract_material = float(weights.get("material", 0.0)) > 0.0

    print(f"Queries: {n_queries} | Products: {n_products}")
    print("Loading CLIP...")
    embedder = ClipEmbedder()

    print("Extracting query floor multi-crop features...")
    query_feats = _build_query_features(
        query_names,
        query_dir,
        embedder,
        debug_dir=output_dir / "floor_patches",
        extract_material=extract_material,
    )

    print("Extracting product region features...")
    sku_feats = _build_sku_features(
        sku_names,
        sku_dir,
        embedder,
        extract_material=extract_material,
    )

    effective_weights = dict(weights)
    material_constant = True
    material_used = False
    if extract_material:
        material_constant = material_vectors_are_constant(sku_feats["material"])
        material_used = not material_constant
        if not material_used:
            effective_weights["material"] = 0.0
            print("Material finish channel unused: catalog vectors have near-zero variance.")
    else:
        print("Material feel comes from CLIP. Finish-vector weight is 0 (set WEIGHTS['material'] to enable).")

    results = {}
    diagnostics = {}
    query_stats = {}
    print(f"\nRanking all {n_products} products per query (floor similarity)...")
    print(f"Weights: {effective_weights}")
    print("Fusion:  per-query min-max, then weighted sum")

    zeros = np.zeros(n_products, dtype=np.float32)
    for q_idx, query_name in enumerate(query_names):
        if extract_material and sku_feats["material"]:
            material_scores = _max_material_scores(
                query_feats["material_patches"][q_idx],
                sku_feats["material"],
            )
        else:
            material_scores = zeros
        score_map = {
            "clip": _mean_clip_scores(query_feats["clip_patches"][q_idx], sku_feats["clip"]),
            "color": _pooled_color_scores(query_feats["color_pooled"][q_idx], sku_feats["color"]),
            "texture": _mean_texture_scores(
                query_feats["texture_patches"][q_idx],
                sku_feats["texture"],
            ),
            "pattern": _max_pattern_scores(
                query_feats["pattern_patches"][q_idx],
                sku_feats["pattern"],
            ),
            "material": material_scores,
        }

        query_spread = float(query_feats["color_pooled"][q_idx]["l_spread"])
        query_weights, mix = mix_adjusted_weights(effective_weights, query_spread)
        fused, normalized, contrib = fuse_weighted(
            score_map,
            query_weights,
            clip_color_floor=mix < UNIFORM_MIX_MAX,
        )
        fused = apply_uniform_floor_priors(
            fused,
            mix=mix,
            query_color=query_feats["color_pooled"][q_idx],
            sku_colors=sku_feats["color"],
            clip_scores=score_map["clip"],
        )
        if mix > 0.05:
            print(f"  {query_name}: high plank-mix ({query_spread:.3f}) -> CLIP down, color/pattern up")
        query_stats[query_name] = {
            "l_spread": query_spread,
            "mix": mix,
            "weights": {key: float(value) for key, value in query_weights.items()},
        }

        clip_ranks = scores_to_ranks(score_map["clip"])
        color_ranks = scores_to_ranks(score_map["color"])
        texture_ranks = scores_to_ranks(score_map["texture"])
        pattern_ranks = scores_to_ranks(score_map["pattern"])
        material_ranks = scores_to_ranks(score_map["material"])

        def _ranked_list(method_fused: np.ndarray, method_norm: dict[str, np.ndarray]) -> list[dict]:
            ranked_items = []
            for rank, sku_idx in enumerate(rank_indices(method_fused), start=1):
                sku_idx = int(sku_idx)
                ranked_items.append(
                    {
                        "rank": rank,
                        "sku": sku_names[sku_idx],
                        "score": float(method_fused[sku_idx]),
                        "clip_score": float(score_map["clip"][sku_idx]),
                        "color_score": float(score_map["color"][sku_idx]),
                        "texture_score": float(score_map["texture"][sku_idx]),
                        "pattern_score": float(score_map["pattern"][sku_idx]),
                        "material_score": float(score_map["material"][sku_idx]),
                        "clip_norm": float(method_norm.get("clip", np.zeros(1))[sku_idx]) if "clip" in method_norm else 0.0,
                        "color_norm": float(method_norm.get("color", np.zeros(1))[sku_idx]) if "color" in method_norm else 0.0,
                        "texture_norm": float(method_norm.get("texture", np.zeros(1))[sku_idx]) if "texture" in method_norm else 0.0,
                        "pattern_norm": float(method_norm.get("pattern", np.zeros(1))[sku_idx]) if "pattern" in method_norm else 0.0,
                        "clip_rank": int(clip_ranks[sku_idx]),
                        "color_rank": int(color_ranks[sku_idx]),
                        "texture_rank": int(texture_ranks[sku_idx]),
                        "pattern_rank": int(pattern_ranks[sku_idx]),
                        "material_rank": int(material_ranks[sku_idx]),
                    }
                )
            return ranked_items

        ranked = _ranked_list(fused, normalized)
        results[query_name] = ranked

        query_diag = []
        patch_names = query_feats["patch_names"][q_idx]
        for item in ranked:
            sku_name = item["sku"]
            sku_idx = sku_index[sku_name]
            query_diag.append(
                {
                    "sku": sku_name,
                    "final_score": float(fused[sku_idx]),
                    "final_rank": int(item["rank"]),
                    "fusion": "minmax",
                    "features": {
                        "clip": _pair_feature_block(
                            raw=score_map["clip"][sku_idx],
                            normalized=normalized["clip"][sku_idx] if "clip" in normalized else 0.0,
                            rank=int(clip_ranks[sku_idx]),
                            contribution=float(contrib["clip"][sku_idx]) if "clip" in contrib else 0.0,
                            query_source=QUERY_SOURCE,
                            sku_source=SKU_SOURCE,
                        ),
                        "color": _pair_feature_block(
                            raw=score_map["color"][sku_idx],
                            normalized=normalized["color"][sku_idx] if "color" in normalized else 0.0,
                            rank=int(color_ranks[sku_idx]),
                            contribution=float(contrib["color"][sku_idx]) if "color" in contrib else 0.0,
                            query_source=QUERY_SOURCE,
                            sku_source=SKU_SOURCE,
                            per_region=_per_region_color(
                                query_feats["color_patches"][q_idx],
                                sku_feats["color"][sku_idx],
                                patch_names,
                            ),
                        ),
                        "texture": _pair_feature_block(
                            raw=score_map["texture"][sku_idx],
                            normalized=normalized["texture"][sku_idx] if "texture" in normalized else 0.0,
                            rank=int(texture_ranks[sku_idx]),
                            contribution=float(contrib["texture"][sku_idx]) if "texture" in contrib else 0.0,
                            query_source=QUERY_SOURCE,
                            sku_source=SKU_SOURCE,
                            per_region=_per_region_texture(
                                query_feats["texture_patches"][q_idx],
                                sku_feats["texture"][sku_idx],
                                patch_names,
                            ),
                        ),
                        "pattern": _pair_feature_block(
                            raw=score_map["pattern"][sku_idx],
                            normalized=normalized["pattern"][sku_idx] if "pattern" in normalized else 0.0,
                            rank=int(pattern_ranks[sku_idx]),
                            contribution=float(contrib["pattern"][sku_idx]) if "pattern" in contrib else 0.0,
                            query_source=QUERY_SOURCE,
                            sku_source=SKU_SOURCE,
                            per_region=_per_region_pattern(
                                query_feats["pattern_patches"][q_idx],
                                sku_feats["pattern"][sku_idx],
                                patch_names,
                            ),
                        ),
                        "material": _pair_feature_block(
                            raw=score_map["material"][sku_idx],
                            normalized=normalized["material"][sku_idx] if "material" in normalized else 0.0,
                            rank=int(material_ranks[sku_idx]),
                            contribution=float(contrib["material"][sku_idx]) if "material" in contrib else 0.0,
                            query_source=QUERY_SOURCE,
                            sku_source=SKU_SOURCE,
                        ),
                    },
                }
            )

        diagnostics[query_name] = query_diag

        print(f"\n{query_name}")
        for item in ranked:
            print(f"  {item['rank']:2d}. {item['sku']:<8}  {item['score']:.3f}")

    payload = {
        "approach": (
            "floor multi-crop + CLIP cosine + LAB/HSV color + LBP texture + pattern; "
            "per-query min-max weighted fusion; mix-adaptive weights; "
            "uniform-floor tone prior; CLIP carries material feel"
        ),
        "fusion": "minmax",
        "fusion_formula": fusion_formula_text(effective_weights),
        "weights": weights,
        "effective_weights": effective_weights,
        "material_active": material_used,
        "material_constant_catalog": material_constant,
        "query_feature_source": QUERY_SOURCE,
        "sku_feature_source": SKU_SOURCE,
        "query_dir": str(query_dir),
        "sku_dir": str(sku_dir),
        "output_dir": str(output_dir),
        "num_queries": n_queries,
        "num_products_ranked": n_products,
        "query_stats": query_stats,
        "results": results,
    }
    out_path = output_dir / "ranked_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    diag_path = output_dir / "pair_diagnostics.json"
    diag_path.write_text(
        json.dumps(
            {
                "note": (
                    "raw = feature similarity; normalized = per-query fusion normalization; "
                    "rank = 1 is best for that feature; contribution = weight * normalized; "
                    "query color/texture/pattern/CLIP come from floor crops, not the full room."
                ),
                "fusion": "minmax",
                "query_feature_source": QUERY_SOURCE,
                "sku_feature_source": SKU_SOURCE,
                "pairs": diagnostics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved full {n_products}-way rankings -> {out_path}")
    print(f"Saved pair diagnostics -> {diag_path}")

    ranking_lines = []
    for query_name, ranked in results.items():
        ranking_lines.append(query_name)
        for item in ranked:
            ranking_lines.append(f"  {item['rank']:2d}. {item['sku']:<8}  {item['score']:.3f}")
        ranking_lines.append("")
    ranking_txt = output_dir / "full_rankings.txt"
    ranking_txt.write_text("\n".join(ranking_lines), encoding="utf-8")
    print(f"Saved readable rankings -> {ranking_txt}")
    return payload
