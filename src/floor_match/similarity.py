from __future__ import annotations

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .config import (
    CLIP_COLOR_GATE_COLOR,
    CLIP_COLOR_GATE_FLOOR,
    CLIP_MISMATCH_RANK_FULL,
    CLIP_MISMATCH_RANK_START,
    CLIP_MISMATCH_STRENGTH,
    LIGHTNESS_BLEND_FLOOR,
    LIGHTNESS_BLEND_GAIN,
    LIGHTNESS_GATE_MAX_L,
    LIGHTNESS_SCALE,
    MIX_CLIP_DOWN,
    MIX_EXTRA_TO_COLOR,
    MIX_EXTRA_TO_PATTERN,
    MIX_SPREAD_LO,
    MIX_SPREAD_SPAN,
    MIX_TEXTURE_DOWN,
    UNIFORM_CLIP_REJECT_BELOW,
    UNIFORM_CLIP_REJECT_STRENGTH,
    UNIFORM_MIX_MAX,
    WARMTH_BLEND_FLOOR,
    WARMTH_BLEND_GAIN,
    WARMTH_COOL_SCALE,
    WARMTH_WARM_SCALE,
)


def cosine_scores(query: np.ndarray, gallery: np.ndarray) -> np.ndarray:
    return cosine_similarity(query.reshape(1, -1), gallery)[0].astype(np.float32)


def scores_to_ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(scores)[::-1]
    ranks = np.empty(len(scores), dtype=np.float32)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float32)
    return ranks


def minmax_normalize(scores: np.ndarray) -> np.ndarray:
    
    scores = np.asarray(scores, dtype=np.float32)
    lo = float(np.min(scores))
    hi = float(np.max(scores))
    if hi - lo < 1e-8:
        return np.full_like(scores, 0.5, dtype=np.float32)
    return ((scores - lo) / (hi - lo)).astype(np.float32)


def plank_mix(l_spread: float) -> float:
    
    span = max(float(MIX_SPREAD_SPAN), 1e-8)
    return float(np.clip((float(l_spread) - float(MIX_SPREAD_LO)) / span, 0.0, 1.0))


def mix_adjusted_weights(base: dict[str, float], l_spread: float) -> tuple[dict[str, float], float]:
   
    mix = plank_mix(l_spread)
    weights = dict(base)
    if mix <= 0:
        return weights, mix
    clip_w = base.get("clip", 0.0) * (1.0 - MIX_CLIP_DOWN * mix)
    tex_w = base.get("texture", 0.0) * (1.0 - MIX_TEXTURE_DOWN * mix)
    extra = (base.get("clip", 0.0) - clip_w) + (base.get("texture", 0.0) - tex_w)
    weights["clip"] = clip_w
    weights["texture"] = tex_w
    weights["color"] = base.get("color", 0.0) + MIX_EXTRA_TO_COLOR * extra
    weights["pattern"] = base.get("pattern", 0.0) + MIX_EXTRA_TO_PATTERN * extra
    return weights, mix


def clip_mismatch_penalty(
    clip_ranks: np.ndarray,
    catalog_size: int,
    *,
    start_frac: float = CLIP_MISMATCH_RANK_START,
    full_frac: float = CLIP_MISMATCH_RANK_FULL,
) -> np.ndarray:
   
    n = max(int(catalog_size), 1)
    start = float(start_frac) * n
    full = float(full_frac) * n
    span = max(full - start, 1e-6)
    return np.clip((clip_ranks.astype(np.float32) - start) / span, 0.0, 1.0)


def apply_uniform_floor_priors(
    fused: np.ndarray,
    *,
    mix: float,
    query_color: dict,
    sku_colors: list[dict],
    clip_scores: np.ndarray,
) -> np.ndarray:

    if mix >= UNIFORM_MIX_MAX:
        return fused.astype(np.float32)

    q_b = float(query_color["median_ab"][1])
    q_l = float(query_color["median_l"])
    n = len(sku_colors)
    warmth = np.empty(n, dtype=np.float32)
    lightness = np.empty(n, dtype=np.float32)
    for i, sku in enumerate(sku_colors):
        delta_b = float(sku["median_ab"][1]) - q_b
        if delta_b < 0:
            warmth[i] = 1.0 - min(-delta_b / WARMTH_COOL_SCALE, 1.0)
        else:
            warmth[i] = 1.0 - min(delta_b / WARMTH_WARM_SCALE, 1.0)
        lightness[i] = 1.0 - min(abs(q_l - float(sku["median_l"])) / LIGHTNESS_SCALE, 1.0)

    fused = (fused * (WARMTH_BLEND_FLOOR + WARMTH_BLEND_GAIN * warmth)).astype(np.float32)
    if q_l < LIGHTNESS_GATE_MAX_L:
        fused = (fused * (LIGHTNESS_BLEND_FLOOR + LIGHTNESS_BLEND_GAIN * lightness)).astype(np.float32)

    rank_pen = clip_mismatch_penalty(scores_to_ranks(clip_scores), n)
    fused = (fused * (1.0 - CLIP_MISMATCH_STRENGTH * rank_pen)).astype(np.float32)
    return fused


def fusion_formula_text(weights: dict[str, float]) -> str:
    parts = [f"{weight:.2f}*{name}" for name, weight in weights.items() if weight > 0]
    body = " + ".join(parts) if parts else "0"
    return (
        f"final = {body}; "
        f"clip_g = clip_n*({CLIP_COLOR_GATE_FLOOR}+{CLIP_COLOR_GATE_COLOR}*color_n); "
        "weights mix-adjusted from measured L-spread; "
        "uniform floors apply tone prior + catalog-relative CLIP penalty"
    )


def fuse_weighted(
    score_map: dict[str, np.ndarray],
    weights: dict[str, float],
    *,
    clip_color_floor: bool = False,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:

    fused = None
    normalized: dict[str, np.ndarray] = {}
    contributions: dict[str, np.ndarray] = {}
    for name, weight in weights.items():
        if weight <= 0 or name not in score_map:
            continue
        normalized[name] = minmax_normalize(score_map[name])

    if "clip" in normalized and "color" in normalized:
        clip_n = normalized["clip"]
        color_n = normalized["color"]
        if weights.get("clip", 0) > 0:
            normalized["clip"] = (
                clip_n * (CLIP_COLOR_GATE_FLOOR + CLIP_COLOR_GATE_COLOR * color_n)
            ).astype(np.float32)
        if clip_color_floor and weights.get("color", 0) > 0:
            reject = np.clip(
                (UNIFORM_CLIP_REJECT_BELOW - clip_n) / max(UNIFORM_CLIP_REJECT_BELOW, 1e-8),
                0.0,
                1.0,
            )
            normalized["color"] = (
                color_n * (1.0 - UNIFORM_CLIP_REJECT_STRENGTH * reject)
            ).astype(np.float32)

    for name, weight in weights.items():
        if weight <= 0 or name not in normalized:
            continue
        part = (weight * normalized[name]).astype(np.float32)
        contributions[name] = part
        fused = part if fused is None else fused + part

    if fused is None:
        raise ValueError("No usable score channels for fusion.")
    return fused.astype(np.float32), normalized, contributions


def rank_indices(scores: np.ndarray) -> np.ndarray:
    return np.argsort(scores)[::-1]
