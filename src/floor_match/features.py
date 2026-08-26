from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image
from skimage.feature import local_binary_pattern
from transformers import CLIPModel, CLIPProcessor

from .config import CLIP_MODEL_NAME, MATERIAL_VARIANCE_MIN, MIX_SPREAD_LO, MIX_SPREAD_SPAN
from .io_utils import bgr_to_pil, pad_to_square


class ClipEmbedder:
    def __init__(self, model_name: str = CLIP_MODEL_NAME, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def embed_pil(self, images: list[Image.Image]) -> np.ndarray:
        inputs = self.processor(images=images, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        vision = self.model.vision_model(pixel_values=inputs["pixel_values"])
        embeddings = self.model.visual_projection(vision.pooler_output)
        embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        return embeddings.cpu().numpy().astype(np.float32)

    def embed_bgr(self, image_bgr: np.ndarray) -> np.ndarray:
        """Pad to square first so wide floor strips are not CLIP center-cropped away."""
        return self.embed_pil([bgr_to_pil(pad_to_square(image_bgr))])[0]


def _l1_normalize(vector: np.ndarray) -> np.ndarray:
    vector = vector.astype(np.float32).ravel()
    total = float(vector.sum())
    if total > 0:
        vector = vector / total
    return vector


def _hist_intersection(left: np.ndarray, right: np.ndarray) -> float:
    left = _l1_normalize(left)
    right = _l1_normalize(right)
    return float(np.minimum(left, right).sum())


def floor_pixel_mask(image_bgr: np.ndarray) -> np.ndarray:
    """
    Keep flooring-like pixels: drop crushed blacks, blown highlights/walls,
    and saturated greens (plants). Applied to floor crops, not whole rooms.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    value = hsv[:, :, 2]
    green = (hue > 35) & (hue < 85) & (sat > 70)
    wall_or_glare = (value > 242) & (sat < 18)
    return (value > 28) & (value < 248) & ~green & ~wall_or_glare


def _smooth_hist(hist: np.ndarray) -> np.ndarray:
    
    hist = hist.astype(np.float32)
    if hist.ndim == 2:
        hist = cv2.GaussianBlur(hist, (3, 3), 0.6)
    return hist


def extract_color_bundle(image_bgr: np.ndarray) -> dict[str, np.ndarray | int | float]:

    resized = cv2.resize(image_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    mask_bool = floor_pixel_mask(resized)
    if int(mask_bool.sum()) < 64:
        mask_bool = np.ones(mask_bool.shape, dtype=bool)
    mask = mask_bool.astype(np.uint8) * 255
    pixels = lab[mask_bool]
    sat = hsv[:, :, 1][mask_bool].astype(np.float32)
    value = hsv[:, :, 2][mask_bool].astype(np.float32)
    if len(pixels) == 0:
        pixels = lab.reshape(-1, 3)
        sat = hsv[:, :, 1].reshape(-1).astype(np.float32)
        value = hsv[:, :, 2].reshape(-1).astype(np.float32)

    ab_hist = _smooth_hist(cv2.calcHist([lab], [1, 2], mask, [8, 8], [0, 256, 0, 256]))
    hs_hist = _smooth_hist(cv2.calcHist([hsv], [0, 1], mask, [12, 8], [0, 180, 0, 256]))

    lightness = pixels[:, 0].astype(np.float32)
    l_spread = float(np.percentile(lightness, 85) - np.percentile(lightness, 15)) / 255.0
    # Drop blown highlights for a body lightness (studio SKU vs window wash).
    lo_l, hi_l = np.percentile(lightness, [10.0, 75.0])
    body = (lightness >= lo_l) & (lightness <= hi_l) & (value < 242)
    if int(body.sum()) < 32:
        body = np.ones(len(lightness), dtype=bool)
    median_l = float(np.median(lightness[body])) / 255.0
    l_rel = lightness - float(np.median(lightness))
    l_shape, _ = np.histogram(l_rel, bins=10, range=(-70.0, 70.0))

    sat_cut = float(np.percentile(sat[body], 40.0))
    # Darker half of the body = wood stain, not lamp/window wash.
    mid_l = float(np.median(lightness[body]))
    stain = body & (sat >= sat_cut) & (lightness <= mid_l + 8.0)
    if int(stain.sum()) < 16:
        stain = body & (sat >= sat_cut)
    if int(stain.sum()) < 16:
        stain = body
    median_ab = (np.median(pixels[stain, 1:], axis=0).astype(np.float32) / 255.0)
    p20 = np.percentile(pixels[body, 1:], 20, axis=0).astype(np.float32) / 255.0
    p80 = np.percentile(pixels[body, 1:], 80, axis=0).astype(np.float32) / 255.0
    chroma_spread = (p80 - p20).astype(np.float32)

    return {
        "ab_hist": _l1_normalize(ab_hist),
        "hs_hist": _l1_normalize(hs_hist),
        "l_shape": _l1_normalize(l_shape.astype(np.float32)),
        "median_ab": median_ab,
        "median_l": median_l,
        "l_spread": l_spread,
        "chroma_spread": chroma_spread,
        "n_pixels": int(mask_bool.sum()),
    }


def pool_color_bundles(bundles: list[dict]) -> dict:
    
    weights = np.array(
        [max(float(bundle["n_pixels"]), 1.0) for bundle in bundles],
        dtype=np.float32,
    )
    weights = weights / weights.sum()
    pooled = {
        "ab_hist": sum(weight * bundle["ab_hist"] for weight, bundle in zip(weights, bundles)),
        "hs_hist": sum(weight * bundle["hs_hist"] for weight, bundle in zip(weights, bundles)),
        "l_shape": sum(weight * bundle["l_shape"] for weight, bundle in zip(weights, bundles)),
        "median_ab": sum(weight * bundle["median_ab"] for weight, bundle in zip(weights, bundles)),
        "median_l": sum(weight * float(bundle["median_l"]) for weight, bundle in zip(weights, bundles)),
        "chroma_spread": sum(
            weight * bundle["chroma_spread"] for weight, bundle in zip(weights, bundles)
        ),
        "n_pixels": int(sum(bundle["n_pixels"] for bundle in bundles)),
    }
    pooled["ab_hist"] = _l1_normalize(pooled["ab_hist"])
    pooled["hs_hist"] = _l1_normalize(pooled["hs_hist"])
    pooled["l_shape"] = _l1_normalize(pooled["l_shape"])
    pooled["median_ab"] = np.asarray(pooled["median_ab"], dtype=np.float32)
    pooled["chroma_spread"] = np.asarray(pooled["chroma_spread"], dtype=np.float32)
    pooled["median_l"] = float(pooled["median_l"])
    pooled["l_spread"] = _robust_l_spread(bundles)
    return pooled


def _mix_from_spread(l_spread: float) -> float:
    span = max(float(MIX_SPREAD_SPAN), 1e-8)
    return float(np.clip((float(l_spread) - float(MIX_SPREAD_LO)) / span, 0.0, 1.0))


def _robust_l_spread(bundles: list[dict]) -> float:
  
    spreads = np.array([float(bundle["l_spread"]) for bundle in bundles], dtype=np.float32)
    if spreads.size == 0:
        return 0.0
    mixes = np.array([_mix_from_spread(value) for value in spreads], dtype=np.float32)
    consensus = spreads[mixes >= 0.15]
    if consensus.size >= 2:
        return float(np.median(consensus))
    return float(np.median(spreads))


def _hist_correlation(left: np.ndarray, right: np.ndarray) -> float:
    corr = float(
        cv2.compareHist(
            _l1_normalize(left).astype(np.float32),
            _l1_normalize(right).astype(np.float32),
            cv2.HISTCMP_CORREL,
        )
    )
    return float(np.clip((corr + 1.0) * 0.5, 0.0, 1.0))


def color_similarity(query_bundle: dict, sku_bundle: dict) -> float:
   
    q_ab = np.asarray(query_bundle["median_ab"], dtype=np.float32)
    s_ab = np.asarray(sku_bundle["median_ab"], dtype=np.float32)
    q_spread = float(query_bundle["l_spread"])
    mix = float(np.clip((q_spread - MIX_SPREAD_LO) / max(MIX_SPREAD_SPAN, 1e-8), 0.0, 1.0))
    median_dist = float(np.linalg.norm(q_ab - s_ab))
    median_sim = 1.0 - float(np.clip(median_dist / 0.40, 0.0, 1.0))
    b_scale = 0.040 + 0.020 * mix
    b_sim = 1.0 - float(np.clip(abs(float(q_ab[1]) - float(s_ab[1])) / b_scale, 0.0, 1.0))
    ab = _hist_correlation(query_bundle["ab_hist"], sku_bundle["ab_hist"])
    hs = _hist_correlation(query_bundle["hs_hist"], sku_bundle["hs_hist"])
    l_shape = _hist_intersection(query_bundle["l_shape"], sku_bundle["l_shape"])
    l_scale = 0.15 + 0.13 * mix
    l_sim = 1.0 - float(
        np.clip(abs(float(query_bundle["median_l"]) - float(sku_bundle["median_l"])) / l_scale, 0.0, 1.0)
    )
    var_sim = 1.0 - float(
        np.clip(abs(float(query_bundle["l_spread"]) - float(sku_bundle["l_spread"])) / 0.18, 0.0, 1.0)
    )
    var_term = var_sim * (0.15 + 0.85 * max(median_sim, mix))
    spread_q = float(np.linalg.norm(query_bundle["chroma_spread"]))
    spread_s = float(np.linalg.norm(sku_bundle["chroma_spread"]))
    spread = 1.0 - abs(spread_q - spread_s) / max(spread_q, spread_s, 1e-6)
    return float(
        (0.18 - 0.02 * mix) * median_sim
        + (0.20 - 0.04 * mix) * b_sim
        + (0.28 - 0.16 * mix) * l_sim
        + 0.10 * ab
        + 0.08 * hs
        + 0.06 * l_shape
        + (0.06 + 0.26 * mix) * var_term
        + 0.04 * spread
    )


def _lbp_hist(gray: np.ndarray, radius: int, mask: np.ndarray | None = None) -> np.ndarray:
    n_points = 8 * radius
    lbp = local_binary_pattern(gray, n_points, radius, method="uniform")
    n_bins = n_points + 2
    if mask is not None:
        values = lbp[mask.astype(bool)]
        if values.size == 0:
            values = lbp.ravel()
    else:
        values = lbp.ravel()
    hist, _ = np.histogram(values, bins=n_bins, range=(0, n_bins))
    return _l1_normalize(hist.astype(np.float32))


def extract_texture_features(image_bgr: np.ndarray) -> np.ndarray:
   
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(
        floor_pixel_mask(image_bgr).astype(np.uint8),
        (256, 256),
        interpolation=cv2.INTER_NEAREST,
    ).astype(bool)
    if int(mask.sum()) < 64:
        mask = None
    return _lbp_hist(gray, 2, mask)


def pool_texture_hists(hists: list[np.ndarray]) -> np.ndarray:
    pooled = np.mean(np.stack(hists, axis=0), axis=0).astype(np.float32)
    return _l1_normalize(pooled)


def texture_similarity(query_hist: np.ndarray, sku_hist: np.ndarray) -> float:
    return _hist_intersection(query_hist, sku_hist)


def _pattern_from_image(image_bgr: np.ndarray) -> dict[str, np.ndarray]:
    resized = cv2.resize(image_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    mask_bool = floor_pixel_mask(resized)
    if int(mask_bool.sum()) < 64:
        mask_bool = np.ones(gray.shape, dtype=bool)
    masked_gray = gray.copy()
    masked_gray[~mask_bool] = int(np.median(gray[mask_bool]))

    edges_strong = cv2.Canny(masked_gray, 100, 200)
    edges_weak = cv2.Canny(masked_gray, 50, 150)
    n_floor = max(int(mask_bool.sum()), 1)
    edge_density = float(edges_strong[mask_bool].sum()) / (n_floor * 255.0)
    edge_density_weak = float(edges_weak[mask_bool].sum()) / (n_floor * 255.0)

    sobel_x = cv2.Sobel(masked_gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(masked_gray, cv2.CV_64F, 0, 1, ksize=3)
    horizontal_strength = float(np.abs(sobel_x)[mask_bool].mean())
    vertical_strength = float(np.abs(sobel_y)[mask_bool].mean())
    total_direction = horizontal_strength + vertical_strength + 1e-6
    h_ratio = horizontal_strength / total_direction
    v_ratio = vertical_strength / total_direction
    anisotropy = abs(h_ratio - v_ratio)

    grad_x = cv2.Scharr(masked_gray, cv2.CV_64F, 1, 0)
    grad_y = cv2.Scharr(masked_gray, cv2.CV_64F, 0, 1)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)
    regularity = 1.0 / (float(grad_mag[mask_bool].std()) + 1e-6)

    kernel_small = np.ones((3, 3), np.float32) / 9
    kernel_large = np.ones((7, 7), np.float32) / 49
    local_mean_small = cv2.filter2D(masked_gray, -1, kernel_small)
    local_var_small = cv2.filter2D((masked_gray - local_mean_small) ** 2, -1, kernel_small)
    local_mean_large = cv2.filter2D(masked_gray, -1, kernel_large)
    local_var_large = cv2.filter2D((masked_gray - local_mean_large) ** 2, -1, kernel_large)
    grain_complexity_small = float(local_var_small[mask_bool].mean())
    grain_complexity_large = float(local_var_large[mask_bool].mean())

    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    color_variation = float(
        (
            hsv[:, :, 0][mask_bool].std()
            + hsv[:, :, 1][mask_bool].std()
            + hsv[:, :, 2][mask_bool].std()
        )
        / 3.0
    )

    return {
        "edge_density": np.array([edge_density], dtype=np.float32),
        "edge_density_weak": np.array([edge_density_weak], dtype=np.float32),
        "horizontal_strength": np.array([horizontal_strength], dtype=np.float32),
        "vertical_strength": np.array([vertical_strength], dtype=np.float32),
        "h_ratio": np.array([h_ratio], dtype=np.float32),
        "v_ratio": np.array([v_ratio], dtype=np.float32),
        "anisotropy": np.array([anisotropy], dtype=np.float32),
        "regularity": np.array([regularity], dtype=np.float32),
        "grain_complexity_small": np.array([grain_complexity_small], dtype=np.float32),
        "grain_complexity_large": np.array([grain_complexity_large], dtype=np.float32),
        "color_variation": np.array([color_variation], dtype=np.float32),
    }


def extract_pattern_features(image_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """
    Same plank/grain pattern family as before, with:
    - floor-pixel mask so background/furniture edges do not dominate
    - orientation-invariant direction (query perspective vs product top-down)
    """
    return _pattern_from_image(image_bgr)


def _relative_sim(query_value: float, sku_value: float) -> float:
    return 1.0 - abs(query_value - sku_value) / max(abs(query_value), abs(sku_value), 1e-6)


def _pattern_view_similarity(query_pattern: dict[str, np.ndarray], sku_pattern: dict[str, np.ndarray]) -> float:
    edge_sim = _relative_sim(float(query_pattern["edge_density"][0]), float(sku_pattern["edge_density"][0]))
    edge_sim_weak = _relative_sim(
        float(query_pattern["edge_density_weak"][0]),
        float(sku_pattern["edge_density_weak"][0]),
    )
    h_q, v_q = float(query_pattern["h_ratio"][0]), float(query_pattern["v_ratio"][0])
    h_s, v_s = float(sku_pattern["h_ratio"][0]), float(sku_pattern["v_ratio"][0])
    aligned = 1.0 - 0.5 * (abs(h_q - h_s) + abs(v_q - v_s))
    swapped = 1.0 - 0.5 * (abs(h_q - v_s) + abs(v_q - h_s))
    direction_sim = max(aligned, swapped)
    aniso_sim = _relative_sim(float(query_pattern["anisotropy"][0]), float(sku_pattern["anisotropy"][0]))
    direction_sim = 0.7 * direction_sim + 0.3 * aniso_sim

    reg_sim = _relative_sim(float(query_pattern["regularity"][0]), float(sku_pattern["regularity"][0]))
    grain_sim_small = _relative_sim(
        float(query_pattern["grain_complexity_small"][0]),
        float(sku_pattern["grain_complexity_small"][0]),
    )
    grain_sim_large = _relative_sim(
        float(query_pattern["grain_complexity_large"][0]),
        float(sku_pattern["grain_complexity_large"][0]),
    )
    grain_sim = 0.5 * (grain_sim_small + grain_sim_large)
    color_var_sim = _relative_sim(
        float(query_pattern["color_variation"][0]),
        float(sku_pattern["color_variation"][0]),
    )
    return float(
        0.20 * edge_sim
        + 0.10 * edge_sim_weak
        + 0.22 * direction_sim
        + 0.13 * reg_sim
        + 0.18 * grain_sim
        + 0.17 * color_var_sim
    )


def pattern_similarity(query_pattern: dict, sku_pattern: dict) -> float:
    """Original weighted pattern recipe, with orientation-invariant direction."""
    if "base" in query_pattern:
        query_pattern = query_pattern["base"]
    if "base" in sku_pattern:
        sku_pattern = sku_pattern["base"]
    return _pattern_view_similarity(query_pattern, sku_pattern)


def extract_material_features(image_bgr: np.ndarray, embedder: ClipEmbedder | None = None) -> dict:
    """
    Visual finish cues (gloss, roughness, micro-contrast, dark-pore ratio).

    CLIP text prompts previously produced ~1.0 cosine for every product, so
    they are not used. This descriptor is diagnostic; fusion may deactivate it.
    """
    del embedder
    resized = cv2.resize(image_bgr, (256, 256), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
    mask = floor_pixel_mask(resized)
    if int(mask.sum()) < 64:
        mask = np.ones(gray.shape, dtype=bool)

    value = hsv[:, :, 2][mask].astype(np.float32)
    sat = hsv[:, :, 1][mask].astype(np.float32)
    pixels = gray[mask]
    gloss = float(((value > np.percentile(value, 90)) & (sat < 40)).mean()) if value.size else 0.0
    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    roughness = float(lap[mask].var() / (pixels.var() + 1e-6)) if pixels.size else 0.0
    blur = cv2.GaussianBlur(gray, (0, 0), 2.0)
    micro = float((gray - blur)[mask].std() / (pixels.std() + 1e-6)) if pixels.size else 0.0
    dark = float((pixels < np.percentile(pixels, 15)).mean()) if pixels.size else 0.0

    raw = {
        "gloss": gloss,
        "roughness": roughness,
        "micro_contrast": micro,
        "dark_pore_ratio": dark,
    }
    vector = np.array(
        [gloss, np.tanh(roughness / 4.0), np.tanh(micro), dark],
        dtype=np.float32,
    )
    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector = vector / norm
    return {"material_vector": vector, "raw_scores": raw}


def material_similarity(query_material: dict, sku_material: dict) -> float:
    query_vec = query_material["material_vector"]
    sku_vec = sku_material["material_vector"]
    denom = float(np.linalg.norm(query_vec) * np.linalg.norm(sku_vec) + 1e-6)
    return float(np.dot(query_vec, sku_vec) / denom)


def material_vectors_are_constant(materials: list[dict], min_std: float | None = None) -> bool:
    if not materials:
        return True
    threshold = MATERIAL_VARIANCE_MIN if min_std is None else min_std
    vectors = np.stack([item["material_vector"] for item in materials], axis=0)
    return float(vectors.std(axis=0).mean()) < threshold
