from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .config import OUTPUT_DIR, QUERY_DIR, SKU_DIR
from .floor_roi import extract_query_floor_patches
from .io_utils import bgr_to_pil, load_bgr


PAD = 28
GAP = 12
TILE = 184
META_H = 40
BAR_H = 5
HEADER_H = 62
QUERY_H = 268
COLS_DEFAULT = 5
PATCH_H = 86
DIVIDER_H = 38
EDGE = (146, 64, 58)
TOP_K_ALL = 0

BG = (244, 240, 234)
CARD = (255, 255, 255)
INK = (28, 25, 23)
MUTED = (120, 113, 108)
LINE = (214, 211, 206)
ACCENT = (180, 83, 9)
BAR_HI = (180, 130, 70)
BAR_LO = (214, 211, 206)


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    names = []
    if bold:
        names.extend(
            (
                r"C:\Windows\Fonts\segoeuib.ttf",
                r"C:\Windows\Fonts\arialbd.ttf",
                r"C:\Windows\Fonts\calibrib.ttf",
            )
        )
    names.extend(
        (
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\calibri.ttf",
            "segoeui.ttf",
            "arial.ttf",
            "DejaVuSans.ttf",
        )
    )
    for candidate in names:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _cover(image: Image.Image, width: int, height: int) -> Image.Image:
    
    image = image.convert("RGB")
    src_w, src_h = image.size
    scale = max(width / max(src_w, 1), height / max(src_h, 1))
    new_w = max(int(src_w * scale), width)
    new_h = max(int(src_h * scale), height)
    resized = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - width) // 2
    top = (new_h - height) // 2
    return resized.crop((left, top, left + width, top + height))


def _contain(image: Image.Image, width: int, height: int, fill=BG) -> Image.Image:
    image = image.convert("RGB")
    fitted = image.copy()
    fitted.thumbnail((width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), fill)
    canvas.paste(fitted, ((width - fitted.width) // 2, (height - fitted.height) // 2))
    return canvas


def _open_rgb(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


def _query_patches(query_path: Path) -> list[tuple[str, Image.Image]]:
    try:
        patches = extract_query_floor_patches(load_bgr(query_path))
    except (OSError, ValueError):
        return []
    return [(name, bgr_to_pil(patch)) for name, patch in patches]


def _edge_cutoff(scores: list[float]) -> int:
    
    n = len(scores)
    if n == 0:
        return 0
    top = max(scores[0], 1e-6)
    thresh = 0.42 * top
    min_keep = min(3, n)
    min_tail = min(4, max(n - min_keep, 0))
    cut = n
    for index, score in enumerate(scores):
        if index >= min_keep and score < thresh:
            cut = index
            break
    if n - cut < min_tail:
        cut = max(min_keep, n - min_tail)
    return cut


def _grid_cols(n: int) -> int:
    if n <= 4:
        return max(n, 1)
    if n <= 12:
        return min(n, 4)
    return COLS_DEFAULT


def _lerp(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = min(max(t, 0.0), 1.0)
    return tuple(int(round(a[i] + (b[i] - a[i]) * t)) for i in range(3))


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> int:
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0]


def _draw_card(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    *,
    xy: tuple[int, int],
    tile: Image.Image,
    title: str,
    subtitle: str,
    score_t: float,
    badge: str | None,
    badge_fill: tuple[int, int, int],
    fonts: dict[str, ImageFont.ImageFont],
    outline: tuple[int, int, int] = LINE,
    outline_w: int = 1,
) -> None:
    x, y = xy
    card_h = TILE + META_H
    draw.rounded_rectangle(
        [x, y, x + TILE, y + card_h],
        radius=10,
        fill=CARD,
        outline=outline,
        width=outline_w,
    )
    canvas.paste(tile, (x, y))
    if badge:
        bw = max(_text_width(draw, badge, fonts["badge"]) + 12, 28)
        draw.rounded_rectangle([x + 8, y + 8, x + 8 + bw, y + 28], radius=6, fill=badge_fill)
        draw.text((x + 14, y + 10), badge, fill=(255, 255, 255), font=fonts["badge"])

    draw.text((x + 8, y + TILE + 5), title, fill=INK, font=fonts["label"])
    sw = _text_width(draw, subtitle, fonts["small"])
    draw.text((x + TILE - 8 - sw, y + TILE + 6), subtitle, fill=MUTED, font=fonts["small"])

    bar_x0 = x + 8
    bar_x1 = x + TILE - 8
    bar_y0 = y + TILE + META_H - BAR_H - 7
    bar_y1 = bar_y0 + BAR_H
    draw.rounded_rectangle([bar_x0, bar_y0, bar_x1, bar_y1], radius=3, fill=BAR_LO)
    fill_w = int((bar_x1 - bar_x0) * min(max(score_t, 0.0), 1.0))
    if fill_w > 2:
        draw.rounded_rectangle(
            [bar_x0, bar_y0, bar_x0 + fill_w, bar_y1],
            radius=3,
            fill=_lerp(BAR_LO, BAR_HI, 0.35 + 0.65 * score_t),
        )


def visualize(
    results_path: Path | None = None,
    *,
    query_dir: Path | None = None,
    sku_dir: Path | None = None,
    output_dir: Path | None = None,
    top_k: int = TOP_K_ALL,
) -> None:
    """
    One board per query: room + floor crop, then every ranked product
    left→right, top→bottom from most similar to least similar.

    top_k <= 0 means the full catalog (not a top-5 strip).
    """
    results_path = results_path or (OUTPUT_DIR / "ranked_results.json")
    payload = json.loads(results_path.read_text(encoding="utf-8"))
    results = payload["results"]
    query_dir = Path(query_dir or payload.get("query_dir") or QUERY_DIR)
    sku_dir = Path(sku_dir or payload.get("sku_dir") or SKU_DIR)
    output_dir = Path(output_dir or payload.get("output_dir") or OUTPUT_DIR)

    out_dir = output_dir / "visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)
    fonts = {
        "title": _font(22, bold=True),
        "sub": _font(14),
        "label": _font(13, bold=True),
        "small": _font(12),
        "badge": _font(12, bold=True),
        "caption": _font(13),
    }

    for query_name, ranked in results.items():
        n_show = len(ranked) if top_k is None or int(top_k) <= 0 else min(int(top_k), len(ranked))
        items = ranked[:n_show]
        n = len(items)
        cols = _grid_cols(n)
        rows = max((n + cols - 1) // cols, 1)
        scores = [float(item["score"]) for item in items]
        score_max = max(scores) if scores else 1.0
        score_min = min(scores) if scores else 0.0
        span = max(score_max - score_min, 1e-6)
        cut = _edge_cutoff(scores)
        family_n = cut
        tail_n = n - cut
        family_rows = max((family_n + cols - 1) // cols, 0) if family_n else 0
        tail_rows = max((tail_n + cols - 1) // cols, 0) if tail_n else 0
        divider = DIVIDER_H if tail_n else 0

        grid_w = cols * TILE + (cols - 1) * GAP
        floor_size = QUERY_H
        room_w = max(grid_w - GAP - floor_size, 360)
        query_w = max(grid_w, room_w + GAP + floor_size)
        width = PAD * 2 + query_w
        caption_h = 22
        patch_block = PATCH_H + 36
        grid_y = PAD + HEADER_H + QUERY_H + caption_h + 14 + patch_block
        stride = TILE + META_H + GAP
        height = (
            grid_y
            + family_rows * stride
            + divider
            + tail_rows * stride
            - (GAP if (family_rows + tail_rows) else 0)
            + PAD
            + 28
        )

        canvas = Image.new("RGB", (width, height), BG)
        draw = ImageDraw.Draw(canvas)

        draw.text((PAD, PAD), "Floor similarity ranking", fill=INK, font=fonts["title"])
        draw.text(
            (PAD, PAD + 30),
            f"{query_name}   ·   {n} products   ·   most similar  →  least similar",
            fill=MUTED,
            font=fonts["sub"],
        )

        query_path = query_dir / query_name
        patches = _query_patches(query_path)
        room = _contain(_open_rgb(query_path), room_w, QUERY_H, fill=(232, 228, 222))
        floor = patches[0][1] if patches else None
        floor_tile = (
            _cover(floor, floor_size, floor_size)
            if floor is not None
            else Image.new("RGB", (floor_size, floor_size), LINE)
        )

        room_x, room_y = PAD, PAD + HEADER_H
        draw.rounded_rectangle(
            [room_x - 2, room_y - 2, room_x + room_w + 2, room_y + QUERY_H + 2],
            radius=10,
            fill=CARD,
            outline=LINE,
        )
        canvas.paste(room, (room_x, room_y))
        draw.text((room_x, room_y + QUERY_H + 6), "Query room", fill=MUTED, font=fonts["small"])

        floor_x = room_x + room_w + GAP
        draw.rounded_rectangle(
            [floor_x - 2, room_y - 2, floor_x + floor_size + 2, room_y + QUERY_H + 2],
            radius=10,
            fill=CARD,
            outline=ACCENT,
            width=2,
        )
        canvas.paste(floor_tile, (floor_x, room_y))
        draw.text(
            (floor_x, room_y + QUERY_H + 6),
            "Floor crop used for matching",
            fill=ACCENT,
            font=fonts["small"],
        )

        patch_y = room_y + QUERY_H + caption_h + 8
        draw.text((PAD, patch_y - 2), "All floor patches (glare / furniture crops stay in the list)", fill=MUTED, font=fonts["small"])
        if patches:
            patch_w = max((grid_w - GAP * (len(patches) - 1)) // len(patches), 72)
            for p_idx, (pname, pimg) in enumerate(patches):
                px = PAD + p_idx * (patch_w + GAP)
                canvas.paste(_cover(pimg, patch_w, PATCH_H - 16), (px, patch_y + 16))
                draw.text((px, patch_y + PATCH_H + 2), pname, fill=MUTED, font=fonts["small"])

        def _xy(index: int) -> tuple[int, int]:
            if index < family_n:
                col = index % cols
                row = index // cols
                y_off = 0
            else:
                local = index - family_n
                col = local % cols
                row = local // cols
                y_off = family_rows * stride + divider
            return PAD + col * (TILE + GAP), grid_y + y_off + row * stride

        if family_n:
            draw.text((PAD, grid_y - 20), "Closer matches in this catalog", fill=INK, font=fonts["caption"])
        if tail_n:
            label_y = grid_y + family_rows * stride - GAP + 8
            draw.text(
                (PAD, label_y),
                "Remaining catalog — edge cases (wrong stain, mix, or tone still listed)",
                fill=EDGE,
                font=fonts["caption"],
            )

        for idx, item in enumerate(items):
            x, y = _xy(idx)
            sku_path = sku_dir / item["sku"]
            tile = _cover(_open_rgb(sku_path), TILE, TILE) if sku_path.exists() else Image.new("RGB", (TILE, TILE), LINE)
            score = float(item["score"])
            t = (score - score_min) / span
            rank = int(item["rank"])
            is_edge = idx >= family_n
            _draw_card(
                canvas,
                draw,
                xy=(x, y),
                tile=tile,
                title=f"#{rank}  {item['sku']}",
                subtitle=f"{score:.3f}",
                score_t=t,
                badge=f"{rank}",
                badge_fill=ACCENT if rank == 1 else (EDGE if is_edge else (68, 64, 60)),
                fonts=fonts,
                outline=EDGE if is_edge else LINE,
                outline_w=2 if is_edge else 1,
            )

        draw.text(
            (PAD, height - PAD - 8),
            "Ranked by floor color, texture, pattern, and CLIP material feel — not whole-room look. Edge cases stay in the full catalog.",
            fill=MUTED,
            font=fonts["small"],
        )

        stem = Path(query_name).stem
        out_path = out_dir / f"{stem}_results.jpg"
        canvas.save(out_path, quality=93, subsampling=0, optimize=True)
        print(f"Saved {out_path}")
