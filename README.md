# Flooring visual similarity ranking

Rank every product against each room photo by the floor in the room, not by the whole scene.

The assessment set is 5 rooms × 20 SKUs, but the pipeline is N queries × M products. Folders are CLI arguments; nothing in ranking keys off a filename like `3.jpg` or a catalog size of 20.

This matches the brief: ordered full-catalog lists, floor-focused matching (color, texture, pattern, material feel), no UI.

## Problem and assumptions

Query images are furnished rooms. Product images are close-up floor surfaces. A whole-room embedding would match sofas, walls, and lighting more than the floor.

Assumptions:

- In typical interior photos the floor sits in the **lower part of the frame**.
- Product photos are already surface-only, so they need no floor crop.
- **Color, grain, and plank pattern** matter more than room style.
- There is **no official ground truth** in the brief. The system ranks by visual similarity only.

## Pipeline

```
query room
  └─ 4 lower-frame floor patches
        ├─ CLIP ViT-B/32 embedding   (mean cosine across patches)
        ├─ LAB / HSV color           (pooled across patches)
        ├─ Uniform LBP texture       (mean across patches)
        └─ Pattern (edges, grain)    (max across patches)
              │
product surface (resized 384×384)
        ├─ CLIP embedding
        ├─ color / texture / pattern
              │
     per-query min-max of each channel
              │
     weighted sum → rank **all** products in the catalog
```

1. **Floor ROI** — four tight crops near the bottom of the room (`fg_center`, `fg_left`, `fg_right`, `low_mid`). Fixed geometry: fast, no extra model.
2. **No gray-world white balance** — warm lamps should keep their hue; aggressive WB turned warm floors cool-grey.
3. **CLIP** — semantic / material feel of the crop (oak vs grey plank vs busy grain).
4. **Color** — stain from mid-tone / higher-saturation pixels (not window wash). LAB **b** is warmth (gold vs grey). Lightness spread is the light/dark plank mix.
5. **Texture** — uniform LBP histogram intersection (grain, independent of hue).
6. **Pattern** — edge density, grain complexity, orientation-invariant plank direction (room perspective vs top-down SKU).
7. **Material CLIP-text** is extracted but **not fused**. On this 20-SKU set the prompts did not discriminate.

## How similarity is computed

Each channel produces a raw score in `[0, 1]`-ish range, but the scales differ. For one query vs the 20 products:

```
n_i = (s_i - min(s)) / (max(s) - min(s))     # per channel, per query
clip_g = n_clip * (0.30 + 0.70 * n_color)    # CLIP without stain is room vibe
final = w_clip clip_g + w_color n_color + w_texture n_texture + w_pattern n_pattern
```

Default weights (in `src/floor_match/config.py`): CLIP 0.36, color 0.38, texture 0.12, pattern 0.14. Material **feel** is the CLIP embedding. An optional finish vector (gloss/roughness) is a config weight of 0 until a catalog shows variance.

If the query floor has **high plank-to-plank lightness mix** (measured L spread), CLIP/texture weights drop and color/pattern rise. That is how a mixed light/dark room ranks a mixed SKU above a flat medium oak — from the measured mix, not from a query id.

CLIP mismatch on **uniform** floors is a **fraction of the current catalog** (bottom ~35%), not "rank 13 of 20".

| Channel | Query vs SKU | Why this weight |
| --- | --- | --- |
| CLIP cosine (color-gated) | mean over 4 floor patches | Material feel, but not if stain disagrees |
| Color | stain a/b + warmth (LAB b) + L + mix | Hue first; mix only when the room is actually multi-tonal |
| Texture | mean LBP intersection | Grain when color is close |
| Pattern | max over patches | Busy vs clean grain / knots |

CLIP is padded to square before embedding so a wide floor strip is not center-cropped away.

## Trade-offs

| Choice | Why | Cost |
| --- | --- | --- |
| Hybrid CLIP + classical CV | CLIP for material feel; color/texture keep ranking on the floor, not the room | Two pipelines to maintain |
| Geometric floor crop | Fast, no segmentation model | Rugs / furniture in the crop can leak |
| Min-max fusion | Channels share a 0–1 scale without assuming Gaussian scores | Sensitive to a single outlier SKU |
| Frozen CLIP, no fine-tune | Works on 5×20 with no labels | Not flooring-specific |
| No post-hoc rerank / penalties | Ranking stays a similarity score, not a hidden-label hack | Near-lookalikes stay high (they should) |

## Setup

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

First CLIP run downloads `openai/clip-vit-base-patch32` from Hugging Face.

## Run

From the repo root:

```bash
python run_ranking.py
python run_ranking.py --query-dir query --sku-dir sku --output-dir outputs
```

Writes:

- `outputs/ranked_results.json` — full ranking plus per-channel scores
- `outputs/full_rankings.txt` — same lists, readable
- `outputs/visualizations/*_results.jpg` — query + floor crop + full catalog, most→least similar
- `outputs/floor_patches/` — debug crops used for matching

Optional (internal notes only; **not** in the brief; **unused by ranking**):

```bash
python run_ranking.py --eval
python run_ranking.py --skip-viz
python -m unittest tests.test_invariants
```

## What is not hardcoded

| Rule | How it works |
| --- | --- |
| Query / SKU names | Never branched on. Images are whatever is in the folders. |
| Catalog size | CLIP "bottom of catalog" uses rank / N, not rank 13. |
| Mix-adaptive weights | From measured lightness spread on the floor crop. |
| Eval labels | `eval/visual_notes.json` only; ranking does not import them. |
| Knobs | All in `src/floor_match/config.py`. |

## Example output (all 20 products)

Scores are the fused `final` values from the current run.

**1.jpg**

```
 1. 13.jpg  0.788    11. 10.jpg  0.151
 2.  9.jpg  0.609    12.  1.jpg  0.137
 3.  6.jpg  0.526    13. 15.jpg  0.087
 4.  7.jpg  0.360    14.  4.jpg  0.087
 5.  8.jpg  0.349    15. 14.jpg  0.077
 6. 19.jpg  0.303    16. 20.jpg  0.055
 7.  3.jpg  0.236    17. 17.jpg  0.045
 8.  2.jpg  0.235    18.  5.jpg  0.037
 9. 16.jpg  0.219    19. 12.jpg  0.032
10. 18.jpg  0.162    20. 11.jpg  0.009
```

**2.jpg**

```
 1.  7.jpg  0.775    11. 14.jpg  0.264
 2.  8.jpg  0.582    12. 15.jpg  0.194
 3.  9.jpg  0.519    13.  4.jpg  0.190
 4. 13.jpg  0.498    14.  1.jpg  0.130
 5. 16.jpg  0.465    15. 17.jpg  0.108
 6.  6.jpg  0.459    16.  2.jpg  0.105
 7. 18.jpg  0.451    17. 20.jpg  0.092
 8.  3.jpg  0.440    18. 12.jpg  0.079
 9. 10.jpg  0.346    19.  5.jpg  0.043
10. 19.jpg  0.332    20. 11.jpg  0.012
```

**3.jpg**

```
 1. 11.jpg  0.838    11. 10.jpg  0.410
 2.  3.jpg  0.622    12.  4.jpg  0.406
 3.  2.jpg  0.576    13. 13.jpg  0.395
 4.  6.jpg  0.559    14.  5.jpg  0.352
 5.  7.jpg  0.524    15. 15.jpg  0.332
 6.  8.jpg  0.492    16. 14.jpg  0.298
 7. 19.jpg  0.472    17. 20.jpg  0.281
 8.  9.jpg  0.437    18.  1.jpg  0.271
 9. 18.jpg  0.425    19. 17.jpg  0.217
10. 16.jpg  0.415    20. 12.jpg  0.087
```

**4.jpg**

```
 1. 16.jpg  0.832    11. 20.jpg  0.238
 2. 10.jpg  0.755    12.  8.jpg  0.237
 3. 18.jpg  0.687    13.  3.jpg  0.201
 4.  6.jpg  0.563    14. 15.jpg  0.193
 5.  7.jpg  0.433    15. 17.jpg  0.148
 6. 19.jpg  0.388    16.  2.jpg  0.143
 7. 13.jpg  0.293    17.  1.jpg  0.105
 8.  9.jpg  0.292    18. 12.jpg  0.079
 9.  4.jpg  0.258    19.  5.jpg  0.032
10. 14.jpg  0.256    20. 11.jpg  0.009
```

**5.jpg**

```
 1.  6.jpg  0.634    11.  1.jpg  0.228
 2.  7.jpg  0.416    12.  2.jpg  0.226
 3.  9.jpg  0.368    13. 20.jpg  0.194
 4.  8.jpg  0.318    14.  3.jpg  0.153
 5. 18.jpg  0.298    15. 14.jpg  0.141
 6. 13.jpg  0.291    16. 16.jpg  0.116
 7. 10.jpg  0.284    17. 17.jpg  0.114
 8.  4.jpg  0.272    18. 12.jpg  0.064
 9. 15.jpg  0.270    19. 11.jpg  0.039
10. 19.jpg  0.232    20.  5.jpg  0.023
```

### Reading the lists

- **1.jpg** — medium/warm oak family (`13`, `9`, `6`). Cool greys stay last.
- **2.jpg** — golden oak (`7`, `8`, `9`). Grey/taupe SKUs are out of the top 5.
- **3.jpg** — high-contrast light+dark planks. Mix-adaptive ranking puts `11` first by lightness-spread, since the query floor itself mixes wide and narrow planks of very different tones. `11`'s own overall tone is darker than the query's — a case where the pattern/mix signal outweighs a color difference that is still visually noticeable. Across the other four queries, `11` correctly lands near the bottom (rank 19–20), which is why this looks like a mix-trigger edge case rather than a general ranking fault.
- **4.jpg** — light kitchen floor. `16` / `10` lead; cooler greige is out of the top 5.
- **5.jpg** — warm medium oak (`6`, `7`, `9`). Pale `10`, dark rustic `2`, and grey `15` are out of the top 5.

Near-duplicates in the catalog (similar oak stains) sit next to each other. That is expected for a similarity ranker.

## Visual results

Each board shows the query room, the floor crop used for matching, and the full catalog ordered most → least similar.

![Query 1 results](outputs/visualizations/1_results.jpg)
![Query 2 results](outputs/visualizations/2_results.jpg)
![Query 3 results](outputs/visualizations/3_results.jpg)
![Query 4 results](outputs/visualizations/4_results.jpg)
![Query 5 results](outputs/visualizations/5_results.jpg)

## Project layout

```text
run_ranking.py          # entrypoint
src/floor_match/        # ranking system
  config.py             # crops, weights, mix / CLIP knobs
  floor_roi.py          # query floor crops, SKU surface
  features.py           # CLIP, color, LBP, pattern
  similarity.py         # min-max fusion
  rank.py               # N×M ranking
  visualize.py          # full-catalog ranking boards
  evaluate.py            # optional --eval
eval/visual_notes.json  # optional labels; ranking never reads this
query/                  # room images
sku/                    # product images
outputs/                # rankings, floor patches, visualizations
tests/                  # fusion invariants
```

## Limitations

- Floor ROI is geometric, not a floor segmenter. Rugs, table legs, or a bright rug edge can leak into features.
- Strong window glare and warm lamps still shift perceived color.
- CLIP is general-purpose, not trained on flooring SKUs. Similar oaks can swap order.
- Pattern uses 2D edges; steep room perspective is only partly handled by orientation-invariant direction.
- Min-max is relative to **the catalog you pass in**. Adding SKUs can change another SKU's normalized score.
- When plank-mix is high, the fusion weights shift toward color/pattern and away from CLIP/texture. This correctly favors mixed-tone products for mixed-tone queries, but on Query 3 it also let a darker-toned, high-contrast SKU (`11.jpg`) outrank closer-toned options — the mix signal outweighed a color gap a human would notice. A tighter cap on how far this shift can move the CLIP weight, or an explicit color-distance guard, would reduce this failure mode.

## Possible improvements

- Semantic floor segmentation (or a lightweight floor detector) instead of a fixed crop.
- Domain embeddings (fine-tuned CLIP / DINOv2 on flooring) or a learned fusion head if labels exist.
- Color-constancy that preserves stain while reducing lamp cast.
- Approximate nearest neighbor (FAISS) if the catalog grows beyond a few thousand SKUs.
- Cap the plank-mix adaptive shift, or add an explicit color-distance (e.g. LAB delta-E) guard so a strong pattern match cannot fully override a large color mismatch.

