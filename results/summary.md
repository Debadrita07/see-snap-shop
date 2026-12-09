# See, Snap, Shop: results summary

Catalog snapshot: 2938 products; 391 tops/blouses with 1775 images; 354 tops have 2+ images; 95 have 2+ original photos.
Gallery: 391 products (one featured image each). Splits: 70/15/15 by product, 5 seeds. Head: residual MLP 512-1024-512, multi-positive InfoNCE, AdamW lr 1e-3, 1000 steps, 64 products x 2 images per batch, best validation R@1 kept.

## Test Recall (mean ± std over splits, %)

| Method | Recall@1 | Recall@5 |
|---|---|---|
| CLIP baseline | 81.5 ± 4.7 | 89.9 ± 2.6 |
| CLIP + head | 85.4 ± 4.4 | 97.0 ± 1.9 |
| CLIP + head (no close-ups) | 83.5 ± 6.0 | 94.2 ± 3.9 |

## Test Recall without near-copy queries (v2-square), %

| Method | Recall@1 | Recall@5 |
|---|---|---|
| CLIP baseline | 76.5 ± 5.5 | 87.1 ± 3.2 |
| CLIP + head | 81.5 ± 5.0 | 96.2 ± 2.5 |
| CLIP + head (no close-ups) | 79.1 ± 7.0 | 92.7 ± 4.7 |

## Similarity of each image to its product's gallery photo

| Source | mean cosine | share > 0.97 |
|---|---|---|
| original | 0.862 | 0.05 |
| v2-square | 0.994 | 1.00 |
| v3-detail | 0.924 | 0.01 |
| v4-showcase | 0.922 | 0.04 |

## Recall@1 by query type (mean over splits)

| Query type | CLIP baseline | CLIP + head | CLIP + head (no close-ups) | avg queries |
|---|---|---|---|---|
| source: original | 54.8 | 59.7 | 57.6 | 73 |
| source: v2-square | 100.0 | 100.0 | 100.0 | 45 |
| source: v3-detail | 96.5 | 100.0 | 97.1 | 45 |
| source: v4-showcase | 92.2 | 98.2 | 97.4 | 45 |
| view: back | 40.9 | 56.3 | 49.6 | 17 |
| view: detail | 22.5 | 40.5 | 26.5 | 4 |
| view: flat | 75.0 | 79.8 | 79.6 | 52 |
| view: front | 90.1 | 91.9 | 90.9 | 113 |
| view: side | 94.4 | 94.1 | 93.8 | 21 |