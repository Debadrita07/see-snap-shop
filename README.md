# See, Snap, Shop: view-invariant fashion retrieval with CLIP

DATASCI 507 final project (University of Michigan).

Given a photo of a women's top (for example a cropped screenshot from social media), find the
matching product in an online catalog. A pre-trained CLIP image encoder is kept frozen, and a small
trained layer ("head") on top of it pulls together photos of the same product taken from different
viewpoints (front, back, side), so that a back-view photo can still find the right product.

## Results (test set, mean ± std over 5 random product splits)

Gallery: 391 tops, one image each. Queries: all other images of the held-out test products,
excluding the store's padded copies of the gallery photo (`v2-square`, near-duplicates).

| Method | Recall@1 (%) | Recall@5 (%) |
|---|---|---|
| CLIP ViT-B/32 (frozen, baseline) | 76.5 ± 5.5 | 87.1 ± 3.2 |
| CLIP + view-invariant head | **81.5 ± 5.0** | **96.2 ± 2.5** |
| CLIP + head, trained without close-ups | 79.1 ± 7.0 | 92.7 ± 4.7 |

- The head beats the baseline on all 5 splits (Recall@1 and Recall@5).
- The largest gain is on back-view queries (viewpoint estimated by zero-shot CLIP):
  Recall@1 rises from 40.9% to 56.3% and Recall@5 from 64.5% to 90.8%.

All figures and tables are in [`results/`](results/); `results/summary.md` lists every number.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook See_Snap_Shop.ipynb     # or open it in VS Code / Google Colab
```

Run all cells. The notebook downloads the catalog and its 1,775 images (into `data/`, not tracked
by git), embeds them with CLIP, trains the head on 5 splits and writes every table and figure to
`results/`. It runs on a laptop CPU (a GPU is used automatically if available).

## Pipeline

1. **Catalog and audit.** Download the Livostyle catalog, keep tops and blouses (391 products,
   1,775 images), one row per image; label each image's type from its file name.
2. **Download images.** Resized so the longest side is 512 px.
3. **Embed.** Frozen CLIP ViT-B/32 (`openai/clip-vit-base-patch32` via Hugging Face
   `transformers`), 512-dimensional, L2-normalized.
4. **Estimate viewpoints.** Zero-shot CLIP with text prompts (front, back, side, detail, flat),
   used only to break down the results.
5. **Model.** Residual MLP head, `z = normalize(x + MLP(x))` (512 → 1024 → 512, LayerNorm, GELU,
   dropout 0.1), last layer initialized to zero so training starts from the baseline. Trained with
   a multi-positive InfoNCE (supervised contrastive) loss: other images of the same product are
   positives, other products in the batch are negatives.
6. **Experiments.** 70/15/15 train/validation/test split by product (no product in two splits),
   repeated for 5 seeds. 1,000 steps, 64 products × 2 images per batch, AdamW (lr 1e-3, weight
   decay 0.05), cosine schedule; the checkpoint with the best validation Recall@1 is kept.
7. **Evaluation.** Recall@1 and Recall@5, overall and by image type and estimated viewpoint.
8. **Prototype.** `search(image_path)` returns the top-5 products (image, title, price, link).

## Data

[Livostyle Women's Fashion Catalog](https://github.com/arturayupov/womens-fashion-catalog-open-data)
(open data, also mirrored on Hugging Face), snapshot downloaded December 2026: 2,938 products, of
which 391 are tops/blouses. The catalog is updated weekly, so re-running later may give slightly
different numbers.

## Repository structure

```
See_Snap_Shop.ipynb   the full pipeline, with outputs (run with Python 3.14)
requirements.txt      Python packages
results/              figures (PNG), tables (CSV), summary.md, demo page
```

## Limitations

- Viewpoints are not labeled in the catalog; per-view results use zero-shot CLIP estimates.
- Some products group several colors under one ID, so "same product" can mean a different color.
- Three of each product's images are edited versions of one supplier photo, not new viewpoints.
- Small catalog (391 tops) and test sets (~59 products per split).
- Exact numbers shift by a few points between software environments (library versions change the
  CLIP embeddings slightly); the head beat the baseline on every split in both environments tested.

## Acknowledgment

An AI assistant (Claude, Anthropic) was used for coding assistance, debugging and help drafting
text. All code was run and checked by the author.
