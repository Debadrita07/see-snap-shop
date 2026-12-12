# See, Snap, Shop: viewpoint-robust retrieval of women's tops with CLIP

DATASCI 507 final project, University of Michigan. Author: Debadrita Das.

Outfits seen on social media often have no product link, and a top photographed from the side or
back is hard to find with image search. This project takes a photo of a women's top (for example a
cropped screenshot) and returns the five most similar products from the open Livostyle Women's
Fashion Catalog, with image, price and link.

A pre-trained CLIP image encoder is kept **frozen**. A small trained layer on top of it (the
**head**, about 1.05 M parameters) adjusts CLIP's embeddings so that different photos of the same
product, taken from different viewpoints, move closer together.

## Results

Test set, mean ± standard deviation over 5 random product-level splits. The gallery holds one image
for each of the 391 products; queries are all other images of the held-out test products.

| Method | Recall@1 (%) | Recall@5 (%) | Recall@1, all queries (%) | Recall@5, all queries (%) |
|---|---|---|---|---|
| CLIP ViT-B/32 (frozen, baseline) | 76.5 ± 5.5 | 87.1 ± 3.2 | 81.5 ± 4.7 | 89.9 ± 2.6 |
| CLIP + head | **81.5 ± 5.0** | **96.2 ± 2.5** | **85.4 ± 4.4** | **97.0 ± 1.9** |
| CLIP + head, trained without close-ups | 79.1 ± 7.0 | 92.7 ± 4.7 | 83.5 ± 6.0 | 94.2 ± 3.9 |

The first two columns leave out the store's padded copies of the gallery photo (`v2-square`), which
are near-duplicates and trivially easy; the last two include them.

**Recall@K** is the fraction of queries for which the correct product appears among the top K
results. Recall@5 matches what a user sees: the five results on the page.

- The head beats the baseline on **all 5 splits**, for both Recall@1 and Recall@5.
- The largest gain is on **back-view** queries: Recall@1 rises from 40.9% to 56.3% and Recall@5
  from 64.5% to 90.8% (viewpoints estimated by zero-shot CLIP).
- For supplier photos, Recall@5 rises from 72.8% to 91.1%. Front and side views, which CLIP
  already matches well (90–94% Recall@1), change little.
- Training without the close-up images did worse, so the close-ups help training.

![Recall@1 by estimated viewpoint](results/fig_recall1_by_predicted_view.png)

Recall@1 / Recall@5 (%) by query type, mean over the 5 splits:

| Query type | Queries per split | CLIP | CLIP + head | No close-ups |
|---|---|---|---|---|
| Supplier photo | 73 | 54.8 / 72.8 | **59.7 / 91.1** | 57.6 / 84.6 |
| `v2-square` | 45 | 100 / 100 | 100 / 100 | 100 / 100 |
| `v3-detail` | 45 | 96.5 / 100 | **100 / 100** | 97.1 / 99.6 |
| `v4-showcase` | 45 | 92.2 / 97.5 | **98.2 / 100** | 97.4 / 100 |
| Back (estimated) | 17 | 40.9 / 64.5 | **56.3 / 90.8** | 49.6 / 78.7 |
| Side (estimated) | 21 | 94.4 / 99.1 | 94.1 / 100 | 93.8 / 99.1 |
| Front (estimated) | 113 | 90.1 / 96.3 | 91.9 / 98.7 | 90.9 / 97.6 |
| Flat (estimated) | 52 | 75.0 / 85.8 | 79.8 / 94.8 | 79.6 / 91.9 |

Every table and figure is in [`results/`](results/); [`results/summary.md`](results/summary.md)
lists all the numbers.

## Data

[Livostyle Women's Fashion Catalog — Open Data](https://github.com/arturayupov/womens-fashion-catalog-open-data)
(Arcada LLC, d/b/a Livostyle; also mirrored on Hugging Face). Snapshot downloaded in December 2026.
The catalog is updated weekly, so re-running later may give slightly different numbers.

| Level | Count |
|---|---|
| Products in the catalog (category *Apparel & Accessories*) | 2,938 |
| … under *Clothing* | 2,302 |
| … under *Clothing > Clothing Tops* | 724 |
| … used here: 7 product types (Top, Blouse, Knit Top, T-Shirt, Tank Top, Camisole, Sleeveless Top) | 391 |
| Variants of the 391 products (color × size) | 2,603 |
| Images of the 391 products (shared by all variants of a product) | 1,775 |
| … supplier photos | 872 |
| … store-made copies of a supplier photo (`v2-square`, `v3-detail`, `v4-showcase`) | 903 |

- 354 products have at least two images; 95 have two or more supplier photos, and for 61 of these
  the photos show at least two different estimated viewpoints.
- The store-made copies repeat the pose of the original photo (mean CLIP cosine similarity to the
  gallery photo: 0.994 for `v2-square`, 0.924 for `v3-detail`, 0.922 for `v4-showcase`, against
  0.862 for other supplier photos).
- Images belong to the product, not to a color, so the colors of a product share one ID.

## Method

1. **Catalog.** Keep the 391 products, flatten to one row per image, and label each image's type
   from its file name.
2. **Images.** Download and resize so the longest side is 512 px.
3. **Embeddings.** Frozen CLIP ViT-B/32 (`openai/clip-vit-base-patch32`, via Hugging Face
   `transformers`) gives a 512-number embedding per image, scaled to length 1 and computed once.
4. **Viewpoints.** Zero-shot CLIP classification with text prompts (front, back, side, detail,
   flat), used only to break down the results.
5. **Head.** Residual MLP: `u = x + W2·GELU(W1·LayerNorm(x) + b1) + b2`, `h(x) = u / ||u||`
   (512 → 1024 → 512, dropout 0.1 during training). `W2` and `b2` start at zero, so training starts
   exactly at the CLIP baseline.
6. **Training.** Supervised contrastive (multi-positive InfoNCE) loss with a learned temperature
   initialized to 0.07: other images of the same product are positives, images of other products
   in the batch are negatives. 64 products × 2 images per batch, 1,000 steps, AdamW (learning rate
   1e-3, weight decay 0.05), cosine schedule; the checkpoint with the best validation Recall@1 is
   kept. Only product IDs are used as labels.
7. **Evaluation.** Products are split 70/15/15 into training (273), validation (59) and test (59),
   repeated for 5 seeds; Recall@1 and Recall@5 overall, by image type and by estimated viewpoint.
8. **Prototype.** `search(image_path)` shows the top 5 products (image, title, price, link) for any
   photo.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook See_Snap_Shop.ipynb     # or open it in VS Code or Google Colab
```

Run all cells. The notebook downloads the catalog and its 1,775 images into `data/` (not tracked by
git), embeds them with CLIP, trains the head on 5 splits and writes every table and figure to
`results/`. It runs on a laptop CPU; a GPU is used automatically if available.

The last demo cell searches with every photo in `my_screenshots/`, which contains one example
(a photo of the author). To try your own, add photos cropped around the top to that folder and run
the cell. If the folder is empty, the cell uses a photo from the test set instead.

The saved outputs were produced with Python 3.14. Exact numbers can shift by a few points with
other library versions, which change the CLIP embeddings slightly; the head beat the baseline on
every split in both software environments tested.

## Repository structure

```
See_Snap_Shop.ipynb   the full pipeline, with saved outputs
requirements.txt      Python packages
my_screenshots/       example photo for the demo (add your own here)
results/
  summary.md                          all numbers
  table_*.csv, results_all_seeds.csv  result tables (per split and averaged)
  catalog_audit.csv, views_by_source.csv, similarity_to_gallery_by_source.csv
  fig_recall1_by_predicted_view.png   Recall@1 by estimated viewpoint
  fig_recall1_by_image_type.png       Recall@1 by image type
  fig_catalog_audit.png               sample catalog images with their type and estimated view
  fig_examples_fixed_by_head.png      queries the head fixed
  fig_examples_failures.png           failure cases
  fig_training_curve.png              validation Recall@1 during training
  demo_*.html                         top-5 results pages from the prototype
```

## Limitations

- The catalog has no viewpoint labels; per-view results use zero-shot CLIP estimates, some of which
  are wrong.
- Some products group several colors under one ID, so a "correct" match can differ in color.
- Three of each product's images are edits of one supplier photo, and only 95 products have two or
  more supplier photos, so training data and test sets (~59 products per split) are small.
- Evaluation uses catalog photos as queries; real screenshots differ in lighting, background and
  occlusion, and the exact top is often not in a 391-product catalog.

## References

1. M. H. Kiapour, X. Han, S. Lazebnik, A. C. Berg, and T. L. Berg, "Where to buy it: Matching street
   clothing photos in online shops," ICCV, 2015.
2. Y. Ge, R. Zhang, X. Wang, X. Tang, and P. Luo, "DeepFashion2: A versatile benchmark for
   detection, pose estimation, segmentation and re-identification of clothing images," CVPR, 2019.
3. P. Yuan, B. Mei, and H. Zhang, "FashionMV: Product-level composed image retrieval with
   multi-view fashion data," arXiv:2604.10297, 2026.
4. P. J. Chia et al., "Contrastive language and vision learning of general fashion concepts,"
   Scientific Reports, vol. 12, 2022.
5. A. Radford et al., "Learning transferable visual models from natural language supervision,"
   ICML, 2021.
6. A. van den Oord, Y. Li, and O. Vinyals, "Representation learning with contrastive predictive
   coding," arXiv:1807.03748, 2018.
7. P. Khosla et al., "Supervised contrastive learning," NeurIPS, 2020.
8. Arcada LLC (d/b/a Livostyle), "Livostyle Women's Fashion Catalog — Open Data," GitHub, 2026.
9. I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," ICLR, 2019.

## Acknowledgment

An AI assistant (Claude, Anthropic) was used for coding assistance, debugging and help drafting
text. All code was run and checked by the author.
