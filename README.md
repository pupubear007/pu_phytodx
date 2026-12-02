# pu_phytodx

[繁體中文](README.zh-TW.md) | **English**

A research project on **plant disease diagnosis from images**, on public datasets. The name: phyto (plant) + dx (the medical shorthand for diagnosis).

The question: models score 98–99 % on **laboratory photos** and fall sharply on **field photos**. This project runs frozen foundation models (the model itself is not retrained; a small classifier is fitted on the vectors it gives) through one pipeline, measures that gap, and looks at **where the mistakes go**.

## Where it stands (0.1.0)

| Step | What | Status |
|---|---|---|
| 1. Cut out the leaf | SAM 3 (Segment Anything Model 3, prompted with the word "leaf") removes the background | not yet |
| 2. Vectors + classifier | frozen models turn images into vectors; small classifiers on top; several models side by side (fusion) | **this version** |
| 3. Lesions and severity | lesion segmentation trained on PlantSeg; YOLO26 against RF-DETR | not yet |
| 4. Evidence by retrieval | show the most similar confirmed cases | not yet |

Run on real data in this version: the PlantDoc and PlantVillage downloads, the indexes, the colour-histogram baseline, the three classifier heads and the three protocols.
**Not run yet**: the loaders for the foundation models (Mistral, SigLIP 2, DINOv2, DINOv3, BioCLIP 2) were written from the model pages and have not been downloaded and executed here; PlantWild's folder layout has not been checked either.

## First result: a baseline that only sees colour

`colorhist` uses no model: it counts the colours of each image (512 numbers). It is the floor every model has to beat.

| Protocol | Head | Accuracy | Macro F1 |
|---|---|---|---|
| inside PlantVillage (80 % train, 20 % test, 3 runs) | nearest neighbours | 84.6 % | 0.792 |
| inside PlantDoc (its own train / test split) | nearest neighbours | 16.9 % | 0.163 |
| train on PlantVillage → test on PlantDoc (28 shared classes) | linear | 6.8 % | 0.057 |

**Colour alone reaches 85 % on PlantVillage**: much of that dataset's high scores come from the background and the lighting, not from symptoms. On field photos the same vectors are near chance (about 3.6 % for 28 classes). That is why PlantVillage accuracy is no evidence of diagnostic skill.

(Macro F1: one F1 score per class, then the mean, so a disease with few images counts as much as one with many.)

## Datasets

| Name | What | License |
|---|---|---|
| `plantvillage` | 54,305 images, 38 classes, single leaves on a plain background | see the dataset's own README; check before redistributing |
| `plantdoc` | 2,578 images, 28 classes (all of them also in PlantVillage), web / field photos | CC BY 4.0 |
| `plantwild` | in-the-wild photos, more classes | CC BY-NC-ND 4.0 (non-commercial, no derivatives; research only) |

`src/phytodx/classes.csv` lines the two datasets up on one `class_id`, with the host and the **kind of causal agent** (fungus, oomycete, bacterium, virus, mite, healthy). The error analysis groups by that column.

## Models

| Name | Model | License |
|---|---|---|
| `colorhist` | colour histogram (not a model) | — |
| `mistral` | Mistral Multimodal Embed 1B: images, text and video in one space | Apache-2.0 |
| `siglip2` | SigLIP 2 base: language-image contrastive | Apache-2.0 |
| `dinov2` | DINOv2 large: vision only, self-supervised | Apache-2.0 |
| `dinov3` | DINOv3 large | DINOv3 License (accept it on Hugging Face first) |
| `bioclip2` | BioCLIP 2: trained on the tree of life | see the model page |

Weights are downloaded to the visible `model/` folder of the project, not to a hidden `.cache`.

## Getting started

```bash
git clone https://github.com/pupubear007/pu_phytodx.git ~/pu_phytodx
cd ~/pu_phytodx
./tools/setup.sh --models        # without --models: the benchmark only (no PyTorch)
source .venv/bin/activate

phytodx download plantdoc plantvillage          # about 1.9 GB each, into data/
phytodx embed plantdoc --model colorhist mistral
phytodx embed plantvillage --model colorhist mistral
phytodx probe plantdoc --models mistral                               # inside PlantDoc
phytodx probe plantvillage --test plantdoc --models mistral           # laboratory -> field
phytodx probe plantvillage --test plantdoc --models mistral --shots 5 # 5 images per class
phytodx probe plantdoc --models mistral dinov2 siglip2                # three models fused
phytodx status
```

Every `probe` run writes to `results/<name>/`:

- `summary.csv`: accuracy and macro F1 per head (mean and standard deviation)
- `recall_per_class.csv`: the share of each class that was recognised, lowest first
- `confusion.csv`, `top_confusions.csv`: which class was taken for which
- `error_groups.csv`: of the mistakes, how many stay on the same host or within the same kind of causal agent, and how many call a diseased leaf healthy

What is printed is also kept in `log/`. Vectors are cached; a stopped run continues where it was.

The three heads: `linear` (logistic regression, the usual linear probe), `prototype` (nearest class mean), `knn` (the 5 most similar training images vote).

## License

- This project: license not decided yet (private for now; to be opened later).
- Every dataset and model has its own license (the two tables above); no data or weights are distributed with this repo.
