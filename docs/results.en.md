# Results by evaluation protocol

[Русский](results.md) · **English**

The comparison unit is one feature extractor and one classifier. Each primary grid has 25 × 3 distinct configurations at seed 42. The medians describe variation across those configurations.

| Condition | Comparison | Held-out result | Data |
| --- | --- | --- | --- |
| A | CelebA real vs. StyleGAN from 140k | Median AUC 0.9996 | [Feature benchmark](../results/feature-benchmark.csv) |
| B | Trivial classifiers on the files used in A | Geometry alone and file size alone both give AUC 1.000 | [File controls](../results/file-controls.csv) |
| C | Two disjoint groups of real FFHQ photographs with different geometry and matching JPEG quality | Median AUC 0.9844 | [Feature benchmark](../results/feature-benchmark.csv) |
| D | Real FFHQ vs. exactly the same StyleGAN examples and split as A | Median AUC 0.7837 | [Feature benchmark](../results/feature-benchmark.csv) |
| E | Real IMDB-WIKI vs. real FFHQ after common preprocessing | AUC 0.9842–0.9998 across nine feature sets | [Source control](../results/source-control.csv) |
| F | DeepFakeFace test vs. a processing-only comparison on real images | Pearson r = 0.9770 between test and bicubic resize + JPEG control AUC across 31 feature configurations with XGBoost | [Processing control](../results/processing-control.csv) |
| G | FFHQ originals and SD-derived images, with a separate StyleGAN comparison | Median AUC 0.8842 (VAE), 0.8801 (img2img), 0.7985 (inpaint), 0.7505 (StyleGAN) | [Feature benchmark](../results/feature-benchmark.csv), [transfer matrix](../results/generator-transfer.csv) |

## Differences between feature groups

The medians were recomputed on 5,000 bootstrap resamples of the test split. The models were not retrained, so the intervals do not cover variation between training runs.

| Condition | Median ROC-AUC | 95% confidence interval | Frequency features | Color features |
| --- | ---: | ---: | ---: | ---: |
| A | 0.9996 | 0.9995–0.9998 | 1.000 | 0.991 |
| C | 0.9844 | 0.979–0.988 | 1.000 | 0.835 |
| D | 0.7837 | 0.776–0.793 | 0.731 | 0.835 |
| DeepFakeFace test | 0.8554 | 0.845–0.862 | 0.907 | 0.738 |
| G, VAE reconstruction | 0.8842 | 0.864–0.901 | 0.998 | 0.679 |
| G, img2img | 0.8801 | 0.869–0.904 | 0.999 | 0.714 |
| G, inpainting | 0.7985 | 0.785–0.820 | 0.823 | 0.736 |
| G, StyleGAN | 0.7505 | 0.734–0.771 | 0.720 | 0.776 |

Frequency features score significantly higher than color features on all three Stable Diffusion variants and significantly lower on StyleGAN (Holm correction over 21 group comparisons). The sign of this difference holds when any single feature set is dropped, except for inpainting without `col1`. On StyleGAN the frequency group has the lowest median, but only the combined and color groups are significantly higher. [Group medians](../results/group-medians.csv) and [pairwise differences](../results/group-differences.csv).

## Transfer across generators

![Train–test matrix for four generators. Median ROC-AUC is 0.538 for VAE to StyleGAN and 0.624 in the reverse direction.](assets/transfer.en.png)

Each cell shows the median test ROC-AUC across ten feature sets with XGBoost. For models trained on VAE reconstructions, the median is 0.998 on img2img and 0.538 on StyleGAN. Rows indicate training, columns indicate testing. The diagonal is higher than the condition G medians in the table above because the matrix covers only the ten XGBoost feature sets, while the table uses all 75 configurations. [Source data](../results/generator-transfer.csv).

## Preprocessing on DeepFakeFace

![Scatter plots of test and control ROC-AUC. Pearson correlation rises from 0.367 for JPEG alone to 0.977 for resize plus JPEG.](assets/processing.en.png)

Each point is one of 31 handcrafted feature sets with XGBoost. The same detectors are evaluated in both panels. The dashed line marks equal test and control ROC-AUC. The relationship is strongest when real photographs are resized before JPEG compression. [Source data](../results/processing-control.csv).

## Faces in the central DeepFakeFace crop

The central 256 × 256 crop ignores face position. YuNet located the faces in the original test images.

| Inside the crop | Real | Synthetic |
| --- | ---: | ---: |
| Whole face (at least 95% of its box) | 23.3% | 6.8% |
| At least half of the face | 61.9% | 54.0% |
| None of the detected faces | 15.9% | 13.1% |

The first two rows refer to the largest face. No face was found in 0.6% of the real and 1.5% of the synthetic images.

| Branch | Median ROC-AUC, at least half of the face | Median ROC-AUC, no face | `ml6_hybrid` with XGBoost, no face |
| --- | ---: | ---: | ---: |
| Text-to-image | 0.877 | 0.818 | 1.0000 |
| Inpainting | 0.855 | 0.824 | 1.0000 |
| Face swap | 0.877 | 0.849 | 0.9999 |

Face swapping alters only the face region, so a crop without a face contains no synthetic pixels. `ml6_hybrid` with XGBoost still separates these crops from real ones, which is consistent with reliance on processing differences. Pooled over the three branches, the median without a face is lower by 0.073 (95% confidence interval 0.046–0.093). The face detector makes occasional errors, and its output was not corrected by hand. [Face boxes](../results/face-coverage.csv) and [ROC-AUC values](../results/face-subsets.csv).

## Neural detectors on two test sets

![Fourteen measurements across eight model variants. DINOv2 with XGBoost scores 0.9820 on FFHQ / StyleGAN and 0.9342 on DeepFakeFace.](assets/neural.en.png)

Each row represents one model and training configuration. Circles mark FFHQ / StyleGAN (6,000 test images) and diamonds mark DeepFakeFace (5,967). Both ViT-Tiny variants were evaluated only on FFHQ / StyleGAN. [Source data](../results/neural-baselines.csv).

Regenerate these three figures with `python analysis/plot_experiments.py --lang en` using Matplotlib and NumPy.

## Reading the CSV files

- **Feature benchmark.** One row per condition, feature and classifier. The 600 rows cover eight primary grids: A, C, D, the DeepFakeFace test (tagged `F-test`) and the four G arms. The named conditions B and E are separate controls. The export retains only completed holdout measurements. Each score was checked against its source tracking record.
- **Group medians.** One row per feature group and condition (`all` covers the 75 configurations) with a 95% confidence interval. `resampling` is `class` when images were drawn within each class and `frame` when each original was drawn together with its synthetic version. The `ela` set forms its own group.
- **Group differences.** Difference between the medians of two groups in one condition. `p_holm` is Holm-corrected over 21 comparisons.
- **File controls.** Three negative-control runs. The shuffled-label column summarizes the recorded permutations for each feature and head.
- **Source control.** Test ROC-AUC for distinguishing two real image sources with nine XGBoost configurations. This measures source identifiability.
- **Processing control.** Test and control AUC for 31 handcrafted-feature configurations plus four frozen-backbone/head combinations. The control compares two versions of the same real photographs using recompression alone or resize followed by recompression.
- **Face coverage.** One row per DeepFakeFace test image. `index` is the position in the sorted list of original files for that source, `coverage` is the share of the largest face box inside the crop, and `max_coverage` is the highest share among all detected faces. `strict_outside` is 1 when every face stays outside the crop at a detector threshold of 0.5 and no face is found in the crop itself.
- **Face subsets.** Test ROC-AUC for each configuration by manipulation branch (`all` pools the three) and crop group: `face` (at least half of the largest face), `no_face` (every detected face outside the crop) and `no_face_strict` (selected by `strict_outside`).
- **Neural baselines.** Fourteen full holdout results with the logged backbone, head, seed and test count. [Model and training settings](models.en.md).
- **Generator transfer.** A four-by-four train/test generator matrix for each of ten feature pipelines using XGBoost. The diagonal gives within-generator results. The off-diagonal cells measure transfer to another generator on its test split. Scores in this export follow the four-decimal precision of the evaluation output.

The CSV fields identify the feature set (`feature`), classifier (`classifier`), neural encoder (`backbone`), and classification head (`head`). The fields `seed`, `n_test`, and `roc_auc` record the random seed, number of test images, and area under the ROC curve.

Run `python3 analysis/summarize.py --lang en` to recompute the condition summaries. Run `python analysis/plot_benchmark.py --lang en` with Matplotlib and NumPy installed to regenerate the overview. Tests and controls use the versions and group definitions in the [dataset guide](datasets.en.md).
