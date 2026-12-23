# EDA summary (Wine dataset)

Source: UCI Wine recognition dataset via `sklearn.datasets.load_wine`
(bundled with scikit-learn, loaded offline).

Rows: 178; features: 13; missing values: 0; duplicated rows: 0.

## Class balance

| Cultivar | Samples | Share |
| --- | ---: | ---: |
| class_0 | 59 | 0.331 |
| class_1 | 71 | 0.399 |
| class_2 | 48 | 0.270 |

## Feature means by cultivar

| Feature | class_0 | class_1 | class_2 | Overall mean | Overall std |
| --- | ---: | ---: | ---: | ---: | ---: |
| alcohol | 13.74 | 12.28 | 13.15 | 13.00 | 0.81 |
| malic_acid | 2.01 | 1.93 | 3.33 | 2.34 | 1.12 |
| ash | 2.46 | 2.24 | 2.44 | 2.37 | 0.27 |
| alcalinity_of_ash | 17.04 | 20.24 | 21.42 | 19.49 | 3.34 |
| magnesium | 106.34 | 94.55 | 99.31 | 99.74 | 14.28 |
| total_phenols | 2.84 | 2.26 | 1.68 | 2.30 | 0.63 |
| flavanoids | 2.98 | 2.08 | 0.78 | 2.03 | 1.00 |
| nonflavanoid_phenols | 0.29 | 0.36 | 0.45 | 0.36 | 0.12 |
| proanthocyanins | 1.90 | 1.63 | 1.15 | 1.59 | 0.57 |
| color_intensity | 5.53 | 3.09 | 7.40 | 5.06 | 2.32 |
| hue | 1.06 | 1.06 | 0.68 | 0.96 | 0.23 |
| od280/od315_of_diluted_wines | 3.16 | 2.79 | 1.68 | 2.61 | 0.71 |
| proline | 1115.71 | 519.51 | 629.90 | 746.89 | 314.91 |

## Strongest feature correlations

| Feature A | Feature B | Pearson r |
| --- | --- | ---: |
| total_phenols | flavanoids | 0.865 |
| flavanoids | od280/od315_of_diluted_wines | 0.787 |
| total_phenols | od280/od315_of_diluted_wines | 0.700 |
| flavanoids | proanthocyanins | 0.653 |
| alcohol | proline | 0.644 |

Scale note: feature magnitudes differ by orders of magnitude (e.g. proline in the hundreds vs hue near 1), so distance- and margin-based models need standardisation inside the pipeline.
