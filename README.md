# Predicting Online Shoppers' Purchasing Intention

A comparative study of three classification algorithms - **SVM, Random Forest and XGBoost** - for predicting whether an online-shopping session ends with a purchase. The dataset is strongly imbalanced (only 15.5 % of sessions end in a purchase), so the comparison focuses on precision, recall, F1 and average precision of the purchase class rather than accuracy.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR-USERNAME/online-shoppers-purchase-prediction/blob/main/online_shoppers_purchase_prediction.ipynb)

## Goal

Compare SVM, Random Forest and XGBoost on the same data splits, with the same validation protocol and the same metrics, and find out what the models actually rely on.

## Dataset

[Online Shoppers Purchasing Intention Dataset](https://archive.ics.uci.edu/dataset/468/online+shoppers+purchasing+intention+dataset) (Sakar & Kastro, 2018), UCI Machine Learning Repository, licensed CC BY 4.0.

- 12,330 sessions, each from a different user over one year
- 17 features (10 numeric, 7 categorical / coded) and the target `Revenue`
- no missing values; 10,422 sessions without and 1,908 with a purchase

## Method

- **Pre-processing:** one-hot encoding of the 7 categorical columns (75 features in total); standardisation of numeric features fitted on the training part only.
- **Split:** stratified 60 % train / 20 % validation / 20 % test (`random_state=42`).
- **Imbalance handling:** `class_weight='balanced'` (SVM, Random Forest), `scale_pos_weight` (XGBoost).
- **Model selection:** hyper-parameters chosen on the validation set by F1 of the purchase class; when differences were within noise (about 0.01), the simpler model was preferred. The test set was used once, at the end.
- **Threshold tuning:** decision threshold tuned on the validation set for Random Forest and XGBoost.
- **Robustness:** 3 x repeated stratified 5-fold cross-validation (scaling inside a `Pipeline`) and bootstrap confidence intervals on the test set.

## Results (test set, 2,466 sessions)

| Model | Accuracy | Precision | Recall | F1 | Average precision |
|---|---|---|---|---|---|
| SVM (linear) | 0.86 | 0.54 | 0.74 | 0.62 | 0.634 |
| Random Forest (tuned threshold) | 0.88 | 0.59 | 0.71 | 0.65 | 0.685 |
| XGBoost (threshold 0.6) | 0.88 | 0.58 | 0.76 | 0.66 | 0.733 |

A model that always predicts "no purchase" already reaches 0.845 accuracy, which is why accuracy is not used to compare the models.

![PR and ROC curves](figures/09_pr_roc_curves.png)
![Confusion matrices](figures/08_confusion_matrices.png)

### Main findings

- **XGBoost** has the best ranking quality (average precision) and the best F1; **Random Forest** is close in F1 and has the highest precision; the **linear SVM** is lowest on accuracy, precision, F1 and AP.
- The F1 gap between XGBoost and Random Forest (about 0.01) is within the fold-to-fold noise of cross-validation (about 0.015). Differences in average precision are clearer, but they come from a single test split.
- F1 at a fixed threshold can hide differences between algorithms; the threshold-free average precision and the precision-recall curve separate them better.
- Large models memorise the training data (training F1 of 1.0) without improving validation F1, so simpler configurations were chosen.

![Threshold tuning](figures/07_threshold_tuning.png)

### What do the models rely on?

`PageValues` and `Month` dominate the XGBoost feature importance. When `PageValues` is removed, the XGBoost validation average precision falls from 0.74 to 0.35. `PageValues` is a late-session value metric closely tied to the purchase itself, so a model meant to act early in a session would be much weaker than these numbers suggest.

![Feature importance](figures/10_feature_importance.png)
![PageValues ablation](figures/11_pagevalues_ablation.png)

## Limitations

- The SVM received less tuning than the tree models (`C` and `gamma` at defaults, no threshold tuning).
- One year of data from a single shop and one random split; no time-based validation.
- Feature importances are gain-based and aggregated over one-hot columns; they are descriptive, not causal.

## Repository structure

```
.
├── online_shoppers_purchase_prediction.ipynb   # full analysis
├── data/online_shoppers_intention.csv          # UCI dataset (CC BY 4.0)
├── figures/                                    # figures produced by the notebook
├── results/test_results.csv                    # test-set metrics (created by the notebook)
├── requirements.txt
└── README.md
```

## How to run

1. Click the Colab badge above, or clone the repository and run `pip install -r requirements.txt`.
2. Make sure `data/online_shoppers_intention.csv` exists.
3. Run all cells of the notebook. Figures are saved to `figures/`.

## References

- Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5-32. https://doi.org/10.1023/A:1010933404324
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD*, 785-794. https://doi.org/10.1145/2939672.2939785
- Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning, 20*(3), 273-297. https://doi.org/10.1007/BF00994018
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189-1232. https://doi.org/10.1214/aos/1013203451
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825-2830.
- Saito, T., & Rehmsmeier, M. (2015). The precision-recall plot is more informative than the ROC plot when evaluating binary classifiers on imbalanced datasets. *PLOS ONE, 10*(3), e0118432. https://doi.org/10.1371/journal.pone.0118432
- Sakar, C. O., & Kastro, Y. (2018). Online shoppers purchasing intention dataset [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q
- Sakar, C. O., Polat, S. O., Katircioglu, M., & Kastro, Y. (2019). Real-time prediction of online shoppers' purchasing intention using multilayer perceptron and LSTM recurrent neural networks. *Neural Computing and Applications, 31*(10), 6893-6908. https://doi.org/10.1007/s00521-018-3523-0

## Türkçe özet

Bu proje, çevrimiçi alışveriş oturumlarında satın alma niyetini tahmin etmek için **SVM, Random Forest ve XGBoost** algoritmalarını karşılaştıran bir çalışmadır (Makine Öğrenmesi dersi projesi). Veri %84,5 oranında dengesiz olduğu için algoritmalar doğrulukla değil, satın alma sınıfının kesinlik, duyarlılık, F1 ve ortalama kesinlik (AP) değerleriyle karşılaştırılmıştır. Test kümesinde XGBoost en yüksek F1 (0,66) ve AP (0,733) değerlerine ulaşmış, Random Forest yakın sonuç vermiş, SVM daha düşük kalmıştır. XGBoost ile Random Forest arasındaki F1 farkı çapraz doğrulama gürültüsü içindedir. Modeller büyük ölçüde `PageValues` ve `Month` değişkenlerine dayanır; `PageValues` çıkarıldığında XGBoost'un doğrulama AP değeri 0,74'ten 0,35'e düşmüştür.
