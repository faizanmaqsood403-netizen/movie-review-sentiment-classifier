# Task 2 – Movie Review Sentiment Classifier

Binary (positive / negative) sentiment classification on the **Stanford Sentiment Treebank SST-2** movie-review sentences (5,874 train / 1,037 validation / 1,821 test after de-duplication and splitting).

## Tech stack
Python, scikit-learn, Pandas, NumPy, Matplotlib, Seaborn, joblib

## Pipeline
1. **Preprocessing:** lowercase → expand `n't` → remove punctuation/digits → stop-word filtering (negations such as *not/no/never* are deliberately **kept**, because they flip sentiment).
2. **TF-IDF** (unigrams + bigrams, `min_df=2`, sublinear tf) – inside an sklearn `Pipeline`, so it is fitted on training data only.
3. **Models compared:** Logistic Regression vs Multinomial Naive Bayes.
4. **Model selection** with 5-fold CV and a validation set carved from the training data. The official **test set is used only once** for the final report → no data leakage.
5. Saved pipeline (`models/sentiment_pipeline.joblib` = vectorizer + model) and an interactive prediction function.

## Results on held-out test set (1,821 reviews)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 0.8122 | 0.7914 | 0.8471 | 0.8183 |
| Multinomial NB | 0.8023 | 0.7810 | 0.8394 | 0.8091 |

Precision and recall are balanced (per-class recall 0.77-0.85). The two models are within ~1 point of each other; Naive Bayes had the better validation F1 (0.777 vs 0.763) so it was the one selected and saved, while Logistic Regression scored slightly higher on test. Both are reported honestly.
Confusion matrices: `images/confusion_matrices.png`; comparison: `images/model_comparison.png`.

## Sample prediction logs (saved model)
| Review | Prediction | Confidence |
|---|---|---|
| This movie was absolutely fantastic, I loved every minute! | positive | 77.7 % |
| Terrible film. Boring, predictable and a complete waste of time. | negative | 92.2 % |
| It was not good at all. | negative | 79.9 % |
| A heartwarming story with brilliant performances. | positive | 95.0 % |
| I would not recommend this to anyone. | negative | 59.4 % |
| The plot was dull but the acting was surprisingly great. | negative | 63.4 % |
| Worst product I have ever bought, total garbage. | negative | 95.8 % |
| An okay movie, nothing special. | negative | 79.0 % |

Mixed-sentiment sentences (e.g. "dull but … great") are the hard cases – see limitations.

## Run
```bash
cd task2_sentiment_classifier
python sentiment_classifier.py                      # train + evaluate + save + logs
python sentiment_classifier.py --interactive        # also opens a prompt to type your own reviews
python sentiment_classifier.py --predict "What a great film"
```

## Limitations
SST-2 consists of short movie-review sentences, so accuracy (~81 %) is below what longer-review datasets give; bag-of-words models cannot capture sarcasm or mixed sentiment. Transformers would score higher but need more compute.
