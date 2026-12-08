"""Task 2 - Movie Review Sentiment Classifier (SST-2) | CodeNova AI/ML Batch 02
Run:  python sentiment_classifier.py          -> trains, evaluates, saves model, writes logs
      python sentiment_classifier.py --interactive   -> also opens interactive prediction prompt
      python sentiment_classifier.py --predict "great movie"  -> one-off prediction with saved model
"""
import os, re, sys, json, argparse, urllib.request
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

BASE = 'https://raw.githubusercontent.com/clairett/pytorch-sentiment-classification/master/data/SST2/'
HERE = os.path.dirname(os.path.abspath(__file__))
D, IMG, MOD = [os.path.join(HERE, p) for p in ('data', 'images', 'models')]
for p in (D, IMG, MOD): os.makedirs(p, exist_ok=True)
SEED = 42
# Negations carry sentiment ("not good"), so they are KEPT even though they are standard stop words.
KEEP = {'not', 'no', 'nor', 'never', 'cannot', 'nothing', 'neither', 'without', 'against'}
STOP = set(ENGLISH_STOP_WORDS) - KEEP

def preprocess(text: str) -> str:
    """lowercase -> expand n't -> remove punctuation/digits -> remove stopwords"""
    t = str(text).lower()
    t = re.sub(r"\bn't\b", ' not', t)          # SST tokenises "wo n't" -> "wo not"
    t = re.sub(r"\b(wo|ca|do|does|did|is|are|was|were|has|have|had|could|would|should)\s+not\b", lambda m: 'not' if m.group(1) in ('wo','ca') else m.group(1)+' not', t)
    t = re.sub(r'[^a-z\s]', ' ', t)             # punctuation & digits removal
    return ' '.join(w for w in t.split() if w not in STOP and len(w) > 1)

def load(split):
    f = os.path.join(D, f'sst2_{split}.tsv')
    if not os.path.exists(f): urllib.request.urlretrieve(BASE + f'{split}.tsv', f)
    return pd.read_csv(f, sep='\t', header=None, names=['text', 'label'])

def make_pipe(clf):
    # TF-IDF lives INSIDE the pipeline -> fitted on training folds only (no leakage)
    return Pipeline([('tfidf', TfidfVectorizer(preprocessor=preprocess, ngram_range=(1, 2), min_df=2, sublinear_tf=True)), ('clf', clf)])

def predict_sentiment(text, pipe=None):
    pipe = pipe or joblib.load(os.path.join(MOD, 'sentiment_pipeline.joblib'))
    p = pipe.predict_proba([text])[0]
    return {'text': text, 'sentiment': 'positive' if p[1] >= .5 else 'negative', 'confidence': float(max(p))}

def interactive(pipe):
    print('\nInteractive sentiment tester. Type a review (or "quit").')
    while True:
        s = input('Review> ').strip()
        if s.lower() in ('quit', 'exit', 'q', ''): break
        r = predict_sentiment(s, pipe); print(f"  -> {r['sentiment'].upper()} (confidence {r['confidence']:.1%})")

def main(args):
    full_train, test = load('train'), load('test')
    full_train = full_train.dropna().drop_duplicates(subset='text')
    # hold out a validation set from TRAIN for model selection; TEST is touched only once at the end
    train, val = train_test_split(full_train, test_size=.15, stratify=full_train.label, random_state=SEED)
    print(f'train={len(train)} val={len(val)} test={len(test)} | positive share train={train.label.mean():.3f} test={test.label.mean():.3f}')

    candidates = {'LogisticRegression': LogisticRegression(C=2.0, max_iter=1000, random_state=SEED),
                  'MultinomialNB': MultinomialNB(alpha=0.5)}
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    for name, clf in candidates.items():
        pipe = make_pipe(clf)
        cvf1 = cross_val_score(pipe, train.text, train.label, cv=cv, scoring='f1').mean()
        pipe.fit(train.text, train.label); vf1 = f1_score(val.label, pipe.predict(val.text))
        rows.append({'model': name, 'cv_f1_(train)': cvf1, 'val_f1': vf1}); print(f'{name}: CV-F1={cvf1:.4f}  Val-F1={vf1:.4f}')
    sel = pd.DataFrame(rows); best = sel.sort_values('val_f1').iloc[-1]['model']; print('Selected on validation data:', best)

    # ---- final evaluation on untouched TEST set for BOTH models (best is saved) ----
    results, cms, fitted = [], {}, {}
    for name, clf in candidates.items():
        pipe = make_pipe(clf).fit(pd.concat([train.text, val.text]), pd.concat([train.label, val.label]))
        pred = pipe.predict(test.text); fitted[name] = pipe
        results.append({'Model': name, 'Accuracy': accuracy_score(test.label, pred), 'Precision': precision_score(test.label, pred),
                        'Recall': recall_score(test.label, pred), 'F1-Score': f1_score(test.label, pred)})
        cms[name] = confusion_matrix(test.label, pred)
        print(f'\n=== {name} (TEST) ===\n', classification_report(test.label, pred, target_names=['negative', 'positive'], digits=4))
    res = pd.DataFrame(results).round(4); print(res.to_string(index=False))
    res.to_csv(os.path.join(HERE, 'metrics.csv'), index=False)
    sel.round(4).to_csv(os.path.join(HERE, 'model_selection_validation.csv'), index=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for a, (name, cm) in zip(ax, cms.items()):
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=a, xticklabels=['Negative', 'Positive'], yticklabels=['Negative', 'Positive'])
        a.set_title(f'{name}\nConfusion Matrix (Test Set)'); a.set_xlabel('Predicted label'); a.set_ylabel('True label')
    plt.tight_layout(); plt.savefig(os.path.join(IMG, 'confusion_matrices.png'), dpi=200); plt.close()

    ax = res.set_index('Model')[['Accuracy', 'Precision', 'Recall', 'F1-Score']].plot.bar(figsize=(8, 4.5), rot=0, ylim=(.5, 1))
    ax.set_title('Model Comparison on Held-out Test Set'); ax.set_ylabel('Score'); ax.legend(loc='lower right')
    plt.tight_layout(); plt.savefig(os.path.join(IMG, 'model_comparison.png'), dpi=200); plt.close()

    pipe = fitted[best]
    joblib.dump(pipe, os.path.join(MOD, 'sentiment_pipeline.joblib'))   # vectorizer + model in one file
    lr = fitted['LogisticRegression']; names = np.array(lr.named_steps['tfidf'].get_feature_names_out()); co = lr.named_steps['clf'].coef_[0]
    print('\nTop positive words:', list(names[np.argsort(co)[-12:][::-1]])); print('Top negative words:', list(names[np.argsort(co)[:12]]))

    samples = ['This movie was absolutely fantastic, I loved every minute!', 'Terrible film. Boring, predictable and a complete waste of time.',
               'It was not good at all.', 'A heartwarming story with brilliant performances.', 'I would not recommend this to anyone.',
               "The plot was dull but the acting was surprisingly great.", 'Worst product I have ever bought, total garbage.', 'An okay movie, nothing special.']
    logs = [predict_sentiment(s, pipe) for s in samples]
    pd.DataFrame(logs).round(4).to_csv(os.path.join(HERE, 'sample_predictions.csv'), index=False)
    for l in logs: print(f"[{l['sentiment']:8s} {l['confidence']:.1%}] {l['text']}")
    if args.interactive: interactive(pipe)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--interactive', action='store_true'); ap.add_argument('--predict', type=str)
    a = ap.parse_args()
    if a.predict: print(predict_sentiment(a.predict))
    else: main(a)
