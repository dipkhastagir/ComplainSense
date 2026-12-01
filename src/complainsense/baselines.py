"""Classical TF IDF baselines."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from . import config


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2)


def build_baselines(seed: int = config.SEED) -> dict:
    return {
        "Naive Bayes": MultinomialNB(),
        "SVM": LinearSVC(C=0.5, random_state=seed),
        "Random Forest": RandomForestClassifier(200, random_state=seed),
    }
