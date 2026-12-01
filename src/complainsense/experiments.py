"""The seven ComplainSense experiments, in the order used for the paper."""

import json
from pathlib import Path

import numpy as np
import tf_keras as keras
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from tf_keras.callbacks import EarlyStopping
from tf_keras.utils import to_categorical

from . import config, routing
from .baselines import build_baselines, build_vectorizer
from .data import Split, make_dataset, split_and_encode
from .metrics import classification_scores, per_class_scores, percent
from .models import build_bilstm, build_complainsense, build_dual_bilstm, build_lstm, train


def set_seed(seed: int = config.SEED) -> None:
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


def prepare_data():
    """Novelty 1: build the dataset and the leakage free split."""
    frame = make_dataset()
    split = split_and_encode(frame)
    summary = {
        "n": len(frame),
        "per_class": config.SAMPLES_PER_CLASS,
        "cat_noise": config.CATEGORY_NOISE,
        "pri_noise": config.PRIORITY_NOISE,
        "train": len(split.text_train),
        "test": len(split.text_test),
        "overlap": len(set(split.text_train) & set(split.text_test)),
        "vocab": len(split.tokenizer.word_index),
        "category_counts": frame.category.value_counts().to_dict(),
        "priority_counts": frame.priority.value_counts().to_dict(),
    }
    return frame, split, summary


def run_baselines(split: Split) -> dict:
    """Novelty 2: Naive Bayes, SVM and Random Forest on TF IDF features."""
    vectorizer = build_vectorizer()
    x_tr = vectorizer.fit_transform(split.text_train)
    x_te = vectorizer.transform(split.text_test)
    results = {}
    for name, clf in build_baselines().items():
        clf.fit(x_tr, split.cat_train)
        scores = classification_scores(split.cat_test, clf.predict(x_te))
        scores["train_acc"] = percent(accuracy_score(split.cat_train, clf.predict(x_tr)))
        results[name] = scores
    svm = LinearSVC(C=0.5, random_state=config.SEED).fit(x_tr, split.pri_train)
    results["SVM"]["priority_acc"] = percent(accuracy_score(split.pri_test, svm.predict(x_te)))
    return results


def _single_task(builder, split: Split):
    model = builder(len(split.cat_encoder.classes_))
    history = train(model, split.seq_train, split.cat_train_onehot)
    scores = classification_scores(split.cat_test, model.predict(split.seq_test, verbose=0).argmax(1))
    scores["train_acc"] = percent(model.evaluate(split.seq_train, split.cat_train_onehot, verbose=0)[1])
    scores["epochs"] = len(history.history["loss"])
    return scores, history, model


def run_lstm(split: Split):
    """Novelty 3: unidirectional LSTM, pre padded and masked."""
    return _single_task(build_lstm, split)


def run_bilstm(split: Split):
    """Novelty 4: single output BiLSTM."""
    return _single_task(build_bilstm, split)


def _dual_scores(model, history, split: Split) -> dict:
    targets = {"cat": split.cat_train_onehot, "pri": split.pri_train_onehot}
    pred_cat, pred_pri = (o.argmax(1) for o in model.predict(split.seq_test, verbose=0))
    train_eval = model.evaluate(split.seq_train, targets, verbose=0, return_dict=True)
    return {
        "cat": classification_scores(split.cat_test, pred_cat),
        "pri": classification_scores(split.pri_test, pred_pri),
        "train_cat_acc": percent(train_eval["cat_accuracy"]),
        "train_pri_acc": percent(train_eval["pri_accuracy"]),
        "epochs": len(history.history["loss"]),
    }, pred_cat, pred_pri


def run_dual_bilstm(split: Split, category_model):
    """Novelty 5: one shared BiLSTM encoder with category and priority heads."""
    n_cat, n_pri = len(split.cat_encoder.classes_), len(split.pri_encoder.classes_)
    model = build_dual_bilstm(n_cat, n_pri)
    history = train(model, split.seq_train, {"cat": split.cat_train_onehot, "pri": split.pri_train_onehot})
    results, _, _ = _dual_scores(model, history, split)
    results["params"] = int(model.count_params())

    priority_model = build_bilstm(n_pri)
    train(priority_model, split.seq_train, split.pri_train_onehot)
    results["single_pri"] = classification_scores(
        split.pri_test, priority_model.predict(split.seq_test, verbose=0).argmax(1))
    results["two_model_params"] = int(category_model.count_params() + priority_model.count_params())
    return results, history


def run_complainsense(split: Split):
    """Novelty 6: BiLSTM with multi head attention and dual output."""
    model = build_complainsense(len(split.cat_encoder.classes_), len(split.pri_encoder.classes_))
    history = train(model, split.seq_train, {"cat": split.cat_train_onehot, "pri": split.pri_train_onehot})
    results, pred_cat, pred_pri = _dual_scores(model, history, split)
    high = list(split.pri_encoder.classes_).index("High")
    results["high_recall"] = percent(recall_score(split.pri_test, pred_pri, labels=[high], average="macro"))
    matrix = confusion_matrix(split.cat_test, pred_cat)
    results["confusion"] = matrix.tolist()
    results["per_class"] = per_class_scores(matrix, split.cat_encoder.classes_)
    return results, history, pred_cat, pred_pri


def run_routing(split: Split, pred_cat, pred_pri) -> dict:
    """Novelty 7a: Urgency Weighted Routing against manual triage."""
    return routing.simulate(
        split.cat_test, pred_cat,
        split.pri_encoder.inverse_transform(split.pri_test),
        split.pri_encoder.inverse_transform(pred_pri),
    )


def run_cross_validation(split: Split) -> dict:
    """Novelty 7b: five fold cross validation of ComplainSense."""
    x = np.vstack([split.seq_train, split.seq_test])
    y_cat = np.concatenate([split.cat_train, split.cat_test])
    y_pri = np.concatenate([split.pri_train, split.pri_test])
    n_cat, n_pri = len(split.cat_encoder.classes_), len(split.pri_encoder.classes_)
    folds = []
    splitter = StratifiedKFold(config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    for k, (tr, va) in enumerate(splitter.split(x, y_cat)):
        keras.utils.set_random_seed(config.SEED + k)
        model = build_complainsense(n_cat, n_pri)
        model.fit(x[tr], {"cat": to_categorical(y_cat[tr], n_cat), "pri": to_categorical(y_pri[tr], n_pri)},
                  validation_split=config.VALIDATION_SPLIT, epochs=config.CV_EPOCHS,
                  batch_size=config.BATCH_SIZE, verbose=0,
                  callbacks=[EarlyStopping(monitor="val_loss", patience=config.PATIENCE,
                                           restore_best_weights=True)])
        pc, pp = (o.argmax(1) for o in model.predict(x[va], verbose=0))
        folds.append({"fold": k + 1,
                      "cat_acc": percent(accuracy_score(y_cat[va], pc)),
                      "cat_f1": percent(f1_score(y_cat[va], pc, average="weighted")),
                      "pri_acc": percent(accuracy_score(y_pri[va], pp))})
    summary = {"folds": folds}
    for key in ("cat_acc", "cat_f1", "pri_acc"):
        values = np.array([f[key] for f in folds])
        summary[f"{key}_mean"] = round(float(values.mean()), 2)
        summary[f"{key}_std"] = round(float(values.std(ddof=1)), 2)
    return summary


def run_priority_baselines(split: Split) -> dict:
    """Priority accuracy for the baselines that only predict category in the main comparison."""
    vectorizer = build_vectorizer()
    x_tr = vectorizer.fit_transform(split.text_train)
    x_te = vectorizer.transform(split.text_test)
    results = {}
    for name, clf in [("Naive Bayes", MultinomialNB()),
                      ("Random Forest", RandomForestClassifier(200, random_state=config.SEED))]:
        clf.fit(x_tr, split.pri_train)
        results[name] = percent(accuracy_score(split.pri_test, clf.predict(x_te)))
    keras.utils.set_random_seed(config.SEED)
    model = build_lstm(len(split.pri_encoder.classes_))
    train(model, split.seq_train, split.pri_train_onehot)
    results["LSTM"] = percent(accuracy_score(split.pri_test, model.predict(split.seq_test, verbose=0).argmax(1)))
    return results


def save_results(results: dict, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(results, indent=2))
