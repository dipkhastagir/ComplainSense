"""Synthetic campus complaint dataset, train/test split and tokenisation."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tf_keras.preprocessing.sequence import pad_sequences
from tf_keras.preprocessing.text import Tokenizer
from tf_keras.utils import to_categorical

from . import config

SUBJECTS = {
    "Academic": [
        "exam result", "midterm grade", "course registration", "class schedule", "assignment marks",
        "thesis supervision", "lab report grading", "makeup exam", "attendance record", "course outline",
        "quiz marks", "final exam routine", "credit transfer", "faculty consultation hour",
        "project defense date", "online class link", "grade sheet", "section change request",
    ],
    "Infrastructure": [
        "classroom projector", "elevator", "washroom tap", "campus wifi", "classroom air conditioner",
        "ceiling fan", "corridor light", "lab computer", "parking area drainage", "fire exit door",
        "drinking water filter", "power backup", "staircase railing", "cafeteria roof", "campus generator",
        "sound system", "main gate barrier", "water supply line",
    ],
    "Administrative": [
        "scholarship payment", "student ID card", "fee payment portal", "transcript request",
        "clearance form", "admit card", "waiver application", "bank slip verification", "certificate issue",
        "student account balance", "semester drop request", "registrar response", "document attestation",
        "late fee charge", "refund request", "tuition invoice", "enrollment record", "convocation form",
    ],
    "Hostel": [
        "hostel room", "dining food", "hostel water heater", "room allocation", "hostel security",
        "hostel laundry", "mess bill", "hostel wifi", "roommate issue", "hostel cleaning",
        "visiting hour rule", "hostel generator", "hostel bathroom", "curfew notice", "hostel fan",
        "hostel seat fee", "hostel kitchen", "hostel door lock",
    ],
    "Library": [
        "library book", "journal access", "library fine", "reading room seat", "library computer",
        "book reservation", "library card", "e resource login", "library printer", "return deadline",
        "reference section", "library opening hours", "inter library loan", "library catalogue",
        "thesis archive", "library wifi", "book renewal", "study carrel booking",
    ],
    "Health": [
        "medical center", "doctor appointment", "first aid kit", "medicine stock", "counseling session",
        "ambulance service", "medical certificate", "health insurance claim", "nurse on duty",
        "blood test facility", "sick leave form", "dental checkup", "emergency care", "vaccination camp",
        "drinking water quality", "clinic waiting time", "health record", "mental health support",
    ],
}

PROBLEMS = [
    ("is not working", 1), ("has been delayed for weeks", 1), ("was charged incorrectly", 1),
    ("is still pending", 0), ("was cancelled without notice", 1), ("is broken", 1), ("is not available", 1),
    ("was rejected without any reason", 1), ("shows an error", 0), ("is extremely slow", 0),
    ("was not updated", 0), ("needs urgent attention", 2), ("has been ignored", 0),
    ("is unsafe for students", 2), ("keeps failing", 1), ("caused a serious problem today", 2),
    ("is completely down", 2), ("could be improved", 0), ("is confusing", 0), ("has a small issue", 0),
    ("stopped during an emergency", 2),
]

PREFIXES = ["", "", "", "please check", "for the third time", "since last week", "again", "honestly", "sir"]

SUFFIXES = [
    "", "", "", "and nobody responds", "and this affects my studies", "please solve it soon",
    "and the office keeps ignoring it", "and many students face this", "kindly take action",
]

PRIORITY_LEVELS = ["Low", "Medium", "High"]


def make_dataset(
    n_per_class: int = config.SAMPLES_PER_CLASS,
    noise: float = config.CATEGORY_NOISE,
    priority_noise: float = config.PRIORITY_NOISE,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Compose unique complaints with shared vocabulary, ambiguity and annotation noise."""
    rng = np.random.default_rng(seed)
    categories = list(SUBJECTS)
    rows, seen = [], set()
    for category in categories:
        made = 0
        while made < n_per_class:
            subject = SUBJECTS[category][rng.integers(len(SUBJECTS[category]))]
            problem, urgency = PROBLEMS[rng.integers(len(PROBLEMS))]
            words = subject.split()
            if len(words) > 1 and rng.random() < 0.25:
                words = words[-1:]
            parts = [PREFIXES[rng.integers(len(PREFIXES))], "the", " ".join(words), problem,
                     SUFFIXES[rng.integers(len(SUFFIXES))]]
            text = " ".join(p for p in parts if p)
            if text in seen:
                continue
            seen.add(text)
            level = min(2, urgency + (1 if category == "Health" and rng.random() < 0.5 else 0))
            if rng.random() < priority_noise:
                level = int(rng.integers(3))
            label = category
            if rng.random() < noise:
                label = categories[rng.integers(len(categories))]
            rows.append((text, label, PRIORITY_LEVELS[level]))
            made += 1
    frame = pd.DataFrame(rows, columns=["text", "category", "priority"])
    return frame.sample(frac=1, random_state=seed).reset_index(drop=True)


@dataclass
class Split:
    """Encoded train and test data shared by every experiment."""

    text_train: np.ndarray
    text_test: np.ndarray
    cat_train: np.ndarray
    cat_test: np.ndarray
    pri_train: np.ndarray
    pri_test: np.ndarray
    seq_train: np.ndarray
    seq_test: np.ndarray
    cat_encoder: LabelEncoder
    pri_encoder: LabelEncoder
    tokenizer: Tokenizer

    @property
    def cat_train_onehot(self) -> np.ndarray:
        return to_categorical(self.cat_train, len(self.cat_encoder.classes_))

    @property
    def pri_train_onehot(self) -> np.ndarray:
        return to_categorical(self.pri_train, len(self.pri_encoder.classes_))


def split_and_encode(frame: pd.DataFrame, seed: int = config.SEED) -> Split:
    """Stratified split with no shared sentences, then tokenise and pre pad."""
    cat_encoder, pri_encoder = LabelEncoder(), LabelEncoder()
    y_cat = cat_encoder.fit_transform(frame.category)
    y_pri = pri_encoder.fit_transform(frame.priority)
    x_tr, x_te, c_tr, c_te, p_tr, p_te = train_test_split(
        frame.text.values, y_cat, y_pri, test_size=config.TEST_SIZE, random_state=seed, stratify=y_cat
    )
    tokenizer = Tokenizer(num_words=config.MAX_WORDS, oov_token="<OOV>")
    tokenizer.fit_on_texts(x_tr)

    def encode(texts):
        return pad_sequences(tokenizer.texts_to_sequences(texts), maxlen=config.MAX_LEN, padding="pre")

    return Split(x_tr, x_te, c_tr, c_te, p_tr, p_te, encode(x_tr), encode(x_te),
                 cat_encoder, pri_encoder, tokenizer)
