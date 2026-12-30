import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path("data")
SUBMISSION_PATH = Path("submission.parquet")
SEED = 42


def extract_stylometric_features(texts: pd.Series) -> np.ndarray:
    """Compute lightweight linguistic and formatting cues per text."""
    features = []
    for text in texts.fillna("").astype(str):
        char_len = len(text) + 1
        words = text.split()
        word_count = len(words) + 1
        sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
        sent_count = len(sentences) + 1

        avg_word_len = sum(len(w) for w in words) / word_count
        avg_sent_len = word_count / sent_count
        type_token_ratio = len(set(w.lower() for w in words)) / word_count

        upper_ratio = sum(1 for c in text if c.isupper()) / char_len
        digit_ratio = sum(1 for c in text if c.isdigit()) / char_len
        punct_ratio = len(re.findall(r"[,;:\-\(\)\"\'\!\?]", text)) / char_len
        newline_ratio = text.count("\n") / char_len
        bullet_count = len(re.findall(r"(?m)^\s*([-*•]|\d+\.)\s+", text))

        features.append([
            np.log1p(char_len),
            np.log1p(word_count),
            avg_word_len,
            avg_sent_len,
            type_token_ratio,
            upper_ratio,
            digit_ratio,
            punct_ratio,
            newline_ratio,
            bullet_count,
        ])
    return np.array(features, dtype=np.float32)


def main() -> None:
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    sub_df = pd.read_parquet(DATA_DIR / "sample_submission.parquet")

    id_col = sub_df.columns[0]
    target_cols = list(sub_df.columns[1:])
    text_col = [c for c in test_df.columns if c != id_col][0]

    # Handle either single target column or one-hot columns in train.csv
    if len(target_cols) == 1 and target_cols[0] in train_df.columns:
        y = train_df[target_cols[0]].values
        classes = np.sort(np.unique(y))
        y_idx = np.searchsorted(classes, y)
    elif all(c in train_df.columns for c in target_cols):
        y_idx = np.argmax(train_df[target_cols].values, axis=1)
        classes = np.array(target_cols)
    else:
        target_col = [c for c in train_df.columns if c not in test_df.columns][0]
        y = train_df[target_col].values
        classes = np.array(target_cols)
        class_to_idx = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([class_to_idx[val] for val in y])

    print(f"Loaded {len(train_df)} train rows | {len(classes)} classes | Text col: '{text_col}'")

    # 1. Stylometric features
    X_train_style = extract_stylometric_features(train_df[text_col])
    X_test_style = extract_stylometric_features(test_df[text_col])

    scaler = StandardScaler()
    X_train_style = csr_matrix(scaler.fit_transform(X_train_style))
    X_test_style = csr_matrix(scaler.transform(X_test_style))

    # 2. Word + Char TF-IDF features
    word_vec = TfidfVectorizer(ngram_range=(1, 2), max_features=40000, sublinear_tf=True)
    char_vec = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=40000, sublinear_tf=True)

    X_train_word = word_vec.fit_transform(train_df[text_col].fillna(""))
    X_test_word = word_vec.transform(test_df[text_col].fillna(""))

    X_train_char = char_vec.fit_transform(train_df[text_col].fillna(""))
    X_test_char = char_vec.transform(test_df[text_col].fillna(""))

    X_train = hstack([X_train_word, X_train_char, X_train_style * 0.1]).tocsr()
    X_test = hstack([X_test_word, X_test_char, X_test_style * 0.1]).tocsr()

    # 3. 5-Fold Stratified Cross-Validation
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof_preds = np.zeros((len(train_df), len(classes)), dtype=np.float64)
    test_preds = np.zeros((len(test_df), len(classes)), dtype=np.float64)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_train, y_idx, groups = train_df["prompt_id"]), 1):
        clf = LogisticRegression(C = 0.3, max_iter=3000, class_weight = "balanced")
        clf.fit(X_train[tr_idx], y_idx[tr_idx])

        oof_preds[va_idx] = clf.predict_proba(X_train[va_idx])
        test_preds += clf.predict_proba(X_test) / skf.n_splits

        fold_loss = log_loss(y_idx[va_idx], oof_preds[va_idx])
        print(f"Fold {fold} Log-Loss: {fold_loss:.5f}")

    cv_loss = log_loss(y_idx, oof_preds)
    print(f"\n>>> Overall 5-Fold OOF Log-Loss: {cv_loss:.5f}")
    print("Balanced accuracy:", balanced_accuracy_score(y_idx, oof_preds.argmax(axis=1)))

    # for w in [0, 0.1, 1]:  # style feature weight
    #     X = hstack([X_train_word, X_train_char, X_train_style * w]).tocsr()
    #     for C in [0.3, 1, 2]:
    #         pred = np.zeros(len(y_idx), dtype=int)
    #         for tr, va in skf.split(X, y_idx, groups=train_df["prompt_id"]):
    #             clf = LogisticRegression(C=C, max_iter=3000, class_weight="balanced")
    #             pred[va] = clf.fit(X[tr], y_idx[tr]).predict(X[va])
    #         print(w, C, round(balanced_accuracy_score(y_idx, pred), 4))

    # 4. Save submission
    submission = pd.DataFrame({
        id_col: test_df[id_col],
        "model": classes[test_preds.argmax(axis=1)],
    })
    submission.to_parquet(SUBMISSION_PATH, index=False)
    print(f"Saved submission to {SUBMISSION_PATH} ({submission.shape})")


if __name__ == "__main__":
    main()
