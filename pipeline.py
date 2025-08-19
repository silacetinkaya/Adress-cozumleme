# pipeline.py

import pandas as pd
import numpy as np
import re
import argparse
from sklearn.model_selection import KFold
from sklearn.linear_model import SGDClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from scipy.sparse import hstack
from joblib import dump
import os
from sklearn.preprocessing import LabelEncoder
from collections import Counter
from sklearn.svm import LinearSVC

# Türkçe adresler için normalize edici fonksiyon
def normalize_address(text):
    text = str(text).lower()
    # Noktalama ve özel karakterleri temizle
    text = re.sub(r"[^\w\s]", " ", text)

    # Kısaltmaları aç
    replace_dict = {
        r"\bmah\b|\bmh\b": "mahalle",
        r"\bsk\b|\bsok\b": "sokak",
        r"\bcd\b|\bcadd\b": "cadde",
        r"\bno\s*:?": "no ",
        r"\bd\s*:?": "daire ",
        r"\bkat\s*:?": "kat "
    }
    for k, v in replace_dict.items():
        text = re.sub(k, v, text)

    # Tekrar eden kelimeleri sil (örn. "ankara ankara" → "ankara")
    text = " ".join(dict.fromkeys(text.split()))
    return text.strip()

# TF-IDF vektörleştiriciyi hazırla
def get_vectorizers():
    word_vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.995,
        max_features=80000,
        sublinear_tf=True,
        dtype=np.float32
    )
    char_vectorizer = TfidfVectorizer(
        analyzer="char",          # char_wb yerine char
        ngram_range=(3, 6),
        min_df=2,
        max_df=0.995,
        max_features=80000,
        sublinear_tf=True,
        dtype=np.float32
    )
    return word_vectorizer, char_vectorizer

def get_features(word_vectorizer, char_vectorizer, texts):
    word_features = word_vectorizer.transform(texts)
    char_features = char_vectorizer.transform(texts)
    return hstack([word_features, char_features])

def split_frequent_only(X, y, val_ratio=0.1, seed=42):
    """Validasyonu yalnızca frekansı >= 2 olan sınıflardan oluşturur."""
    rng = np.random.RandomState(seed)
    counts = Counter(y)
    keep_idx = np.array([counts[yy] >= 2 for yy in y])
    idx_all = np.arange(len(y))

    # valid adayları (sık sınıflar)
    cand = idx_all[keep_idx]
    n_val = max(1, int(len(y) * val_ratio))
    n_val = min(n_val, len(cand))  # güvenlik

    val_idx = rng.choice(cand, size=n_val, replace=False)
    train_mask = np.ones(len(y), dtype=bool)
    train_mask[val_idx] = False
    train_idx = idx_all[train_mask]
    return train_idx, val_idx

def train_and_evaluate(X, y, X_test, n_splits=1, n_classes=None):
    # n_splits=1 ise KFold yerine tek split (yukarıdaki fonksiyonla)
    if n_splits == 1:
        tr_idx, val_idx = split_frequent_only(X, y, val_ratio=0.1, seed=42)
        X_train, X_val = X[tr_idx], X[val_idx]
        y_train, y_val = y[tr_idx], y[val_idx]

        model = LinearSVC(C=2.0)
        print("Model fit başlıyor...")
        model.fit(X_train, y_train)
        print("Model fit bitti!")

        val_preds = model.predict(X_val)
        fold_f1 = f1_score(y_val, val_preds, average="macro")
        print(f"Holdout Macro-F1: {fold_f1:.4f}")
        # Tüm train ile tekrar eğit → test tahmini üret
        model.fit(X, y)
        test_preds = model.predict(X_test)
        return test_preds, fold_f1

    else:
        if n_classes is None:
            n_classes = int(y.max()) + 1
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        f1_scores = []
        test_votes = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(X), 1):
            # validasyonda tekil sınıfları filtrele
            tr2, va2 = split_frequent_only(X[val_idx], y[val_idx], val_ratio=1.0, seed=fold)
            # va2 şu anda val bloğu içindeki indeksler; global indekslere çevir
            val_keep = val_idx[va2]

            X_train, X_val = X[train_idx], X[val_keep]
            y_train, y_val = y[train_idx], y[val_keep]

            print(f"\n--- Fold {fold} ---")
            model = LinearSVC(C=2.0)
            model.fit(X_train, y_train)
            val_preds = model.predict(X_val)
            f1 = f1_score(y_val, val_preds, average="macro")
            print(f"Fold {fold} Macro-F1: {f1:.4f}")
            f1_scores.append(f1)

            test_votes.append(model.predict(X_test))

        # majority vote (minlength ile güvenli)
        test_votes = np.vstack(test_votes)  # (folds, n_test)
        def _mode_col(col):
            return np.bincount(col, minlength=n_classes).argmax()
        test_preds = np.apply_along_axis(_mode_col, 0, test_votes)

        avg_f1 = float(np.mean(f1_scores))
        print(f"\n✅ OOF Macro-F1 (filtered): {avg_f1:.4f}")
        return test_preds, avg_f1

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train.csv")
    parser.add_argument("--test", default="data/test.csv")
    parser.add_argument("--out", default="submission.csv")
    parser.add_argument("--sample_n", type=int, default=150000)  # daha büyük örnek
    parser.add_argument("--folds", type=int, default=1)          # hızlı holdout
    args = parser.parse_args()

    print("📥 Veriler yükleniyor...")
    train_df = pd.read_csv(args.train)
    test_df  = pd.read_csv(args.test)

    print("🔄 Adresler normalize ediliyor...")
    train_df["address"] = train_df["address"].astype(str).apply(normalize_address)
    test_df["address"]  = test_df["address"].astype(str).apply(normalize_address)

    # Hızlı deneme için örnekleme (0 → tüm veri)
    if args.sample_n and args.sample_n < len(train_df):
        train_df = train_df.sample(args.sample_n, random_state=42).reset_index(drop=True)
        print(f"🔎 Örnekleme: n={len(train_df)}")

    le = LabelEncoder()
    y = le.fit_transform(train_df["label"].astype(str).values)
    n_classes = len(le.classes_)

    # TF-IDF'i train+test birlikte fit etmek validasyon sızıntısı değildir (özellik çıkarımı).
    all_texts = pd.concat([train_df["address"], test_df["address"]], axis=0)

    print("🔠 TF-IDF vectorizer fit ediliyor...")
    word_vectorizer, char_vectorizer = get_vectorizers()
    word_vectorizer.fit(all_texts)
    char_vectorizer.fit(all_texts)

    X      = get_features(word_vectorizer, char_vectorizer, train_df["address"])
    X_test = get_features(word_vectorizer, char_vectorizer, test_df["address"])
    print(f"[INFO] X={X.shape} X_test={X_test.shape}")

    print("🏋️ Model eğitiliyor ve değerlendiriliyor...")
    test_pred_ids, score = train_and_evaluate(X, y, X_test, n_splits=args.folds, n_classes=n_classes)

    # Çıktı
    preds = le.inverse_transform(test_pred_ids)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    submission = pd.DataFrame({"id": test_df["id"], "label": preds})
    submission.to_csv(args.out, index=False)
    print(f"✅ Submission kaydedildi → {args.out}")

    with open("score.txt", "w") as f:
        f.write(f"Macro-F1: {score:.4f}\n")

if __name__ == "__main__":
    main()
