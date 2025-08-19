# Kaggle-ready: Hepsiburada/HepsiJET Address Matching
# - Türkçe adres normalize
# - Hızlı mod: Hashing(char 3–6) + RidgeClassifier (çok hızlı/az RAM)
# - Kalite modu: TF-IDF (word 1–2 + char 3–6) + LinearSVC
# - Tek-split (holdout) hızlı F1 + submission.csv üretimi

import os, re, time, json
from collections import Counter
from typing import Tuple
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold

from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import RidgeClassifier
from scipy.sparse import hstack, csr_matrix

# =====================
# 0) Kullanıcı ayarları
# =====================
class Args:
    # <- BU 3 YOLU yarışmanın input yoluna göre güncelle
    train = "/kaggle/input/hepsiburada-hackathon-kaggle-etabi/train.csv"
    test  = "/kaggle/input/hepsiburada-hackathon-kaggle-etabi/test.csv"
    out   = "/kaggle/input/hepsiburada-hackathon-kaggle-etabi/sample_submission.csv"

    # Modlar: "hash_ridge" (hızlı/az RAM) veya "tfidf_svc" (daha iyi kalite)
    mode      = "hash_ridge"   # hızlı başlangıç. kalite için: "tfidf_svc"
    folds     = 1              # 1=holdout (en hızlı). >=2 ise KFold
    sample_n  = 80000          # 0=hepsi; hızlı deneme için küçült (ör. 80k)

    # TF-IDF (kalite modu) hiperparamlar
    word_max  = 80000
    char_max  = 80000

    # Hashing (hız modu) hiperparamlar
    hash_nfeat = 2**18         # 262,144 feature (RAM dengeli)
    hash_ngmin = 3
    hash_ngmax = 6

args = Args()

def tprint(msg: str): print(msg, flush=True)
def ensure_dir(path: str): os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

# =====================
# 1) Türkçe normalize
# =====================
def normalize_address(text: str) -> str:
    s = str(text).lower()
    s = re.sub(r"[^\w\s]", " ", s)

    repl = [
        (r"\bmah\b|\bmh\b", "mahalle"),
        (r"\bsk\b|\bsok\b", "sokak"),
        (r"\bcd\b|\bcadd\b", "cadde"),
        (r"\bno\s*[:]?\s*", "no "),
        (r"\bd\s*[:]?\s*", "daire "),
        (r"\bkat\s*[:]?\s*", "kat "),
        (r"\bblv\b|\bbulv\b", "bulvar"),
        (r"\bap\b|\bapt\b", "apartman"),
        (r"\bsit\b|\bsitesi\b", "site"),
    ]
    for rgx, rep in repl:
        s = re.sub(rgx, rep, s)

    # tekrarları kırp
    s = " ".join(dict.fromkeys(s.split()))
    return s.strip()

# =====================
# 2) Vectorizer yardımcıları
# =====================
def build_tfidf_vectorizers(
    word_max=80000, char_max=80000,
    word_ngram=(1,2), char_ngram=(3,6),
    min_df=2, max_df=0.995, char_max_df=0.995
):
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=word_ngram,
        min_df=min_df, max_df=max_df,
        max_features=word_max,
        sublinear_tf=True, dtype=np.float32
    )
    char_vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=char_ngram,
        min_df=min_df, max_df=char_max_df,
        max_features=char_max,
        sublinear_tf=True, dtype=np.float32
    )
    return word_vec, char_vec

def tfidf_features_fit_all(word_vec, char_vec, all_train_texts, test_texts) -> Tuple[csr_matrix, csr_matrix]:
    X_all = hstack([word_vec.fit_transform(all_train_texts),
                    char_vec.fit_transform(all_train_texts)], format="csr").astype(np.float32)
    X_te  = hstack([word_vec.transform(test_texts),
                    char_vec.transform(test_texts)], format="csr").astype(np.float32)
    return X_all, X_te

def build_hashing_vectorizer(ngram=(3,6), n_features=2**18):
    return HashingVectorizer(
        analyzer="char",
        ngram_range=ngram,
        n_features=n_features,
        alternate_sign=False,
        norm="l2",
        dtype=np.float32
    )

def hashing_features(vec, texts: pd.Series) -> csr_matrix:
    return vec.transform(texts.astype(str).values)

# =====================
# 3) Split stratejisi
# =====================
from collections import Counter
def split_frequent_only(y: np.ndarray, val_ratio=0.1, seed=42):
    rng = np.random.RandomState(seed)
    cnt = Counter(y)
    idx = np.arange(len(y))
    cand = idx[[cnt[yy] >= 2 for yy in y]]   # val yalnızca ≥2 görülen sınıf
    n_val = max(1, int(len(y) * val_ratio))
    n_val = min(n_val, len(cand))
    va = rng.choice(cand, size=n_val, replace=False)
    tr_mask = np.ones(len(y), dtype=bool); tr_mask[va] = False
    tr = idx[tr_mask]
    return tr, va

# =====================
# 4) Modeller
# =====================
def train_eval_tfidf_svc(X, y, X_test, texts, test_texts, folds=1, seed=42):
    if folds == 1:
        tr, va = split_frequent_only(y, val_ratio=0.1, seed=seed)
        Xtr, Xva = X[tr], X[va]
        ytr, yva = y[tr], y[va]
        clf = LinearSVC(C=2.0)
        tprint("[SVC] fit...")
        clf.fit(Xtr, ytr)
        pva = clf.predict(Xva)
        f1  = f1_score(yva, pva, average="macro")
        tprint(f"[SVC] Holdout Macro-F1: {f1:.4f}")
        tprint("[SVC] retrain all...")
        clf.fit(X, y)
        pte = clf.predict(X_test)
        return pte, float(f1)

    # KFold (TF-IDF per fold; daha sağlam)
    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    f1s, votes = [], []
    n_classes = int(y.max()) + 1

    for i,(tr_idx, va_idx) in enumerate(kf.split(texts), 1):
        tr_texts = texts.iloc[tr_idx]
        va_texts = texts.iloc[va_idx]; ytr, yva = y[tr_idx], y[va_idx]
        wv, cv = build_tfidf_vectorizers(word_max=args.word_max, char_max=args.char_max)
        Xtr, Xva, Xte = tfidf_features_fit_all(wv, cv, tr_texts, test_texts)  # fit tr+test değil; tr+tr (performans için aşağıdaki gibi de yapabilirsin)
        # NOT: Eğer RAM/time sorun olursa, fit'i sadece tr_texts üzerinde yapıp Xva/Xte için transform uygula.

        clf = LinearSVC(C=2.0)
        tprint(f"[SVC] Fold {i} fit...")
        clf.fit(Xtr, ytr)
        pva = clf.predict(Xva[:len(va_texts)])  # güvenlik (şekil uyumu)
        f1  = f1_score(yva, pva, average="macro")
        f1s.append(f1)
        tprint(f"[SVC] Fold {i} F1: {f1:.4f}")
        votes.append(clf.predict(Xte))

        del Xtr, Xva, Xte, clf

    votes = np.vstack(votes)
    def mode_col(col): return np.bincount(col, minlength=n_classes).argmax()
    pte = np.apply_along_axis(mode_col, 0, votes)
    return pte, float(np.mean(f1s))

def train_eval_hash_ridge(X, y, X_test, folds=1, seed=42):
    if folds == 1:
        tr, va = split_frequent_only(y, val_ratio=0.1, seed=seed)
        Xtr, Xva = X[tr], X[va]
        ytr, yva = y[tr], y[va]
        clf = RidgeClassifier(alpha=1.0)
        tprint("[Ridge] fit...")
        clf.fit(Xtr, ytr)
        pva = clf.predict(Xva)
        f1  = f1_score(yva, pva, average="macro")
        tprint(f"[Ridge] Holdout Macro-F1: {f1:.4f}")
        tprint("[Ridge] retrain all...")
        clf.fit(X, y)
        pte = clf.predict(X_test)
        return pte, float(f1)

    kf = KFold(n_splits=folds, shuffle=True, random_state=seed)
    f1s, votes = [], []
    n_classes = int(y.max()) + 1

    for i,(tr,va) in enumerate(kf.split(X),1):
        tr2, va2 = split_frequent_only(y[va], val_ratio=1.0, seed=seed+i)
        va_keep  = va[va2]
        Xtr, Xva = X[tr], X[va_keep]
        ytr, yva = y[tr], y[va_keep]

        clf = RidgeClassifier(alpha=1.0)
        tprint(f"[Ridge] Fold {i} fit...")
        clf.fit(Xtr, ytr)
        pva = clf.predict(Xva)
        f1  = f1_score(yva, pva, average="macro")
        f1s.append(f1)
        tprint(f"[Ridge] Fold {i} F1: {f1:.4f}")
        votes.append(clf.predict(X_test))

    votes = np.vstack(votes)
    def mode_col(col): return np.bincount(col, minlength=n_classes).argmax()
    pte = np.apply_along_axis(mode_col, 0, votes)
    return pte, float(np.mean(f1s))

# =====================
# 5) Main
# =====================
def main():
    t0 = time.time()
    ensure_dir(args.out)

    # 1) CSV oku
    tprint("[1/5] CSV okunuyor…")
    tr = pd.read_csv(args.train)
    te = pd.read_csv(args.test)
    assert {"address","label"}.issubset(tr.columns), "train.csv: address,label yok!"
    assert {"id","address"}.issubset(te.columns),    "test.csv : id,address yok!"
    tprint(f"   train={tr.shape} test={te.shape}")

    # 2) Normalize
    tprint("[2/5] Normalize…")
    tr["address"] = tr["address"].astype(str).map(normalize_address)
    te["address"] = te["address"].astype(str).map(normalize_address)

    # (Opsiyonel) örnekleme
    if args.sample_n and args.sample_n < len(tr):
        tr = tr.sample(args.sample_n, random_state=42).reset_index(drop=True)
        tprint(f"   örnekleme: n={len(tr)}")

    # 3) Label encode
    le = LabelEncoder()
    y  = le.fit_transform(tr["label"].astype(str).values)

    texts = tr["address"]
    test_texts = te["address"]

    # 4) Özellikler + Eğitim
    tprint(f"[3/5] Eğitim modu: {args.mode}")
    if args.mode == "tfidf_svc":
        wv, cv = build_tfidf_vectorizers(word_max=args.word_max, char_max=args.char_max)
        tprint("   TF-IDF fit (train+test)…")
        # Özellik öğreniminde test'i de kullanmak sızıntı sayılmaz (etiket kullanılmıyor)
        X_all, X_test = tfidf_features_fit_all(wv, cv, texts, test_texts)
        tprint(f"   şekiller: X_all={X_all.shape} X_test={X_test.shape}")
        pte_ids, score = train_eval_tfidf_svc(X_all, y, X_test, texts, test_texts, folds=args.folds)
    else:
        tprint("   Hashing transform (fit yok, çok hızlı)…")
        hv = build_hashing_vectorizer(ngram=(args.hash_ngmin,args.hash_ngmax), n_features=args.hash_nfeat)
        X = hashing_features(hv, texts)
        X_test = hashing_features(hv, test_texts)
        tprint(f"   şekiller: X={X.shape} X_test={X_test.shape}")
        pte_ids, score = train_eval_hash_ridge(X, y, X_test, folds=args.folds)

    # 5) Submission + rapor
    tprint("[4/5] Submission yazılıyor…")
    sub = pd.DataFrame({"id": te["id"], "label": le.inverse_transform(pte_ids)})
    sub.to_csv(args.out, index=False)
    tprint(f"   ✓ {args.out}")

    tprint("[5/5] Rapor yazılıyor…")
    with open("score.txt", "w", encoding="utf-8") as f:
        f.write(f"macro_f1: {score:.4f}\n")
    with open("report.json", "w", encoding="utf-8") as f:
        json.dump({
            "macro_f1": float(score),
            "mode": args.mode,
            "folds": args.folds,
            "sample_n": int(args.sample_n)
        }, f, indent=2, ensure_ascii=False)

    tprint(f"✓ Bitti. elapsed={time.time()-t0:.1f}s")

# Çalıştır
main()
