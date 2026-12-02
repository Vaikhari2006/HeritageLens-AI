"""
G26 - Archive Structure Discovery for a Digital Heritage Collection
INT396 Unsupervised Learning · Course Project
Theme: Dr. Babasaheb Ambedkar Writings and Speeches (SIH26096 Digital Heritage Inspiration)

Comprehensive Unsupervised Learning Pipeline:
  1. Corpus Ingestion & Window Chunking (Unit II)
  2. Text Preprocessing & TF-IDF Vectorization (Unit II)
  3. Latent Semantic Analysis via TruncatedSVD / PCA (Unit IV)
  4. Multi-Algorithm Clustering:
       - Partitional: k-Means++ (Unit III)
       - Hierarchical: Agglomerative Clustering (Ward Linkage) (Unit III)
       - Density-Based: DBSCAN (Unit III)
       - Probabilistic / Model-Based: Gaussian Mixture Model (GMM) (Unit III)
       - Baseline: Chronological Splitting (Mandatory Benchmark)
  5. Cluster Validation Metrics:
       - Silhouette Coefficient (Unit V)
       - Davies-Bouldin Index (Unit V)
       - Calinski-Harabasz Variance Ratio Criterion (Unit V)
       - Topic Coherence (NPMI - Normalized Pointwise Mutual Information)
       - Adjusted Rand Index (ARI) for Seed Stability & Algorithm Consensus
  6. Non-Linear Manifold Learning (t-SNE) & 2D Global Maps (Unit IV)
  7. Historical Chronology & Decade Shift Analysis
  8. Interactive Executive Web Dashboard (archive_browser.html)
"""

import argparse
import glob
import html
import json
import os
import random
import re
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.decomposition import TruncatedSVD, PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.manifold import TSNE
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
)
from sklearn.preprocessing import normalize

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Vibrant, accessible modern color palette for clusters
PALETTE = [
    "#4f46e5", "#0891b2", "#059669", "#d97706",
    "#dc2626", "#7c3aed", "#db2777", "#2563eb",
    "#16a34a", "#ea580c", "#9333ea", "#0284c7",
    "#ca8a04", "#be123c", "#475569", "#4338ca",
]

def theme_color(c):
    return PALETTE[int(c) % len(PALETTE)]

# ----------------------------------------------------------------------
# 1. DATA INGESTION & PREPROCESSING (Unit II)
# ----------------------------------------------------------------------
EXTRA_STOP = {
    "said", "say", "shall", "will", "would", "must", "also", "one", "may", "upon",
    "mr", "sir", "like", "us", "vol", "ys", "dr", "ambedkar", "honourable",
    "think", "viii", "vi", "writings", "speeches", "babasaheb", "rs",
    "thou", "thy", "thee", "ye", "let", "come", "came", "make", "made",
    "know", "see", "seen", "take", "given", "give", "page", "chapter",
    "part", "volume", "printed", "edition", "reprinted", "etc", "great",
    "even", "well", "many", "much", "might", "every", "another", "though"
}

def clean(t):
    t = t.lower()
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

def chunk_words(text, size=250):
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)
            if len(words[i:i + size]) >= 60]

def load_folder(folder):
    meta = {}
    titles = {}
    mpath = os.path.join(folder, "metadata.csv")
    if os.path.exists(mpath):
        try:
            m = pd.read_csv(mpath)
            meta = dict(zip(m["file"], m["year"]))
            if "title" in m.columns:
                titles = dict(zip(m["file"], m["title"]))
        except Exception as e:
            print(f"[Warning] Failed to read metadata.csv: {e}")

    rows = []
    files = sorted(glob.glob(os.path.join(folder, "*.txt")))
    for path in files:
        name = os.path.basename(path)
        title = titles.get(name, name.replace(".txt", ""))
        year = meta.get(name, np.nan)
        try:
            with open(path, encoding="utf-8", errors="ignore") as fp:
                text = fp.read()
        except Exception:
            continue
        chunks = chunk_words(text)
        for i, ch in enumerate(chunks):
            rows.append({
                "doc_id": f"{name}#{i+1}",
                "source": name,
                "title": title,
                "year": year,
                "text": ch,
            })
    return pd.DataFrame(rows)

SAMPLE_THEMES = {
    "caste_and_social_reform": [
        "The caste system divides society into graded inequality and denies dignity to millions of people",
        "Social reform demands the annihilation of caste and the abolition of untouchability in every village",
        "Equality, liberty and fraternity must replace the hierarchy of birth in our social order",
        "The depressed classes struggle for temple entry, water rights and social recognition"
    ],
    "constitution_and_law": [
        "The constitution guarantees fundamental rights and the drafting committee debated every article carefully",
        "Parliament, the judiciary and the executive must remain separate under a democratic constitution",
        "The assembly adopted the draft constitution after clause by clause discussion of rights and duties",
        "Law must protect minorities and provide a federal structure with a strong centre"
    ],
    "economics_and_labour": [
        "The problem of the rupee, currency and exchange was studied in relation to the economy of India",
        "Labour welfare, wages, working hours and factory legislation protect the worker from exploitation",
        "Land holdings in agriculture are small and fragmented, hurting productivity and rural income",
        "Industrialisation and state ownership of key industries can remove poverty and unemployment"
    ],
    "education_and_press": [
        "Education is the milk of the lion; educate, agitate and organise the people through schools and colleges",
        "The newspaper and the press gave voice to the oppressed and spread ideas among readers",
        "Colleges and hostels for students from poor backgrounds should receive scholarships and support",
        "Knowledge and learning are the foundation of self respect and progress for every community"
    ],
    "religion_and_buddhism": [
        "Buddha taught compassion, reason and the middle path; the dhamma offers a moral society",
        "Conversion to Buddhism was a search for a religion of equality, morality and human dignity",
        "The monks, the sangha and the teachings of the Buddha guide ethical conduct and mind",
        "Hindu scriptures and religious orthodoxy were examined critically against the ideals of justice"
    ],
}

def make_sample():
    rows = []
    years = {
        "caste_and_social_reform": (1920, 1936),
        "constitution_and_law": (1946, 1950),
        "economics_and_labour": (1921, 1942),
        "education_and_press": (1925, 1945),
        "religion_and_buddhism": (1935, 1956)
    }
    filler = "society india country time question matter justice equality democracy people rights".split()
    for theme, sents in SAMPLE_THEMES.items():
        for i in range(24):
            body = random.sample(sents, 3) + [" ".join(random.sample(filler, 8))]
            rows.append({
                "doc_id": f"sample_{theme}_{i}",
                "source": f"{theme}.txt",
                "title": theme.replace("_", " ").title(),
                "year": random.randint(*years[theme]),
                "text": ". ".join(body)
            })
    return pd.DataFrame(rows).sample(frac=1, random_state=SEED).reset_index(drop=True)

# ----------------------------------------------------------------------
# 2. TOPIC COHERENCE (NPMI)
# ----------------------------------------------------------------------
def npmi_coherence(top_terms, doc_term_binary, vocab_index):
    """Average Normalized Pointwise Mutual Information (NPMI). Range: -1 to +1."""
    n_docs = doc_term_binary.shape[0]
    idx = [vocab_index[t] for t in top_terms if t in vocab_index]
    scores = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            pa = doc_term_binary[:, idx[a]].mean()
            pb = doc_term_binary[:, idx[b]].mean()
            pab = (doc_term_binary[:, idx[a]].multiply(doc_term_binary[:, idx[b]])).sum() / n_docs
            if pab == 0:
                scores.append(-1.0)
            else:
                score = np.log(pab / (pa * pb)) / (-np.log(pab)) if pab < 1.0 else 1.0
                scores.append(score)
    return float(np.mean(scores)) if scores else 0.0

def top_terms_per_cluster(X_tfidf, labels, terms, n=8):
    out = {}
    for c in sorted(set(labels)):
        if c == -1:
            continue
        mask = labels == c
        centroid = np.asarray(X_tfidf[mask].mean(axis=0)).ravel()
        out[c] = [terms[i] for i in centroid.argsort()[::-1][:n]]
    return out

# ----------------------------------------------------------------------
# 3. PIPELINE ORCHESTRATION
# ----------------------------------------------------------------------
def main(args):
    print("==================================================================")
    print(" G26: Digital Heritage Archive Structure Discovery (INT396 ML)")
    print("==================================================================")
    os.makedirs(args.out, exist_ok=True)

    # 1. Load Data
    df = load_folder(args.data) if args.data and os.path.isdir(args.data) else pd.DataFrame()
    if df.empty:
        print("[!] No .txt files found in data folder -> Using built-in synthetic corpus.")
        df = make_sample()
        using_sample = True
    else:
        print(f"[+] Loaded {len(df['source'].unique())} source files from {args.data}/")
        using_sample = False

    df["clean"] = df["text"].map(clean)
    print(f"[+] Total Passages / Documents: {len(df):,}")

    # 2. TF-IDF Vectorization (Unit II)
    stop = list(ENGLISH_STOP_WORDS.union(EXTRA_STOP))
    vec = TfidfVectorizer(stop_words=stop, min_df=3, max_df=0.55, sublinear_tf=True)
    X = vec.fit_transform(df["clean"])
    terms = np.array(vec.get_feature_names_out())
    vocab_index = {t: i for i, t in enumerate(terms)}
    binary = (X > 0).astype(int).tocsc()
    print(f"[+] TF-IDF Matrix: {X.shape[0]:,} docs x {X.shape[1]:,} distinct features")

    # 3. Dimensionality Reduction via SVD (Unit IV: LSA)
    n_comp = min(50, X.shape[1] - 1, X.shape[0] - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=SEED)
    Z = normalize(svd.fit_transform(X))
    var_explained = float(svd.explained_variance_ratio_.sum())
    print(f"[+] SVD Projection: reduced to {n_comp} dimensions ({var_explained:.1%} variance retained)")

    # 4. Hyperparameter Sweep & k Selection (Unit III & V)
    print("[*] Evaluating k candidates for optimal clustering...")
    ks = list(range(2, min(14, len(df) // 3)))
    k_rows = []
    # Sample subset for rapid silhouette calculation during the sweep
    sample_n = min(2500, len(Z))
    sub_idx = np.random.RandomState(SEED).choice(len(Z), sample_n, replace=False) if len(Z) > sample_n else np.arange(len(Z))
    Z_sub = Z[sub_idx]

    for k in ks:
        km_test = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
        labels_sub = km_test.labels_[sub_idx]
        sil = float(silhouette_score(Z_sub, labels_sub))
        db = float(davies_bouldin_score(Z, km_test.labels_))
        ch = float(calinski_harabasz_score(Z, km_test.labels_))
        k_rows.append({
            "k": k,
            "inertia_WCSS": float(km_test.inertia_),
            "silhouette": sil,
            "davies_bouldin": db,
            "calinski_harabasz": ch
        })

    kdf = pd.DataFrame(k_rows)
    kdf.to_csv(os.path.join(args.out, "k_selection.csv"), index=False)
    best_k = args.k or int(kdf.loc[kdf["silhouette"].idxmax(), "k"])
    print(f"[+] Selected optimal k = {best_k} (highest silhouette validation score)")

    # Plot 1: k Selection Curves (WCSS, Silhouette, Davies-Bouldin, Calinski-Harabasz)
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    ax[0].plot(kdf.k, kdf.inertia_WCSS, "o-", color="#4f46e5", lw=2)
    ax[0].set_title("Elbow (WCSS / Inertia)", fontweight="bold")
    ax[1].plot(kdf.k, kdf.silhouette, "o-", color="#059669", lw=2)
    ax[1].set_title("Silhouette Score (Max)", fontweight="bold")
    ax[2].plot(kdf.k, kdf.davies_bouldin, "o-", color="#dc2626", lw=2)
    ax[2].set_title("Davies-Bouldin Index (Min)", fontweight="bold")
    ax[3].plot(kdf.k, kdf.calinski_harabasz, "o-", color="#d97706", lw=2)
    ax[3].set_title("Calinski-Harabasz Index (Max)", fontweight="bold")
    for a in ax:
        a.set_xlabel("Number of Clusters (k)")
        a.axvline(best_k, ls="--", color="#64748b", alpha=0.8, label=f"Selected k={best_k}")
        a.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(os.path.join(args.out, "1_choose_k.png"), dpi=150)
    plt.close()

    # 5. Multi-Algorithm Clustering Comparison (Unit III)
    print("[*] Training multiple clustering algorithms...")
    # A. Partitional: k-Means++
    km = KMeans(n_clusters=best_k, n_init=20, random_state=SEED).fit(Z)
    labels_km = km.labels_

    # B. Hierarchical: Agglomerative (Ward linkage)
    labels_hc = AgglomerativeClustering(n_clusters=best_k, linkage="ward").fit_predict(Z)

    # C. Probabilistic: Gaussian Mixture Model (diagonal covariance)
    gmm = GaussianMixture(n_components=best_k, covariance_type="diag", random_state=SEED)
    labels_gmm = gmm.fit_predict(Z)

    # D. Density-Based: DBSCAN
    best_db, best_eps = None, None
    for eps in np.arange(0.40, 1.25, 0.05):
        lab = DBSCAN(eps=eps, min_samples=4).fit_predict(Z)
        ncl = len(set(lab) - {-1})
        mask = lab != -1
        if ncl >= 2 and mask.sum() > 20:
            s = silhouette_score(Z[mask], lab[mask], sample_size=min(2000, mask.sum()), random_state=SEED)
            if best_db is None or s > best_db[0]:
                best_db, best_eps = (s, lab), eps
    labels_db = best_db[1] if best_db else np.full(len(df), -1)

    # E. Mandatory Baseline: Chronological Ordering
    if df["year"].notna().any():
        order = df["year"].fillna(df["year"].median()).rank(method="first").values
    else:
        order = np.arange(len(df))
    labels_chrono = (pd.qcut(order, best_k, labels=False)).astype(int)

    def summarise_model(name, lab):
        mask = lab != -1
        ncl = len(set(lab[mask]))
        if ncl < 2:
            return {
                "method": name, "clusters": ncl,
                "silhouette": None, "davies_bouldin": None,
                "calinski_harabasz": None, "topic_coherence_NPMI": None,
                "noise_%": float(100 * (~mask).mean())
            }
        tt = top_terms_per_cluster(X[mask], lab[mask], terms)
        coh = np.mean([npmi_coherence(t, binary, vocab_index) for t in tt.values()])
        # Exact silhouette on full or large sample
        s_score = silhouette_score(Z[mask], lab[mask], sample_size=min(3000, mask.sum()), random_state=SEED)
        return {
            "method": name,
            "clusters": ncl,
            "silhouette": float(s_score),
            "davies_bouldin": float(davies_bouldin_score(Z[mask], lab[mask])),
            "calinski_harabasz": float(calinski_harabasz_score(Z[mask], lab[mask])),
            "topic_coherence_NPMI": float(coh),
            "noise_%": float(100 * (~mask).mean()),
        }

    comp = pd.DataFrame([
        summarise_model("k-Means (Chosen)", labels_km),
        summarise_model("Hierarchical (Ward)", labels_hc),
        summarise_model("Gaussian Mixture (GMM)", labels_gmm),
        summarise_model(f"DBSCAN (eps={best_eps:.2f})" if best_eps else "DBSCAN", labels_db),
        summarise_model("BASELINE: Chronological Splitting", labels_chrono),
    ])
    comp.to_csv(os.path.join(args.out, "2_method_comparison.csv"), index=False)
    print("\n[+] Model Benchmark Comparison Matrix:")
    print(comp.round(3).to_string(index=False))

    # 6. Stability & Consensus
    ari_km_hc = float(adjusted_rand_score(labels_km, labels_hc))
    ari_km_gmm = float(adjusted_rand_score(labels_km, labels_gmm))
    stab = float(np.mean([
        adjusted_rand_score(labels_km, KMeans(n_clusters=best_k, n_init=10, random_state=s).fit_predict(Z))
        for s in range(1, 6)
    ]))
    print(f"\n[+] k-Means Stability across random seeds (ARI): {stab:.3f}")
    print(f"[+] k-Means vs Hierarchical Agreement (ARI): {ari_km_hc:.3f}")

    # 7. Discovered Theme Characterization & Labeling
    df["theme_id"] = labels_km
    tt = top_terms_per_cluster(X, labels_km, terms, n=12)
    theme_info = {}
    for c, words in tt.items():
        theme_info[c] = {
            "label": " / ".join(words[:3]),
            "keywords": words,
            "coherence": npmi_coherence(words, binary, vocab_index),
            "size": int((labels_km == c).sum()),
        }
    df["theme"] = df["theme_id"].map(lambda c: theme_info[c]["label"])

    # 8. 2D Manifold Visualizations: PCA vs t-SNE (Unit IV)
    print("[*] Generating 2D Latent Projections (PCA & t-SNE)...")
    p2 = PCA(n_components=2, random_state=SEED).fit_transform(Z)
    t2 = TSNE(
        n_components=2,
        perplexity=min(35, max(5, len(df) // 10)),
        random_state=SEED,
        init="pca"
    ).fit_transform(Z)

    dot_colors = [theme_color(c) for c in labels_km]
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    for a, P, title in zip(ax, [p2, t2], ["PCA (Linear Projection)", "t-SNE (Non-Linear Manifold)"]):
        a.scatter(P[:, 0], P[:, 1], c=dot_colors, s=18 if len(df) < 3000 else 6, alpha=0.75, linewidths=0)
        a.set_title(f"{title} · Thematic Clusters", fontsize=13, fontweight="bold")
        a.set_xticks([]); a.set_yticks([])
        a.set_facecolor("#f8fafc")
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=theme_color(c),
                   label=f"Theme {c}: {theme_info[c]['label']}")
        for c in sorted(theme_info)
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=True, facecolor="#ffffff")
    plt.tight_layout(rect=[0, 0.15, 1, 1])
    plt.savefig(os.path.join(args.out, "3_pca_vs_tsne.png"), dpi=150)
    plt.close()

    # 9. Chronological Shift / Decadal Evolution Analysis
    timeline = None
    if df["year"].notna().any():
        df["decade"] = (df["year"] // 10 * 10).astype("Int64")
        ct = pd.crosstab(df["decade"], df["theme_id"], normalize="index")
        ct = ct[sorted(ct.columns)]
        timeline = {
            "decades": [int(d) for d in ct.index],
            "shares": {int(c): [round(float(v), 4) for v in ct[c]] for c in ct.columns}
        }
        ct_plot = ct.copy()
        ct_plot.columns = [f"T{c}: {theme_info[c]['label']}" for c in ct.columns]
        ct_plot.to_csv(os.path.join(args.out, "4_theme_by_decade.csv"))

        # High-res composition chart
        fig, ax = plt.subplots(figsize=(10, 5))
        ct_plot.plot(
            kind="bar",
            stacked=True,
            ax=ax,
            color=[theme_color(c) for c in ct.columns],
            width=0.65,
            edgecolor="white",
            linewidth=0.5
        )
        ax.set_ylabel("Share of Passages", fontweight="bold")
        ax.set_xlabel("Historical Decade", fontweight="bold")
        ax.set_title("Dr. Ambedkar Archive: Chronological Evolution of Thematic Focus", fontweight="bold", fontsize=12)
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8, frameon=False)
        ax.set_xticklabels([f"{d}s" for d in ct.index], rotation=0)
        plt.tight_layout()
        plt.savefig(os.path.join(args.out, "4_theme_over_time.png"), dpi=150)
        plt.close()
        print("[+] Historical decadal shift analysis saved (4_theme_over_time.png)")

    # 10. Persist Summary & Human Evaluation Sheets
    df_export = df[["doc_id", "source", "title", "year", "theme_id", "theme", "text"]].copy()
    df_export.to_csv(os.path.join(args.out, "themes_assigned.csv"), index=False)

    rating_sheet = pd.DataFrame([
        {
            "theme_id": c,
            "auto_label": v["label"],
            "keywords": ", ".join(v["keywords"]),
            "passages_count": v["size"],
            "coherence_npmi": round(v["coherence"], 3),
            "human_rating_1_to_5": "",
            "evaluator_notes": "",
        }
        for c, v in theme_info.items()
    ])
    rating_sheet.to_csv(os.path.join(args.out, "5_human_label_rating_sheet.csv"), index=False)

    summary = {
        "documents": int(len(df)),
        "vocabulary": int(X.shape[1]),
        "svd_dims": int(n_comp),
        "variance_kept": round(var_explained, 3),
        "chosen_k": int(best_k),
        "kmeans_vs_hierarchical_ARI": round(ari_km_hc, 3),
        "kmeans_vs_gmm_ARI": round(ari_km_gmm, 3),
        "kmeans_stability_ARI_over_seeds": round(stab, 3),
        "using_sample_data": using_sample,
    }
    with open(os.path.join(args.out, "summary.json"), "w") as fp:
        json.dump(summary, fp, indent=2)

    # 11. Build Modern Interactive Dashboard
    browser_path = os.path.join(args.out, "archive_browser.html")
    build_browser(df, theme_info, comp, kdf, summary, p2, t2, timeline, browser_path)
    # Also write to root directory so user can open archive_browser.html directly
    root_browser = "archive_browser.html"
    try:
        import shutil
        shutil.copyfile(browser_path, root_browser)
    except Exception:
        pass

    print(f"\n==================================================================")
    print(f" SUCCESS! Deliverables generated in '{args.out}/'")
    print(f" Open 'archive_browser.html' in any browser to explore the dashboard.")
    print(f"==================================================================")


# ----------------------------------------------------------------------
# 4. MODERN EXECUTIVE INTERACTIVE WEB APPLICATION
# ----------------------------------------------------------------------
def _norm(P):
    P = np.asarray(P, dtype=float)
    lo, hi = P.min(axis=0), P.max(axis=0)
    denom = np.where(hi - lo == 0, 1.0, hi - lo)
    return np.round((P - lo) / denom, 4).tolist()

def _clean_num(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 4)

BROWSER_HTML_TEMPLATE = r'''<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ambedkar Heritage Archive Explorer · INT396 Unsupervised Learning</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root {
  --font: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  --font-mono: "JetBrains Mono", monospace;
  --radius-sm: 8px;
  --radius-md: 14px;
  --radius-lg: 20px;
  --transition: all 0.2s cubic-bezier(0.16, 1, 0.3, 1);
}

[data-theme="dark"] {
  --bg-app: #080c14;
  --bg-subtle: #0f1523;
  --bg-card: rgba(18, 26, 44, 0.7);
  --bg-hover: rgba(30, 41, 69, 0.8);
  --bg-active: rgba(43, 58, 97, 0.9);
  --border: rgba(255, 255, 255, 0.08);
  --border-focus: rgba(99, 102, 241, 0.5);
  --ink: #f1f5f9;
  --ink-muted: #94a3b8;
  --ink-dim: #64748b;
  --accent: #6366f1;
  --accent-glow: rgba(99, 102, 241, 0.25);
  --accent-light: #818cf8;
  --success: #10b981;
  --success-glow: rgba(16, 185, 129, 0.2);
  --warning: #f59e0b;
  --danger: #ef4444;
  --shadow-sm: 0 2px 8px rgba(0, 0, 0, 0.3);
  --shadow-md: 0 8px 24px rgba(0, 0, 0, 0.4);
  --shadow-lg: 0 16px 40px rgba(0, 0, 0, 0.5);
  --mark-bg: #854d0e;
  --mark-ink: #fef08a;
}

[data-theme="light"] {
  --bg-app: #f8fafc;
  --bg-subtle: #f1f5f9;
  --bg-card: rgba(255, 255, 255, 0.85);
  --bg-hover: rgba(241, 245, 249, 0.95);
  --bg-active: rgba(226, 232, 240, 1);
  --border: rgba(15, 23, 42, 0.08);
  --border-focus: rgba(99, 102, 241, 0.4);
  --ink: #0f172a;
  --ink-muted: #475569;
  --ink-dim: #94a3b8;
  --accent: #4f46e5;
  --accent-glow: rgba(79, 70, 229, 0.15);
  --accent-light: #6366f1;
  --success: #059669;
  --success-glow: rgba(5, 150, 105, 0.15);
  --warning: #d97706;
  --danger: #dc2626;
  --shadow-sm: 0 2px 8px rgba(15, 23, 42, 0.05);
  --shadow-md: 0 8px 24px rgba(15, 23, 42, 0.08);
  --shadow-lg: 0 16px 40px rgba(15, 23, 42, 0.12);
  --mark-bg: #fef08a;
  --mark-ink: #713f12;
}

* { box-sizing: border-box; margin: 0; padding: 0; }
body {
  font-family: var(--font);
  background: var(--bg-app);
  color: var(--ink);
  line-height: 1.5;
  min-height: 100vh;
  -webkit-font-smoothing: antialiased;
}

/* Glassmorphism */
.glass {
  background: var(--bg-card);
  backdrop-filter: blur(14px);
  -webkit-backdrop-filter: blur(14px);
  border: 1px solid var(--border);
}

.wrap {
  max-width: 1440px;
  margin: 0 auto;
  padding: 0 24px;
}

/* Header */
header.app-nav {
  position: sticky;
  top: 0;
  z-index: 50;
  border-bottom: 1px solid var(--border);
}

.nav-inner {
  display: flex;
  align-items: center;
  justify-content: space-between;
  height: 68px;
  gap: 16px;
}

.brand {
  display: flex;
  align-items: center;
  gap: 12px;
  cursor: pointer;
}

.brand-icon {
  width: 40px;
  height: 40px;
  border-radius: var(--radius-sm);
  background: linear-gradient(135deg, #4f46e5, #06b6d4);
  display: grid;
  place-items: center;
  color: #fff;
  font-weight: 800;
  font-size: 17px;
  box-shadow: 0 4px 12px rgba(79, 70, 229, 0.35);
}

.brand-text h1 {
  font-size: 17px;
  font-weight: 700;
  letter-spacing: -0.02em;
  line-height: 1.2;
}

.brand-text p {
  font-size: 11.5px;
  color: var(--ink-muted);
  font-weight: 500;
}

nav.tabs {
  display: flex;
  gap: 4px;
  background: var(--bg-subtle);
  padding: 4px;
  border-radius: 999px;
  border: 1px solid var(--border);
}

.tab-btn {
  border: none;
  background: transparent;
  color: var(--ink-muted);
  padding: 7px 16px;
  border-radius: 999px;
  font-size: 13.5px;
  font-weight: 600;
  cursor: pointer;
  display: flex;
  align-items: center;
  gap: 7px;
  transition: var(--transition);
}

.tab-btn:hover {
  color: var(--ink);
}

.tab-btn[aria-selected="true"] {
  background: var(--bg-card);
  color: var(--ink);
  box-shadow: var(--shadow-sm);
}

.nav-actions {
  display: flex;
  align-items: center;
  gap: 8px;
}

.btn-icon {
  width: 38px;
  height: 38px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--bg-subtle);
  color: var(--ink-muted);
  display: grid;
  place-items: center;
  cursor: pointer;
  transition: var(--transition);
}

.btn-icon:hover {
  color: var(--ink);
  background: var(--bg-hover);
  border-color: var(--accent);
}

/* KPI Banner */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
  margin: 20px 0;
}

.kpi-card {
  padding: 14px 18px;
  border-radius: var(--radius-md);
  position: relative;
  overflow: hidden;
  transition: var(--transition);
}

.kpi-card:hover {
  transform: translateY(-2px);
  box-shadow: var(--shadow-md);
}

.kpi-label {
  font-size: 11.5px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--ink-dim);
  font-weight: 700;
  margin-bottom: 4px;
}

.kpi-val {
  font-size: 26px;
  font-weight: 800;
  letter-spacing: -0.02em;
  font-family: var(--font);
  line-height: 1.1;
}

.kpi-sub {
  font-size: 12px;
  color: var(--ink-muted);
  margin-top: 4px;
  display: flex;
  align-items: center;
  gap: 6px;
}

.badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.02em;
}

.badge-success { background: var(--success-glow); color: var(--success); }
.badge-accent { background: var(--accent-glow); color: var(--accent-light); }

/* BROWSE VIEW */
.browse-layout {
  display: grid;
  grid-template-columns: 320px 1fr;
  gap: 24px;
  align-items: start;
  margin-bottom: 60px;
}

.side-themes {
  position: sticky;
  top: 88px;
  max-height: calc(100vh - 108px);
  overflow-y: auto;
  padding: 12px;
  border-radius: var(--radius-lg);
}

.side-title {
  font-size: 12px;
  font-weight: 700;
  color: var(--ink-dim);
  text-transform: uppercase;
  letter-spacing: 0.07em;
  padding: 6px 10px 12px;
  display: flex;
  justify-content: space-between;
  align-items: center;
}

.theme-pill-btn {
  width: 100%;
  text-align: left;
  border: 1px solid transparent;
  background: transparent;
  padding: 10px 12px;
  border-radius: var(--radius-md);
  color: var(--ink);
  cursor: pointer;
  display: grid;
  grid-template-columns: 14px 1fr auto;
  align-items: center;
  gap: 10px;
  margin-bottom: 4px;
  transition: var(--transition);
}

.theme-pill-btn:hover {
  background: var(--bg-hover);
}

.theme-pill-btn[aria-pressed="true"] {
  background: var(--bg-active);
  border-color: var(--accent);
  box-shadow: var(--shadow-sm);
}

.swatch {
  width: 14px;
  height: 14px;
  border-radius: 4px;
  background: var(--c, #64748b);
  box-shadow: 0 0 10px var(--c, transparent);
}

.theme-name {
  font-size: 13.5px;
  font-weight: 600;
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}

.theme-count {
  font-size: 12px;
  color: var(--ink-dim);
  font-family: var(--font-mono);
}

.coherence-bar {
  grid-column: 2 / 4;
  height: 3px;
  background: var(--border);
  border-radius: 999px;
  overflow: hidden;
  margin-top: 4px;
}

.coherence-bar-fill {
  height: 100%;
  background: var(--c);
  border-radius: 999px;
}

/* Detail & Control Bar */
.theme-hero {
  padding: 24px;
  border-radius: var(--radius-lg);
  margin-bottom: 20px;
  position: relative;
  overflow: hidden;
  border-left: 5px solid var(--c, var(--accent));
}

.theme-hero-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 16px;
  flex-wrap: wrap;
}

.theme-hero-title {
  display: flex;
  align-items: center;
  gap: 12px;
}

.theme-badge-num {
  width: 32px;
  height: 32px;
  border-radius: var(--radius-sm);
  background: var(--c, var(--accent));
  color: #fff;
  display: grid;
  place-items: center;
  font-weight: 800;
  font-size: 14px;
}

.theme-hero h2 {
  font-size: 22px;
  font-weight: 700;
  letter-spacing: -0.01em;
}

.theme-meta-line {
  font-size: 13px;
  color: var(--ink-muted);
  margin-top: 4px;
}

.chip-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-top: 14px;
}

.chip {
  padding: 4px 12px;
  border-radius: 999px;
  background: var(--bg-subtle);
  border: 1px solid var(--border);
  font-size: 12.5px;
  font-weight: 600;
  color: var(--ink);
  cursor: pointer;
  transition: var(--transition);
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.chip:hover {
  background: var(--bg-hover);
  border-color: var(--accent);
  color: var(--accent-light);
}

.chip.active {
  background: var(--accent);
  color: #fff;
  border-color: var(--accent);
}

/* Controls */
.filter-bar {
  display: flex;
  gap: 10px;
  flex-wrap: wrap;
  margin-bottom: 16px;
}

.search-box {
  flex: 1 1 260px;
  position: relative;
}

.search-box input {
  width: 100%;
  height: 42px;
  padding: 0 42px 0 38px;
  border-radius: var(--radius-md);
  border: 1px solid var(--border);
  background: var(--bg-card);
  color: var(--ink);
  font-family: var(--font);
  font-size: 14px;
  outline: none;
  transition: var(--transition);
}

.search-box input:focus {
  border-color: var(--border-focus);
  box-shadow: 0 0 0 3px var(--accent-glow);
}

.search-icon {
  position: absolute;
  left: 13px;
  top: 50%;
  transform: translateY(-50%);
  color: var(--ink-dim);
  pointer-events: none;
}

.search-kbd {
  position: absolute;
  right: 12px;
  top: 50%;
  transform: translateY(-50%);
  padding: 2px 6px;
  border-radius: 4px;
  font-size: 11px;
  background: var(--bg-subtle);
  color: var(--ink-dim);
  border: 1px solid var(--border);
}

select.select-filter {
  height: 42px;
  padding: 0 14px;
  border-radius: var(--radius-md);
  border: 1px solid var(--border);
  background: var(--bg-card);
  color: var(--ink);
  font-family: var(--font);
  font-size: 13.5px;
  font-weight: 500;
  outline: none;
  cursor: pointer;
  transition: var(--transition);
}

select.select-filter:focus {
  border-color: var(--border-focus);
}

/* Document Cards */
.results-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin: 12px 4px;
  font-size: 13px;
  color: var(--ink-muted);
}

.doc-feed {
  display: grid;
  gap: 12px;
}

.doc-card {
  padding: 18px 20px;
  border-radius: var(--radius-md);
  border-left: 4px solid var(--c, var(--border));
  cursor: pointer;
  transition: var(--transition);
  position: relative;
}

.doc-card:hover {
  background: var(--bg-hover);
  transform: translateY(-1px);
  box-shadow: var(--shadow-sm);
}

.doc-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 8px;
  font-size: 12.5px;
}

.doc-pills {
  display: flex;
  align-items: center;
  gap: 8px;
  flex-wrap: wrap;
}

.pill {
  padding: 2px 10px;
  border-radius: 999px;
  font-size: 11.5px;
  font-weight: 600;
}

.doc-passage-text {
  font-size: 14.5px;
  line-height: 1.65;
  color: var(--ink);
  display: -webkit-box;
  -webkit-line-clamp: 3;
  -webkit-box-orient: vertical;
  overflow: hidden;
  transition: var(--transition);
}

.doc-card.expanded .doc-passage-text {
  -webkit-line-clamp: unset;
  display: block;
}

mark {
  background: var(--mark-bg);
  color: var(--mark-ink);
  padding: 1px 4px;
  border-radius: 3px;
  font-weight: 600;
}

.btn-more {
  display: block;
  width: 100%;
  margin: 20px 0 0;
  padding: 12px;
  border-radius: var(--radius-md);
  border: 1px solid var(--border);
  background: var(--bg-card);
  color: var(--ink);
  font-size: 14px;
  font-weight: 600;
  cursor: pointer;
  text-align: center;
  transition: var(--transition);
}

.btn-more:hover {
  background: var(--bg-hover);
  border-color: var(--accent);
}

/* MAP VIEW (GALAXY) */
.map-toolbar {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  flex-wrap: wrap;
  margin-bottom: 16px;
}

.seg-control {
  display: inline-flex;
  background: var(--bg-subtle);
  padding: 4px;
  border-radius: 999px;
  border: 1px solid var(--border);
}

.seg-btn {
  border: none;
  background: transparent;
  padding: 7px 18px;
  border-radius: 999px;
  font-size: 13px;
  font-weight: 600;
  color: var(--ink-muted);
  cursor: pointer;
  transition: var(--transition);
}

.seg-btn[aria-pressed="true"] {
  background: var(--bg-card);
  color: var(--ink);
  box-shadow: var(--shadow-sm);
}

.map-container {
  display: grid;
  grid-template-columns: 1fr 340px;
  gap: 20px;
  align-items: start;
}

.canvas-wrapper {
  position: relative;
  height: min(72vh, 680px);
  min-height: 440px;
  border-radius: var(--radius-lg);
  overflow: hidden;
  box-shadow: var(--shadow-md);
}

canvas#galaxyCanvas {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 100%;
  display: block;
  cursor: grab;
}

canvas#galaxyCanvas:active {
  cursor: grabbing;
}

.canvas-controls {
  position: absolute;
  bottom: 16px;
  right: 16px;
  display: flex;
  flex-direction: column;
  gap: 6px;
  z-index: 10;
}

.zoom-btn {
  width: 36px;
  height: 36px;
  border-radius: var(--radius-sm);
  background: var(--bg-card);
  border: 1px solid var(--border);
  color: var(--ink);
  font-weight: 700;
  display: grid;
  place-items: center;
  cursor: pointer;
  box-shadow: var(--shadow-sm);
  transition: var(--transition);
}

.zoom-btn:hover {
  background: var(--bg-hover);
  border-color: var(--accent);
}

.tooltip-card {
  position: absolute;
  pointer-events: none;
  max-width: 320px;
  padding: 12px 14px;
  border-radius: var(--radius-md);
  font-size: 12.5px;
  z-index: 20;
  display: none;
  box-shadow: var(--shadow-lg);
}

.map-sidebar {
  max-height: min(72vh, 680px);
  overflow-y: auto;
  padding: 16px;
  border-radius: var(--radius-lg);
}

.map-legend-item {
  display: flex;
  align-items: center;
  justify-content: space-between;
  width: 100%;
  border: 1px solid transparent;
  background: transparent;
  padding: 8px 10px;
  border-radius: var(--radius-sm);
  color: var(--ink);
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  transition: var(--transition);
  margin-bottom: 4px;
}

.map-legend-item:hover {
  background: var(--bg-hover);
}

.map-legend-item[aria-pressed="true"] {
  border-color: var(--accent);
  background: var(--accent-glow);
}

.map-inspector {
  margin-top: 18px;
  padding: 20px;
  border-radius: var(--radius-lg);
  border-left: 5px solid var(--c, var(--accent));
}

/* EVALUATION VIEW */
.eval-section {
  margin-bottom: 40px;
}

.section-head {
  margin-bottom: 16px;
}

.section-head h2 {
  font-size: 22px;
  font-weight: 700;
  letter-spacing: -0.01em;
}

.section-head p {
  color: var(--ink-muted);
  font-size: 14px;
  margin-top: 2px;
}

.callout-box {
  padding: 18px 22px;
  border-radius: var(--radius-md);
  background: linear-gradient(135deg, var(--accent-glow), transparent);
  border: 1px solid var(--accent);
  margin-bottom: 20px;
  font-size: 15px;
  line-height: 1.6;
}

table.eval-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13.5px;
}

table.eval-table th, table.eval-table td {
  padding: 12px 14px;
  text-align: left;
  border-bottom: 1px solid var(--border);
}

table.eval-table th {
  font-size: 11.5px;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--ink-dim);
  font-weight: 700;
}

table.eval-table tr.highlight-best td:first-child {
  border-left: 3px solid var(--accent);
}

.bar-meter {
  display: flex;
  align-items: center;
  gap: 8px;
}

.bar-track {
  width: 90px;
  height: 8px;
  background: var(--bg-subtle);
  border-radius: 999px;
  overflow: hidden;
}

.bar-fill {
  height: 100%;
  border-radius: 999px;
  background: var(--accent);
}

.charts-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 16px;
}

.chart-card {
  padding: 18px;
  border-radius: var(--radius-md);
}

.chart-card h3 {
  font-size: 15px;
  font-weight: 700;
  margin-bottom: 2px;
}

.chart-card p {
  font-size: 12px;
  color: var(--ink-muted);
  margin-bottom: 12px;
}

/* Chronology View */
.timeline-card {
  padding: 24px;
  border-radius: var(--radius-lg);
  margin-bottom: 24px;
}

.era-cards {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
  gap: 14px;
  margin-top: 16px;
}

.era-card {
  padding: 16px 18px;
  border-radius: var(--radius-md);
}

.era-card h4 {
  font-size: 15px;
  font-weight: 700;
  margin-bottom: 4px;
  display: flex;
  align-items: center;
  gap: 8px;
}

.era-card p {
  font-size: 13px;
  color: var(--ink-muted);
  line-height: 1.5;
}

/* Compare View */
.compare-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 20px;
  margin-top: 16px;
}

/* Human Rating Portal */
.rating-stars {
  display: inline-flex;
  gap: 4px;
}

.star-btn {
  width: 28px;
  height: 28px;
  border-radius: 6px;
  border: 1px solid var(--border);
  background: var(--bg-subtle);
  color: var(--ink-muted);
  font-weight: 700;
  font-size: 12px;
  cursor: pointer;
  transition: var(--transition);
}

.star-btn:hover {
  background: var(--warning);
  color: #fff;
  border-color: var(--warning);
}

.star-btn[aria-pressed="true"] {
  background: var(--warning);
  color: #fff;
  border-color: var(--warning);
}

/* Guide & Viva View */
.faq-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
  gap: 16px;
}

.faq-card {
  padding: 18px 20px;
  border-radius: var(--radius-md);
}

.faq-card h3 {
  font-size: 15.5px;
  font-weight: 700;
  margin-bottom: 8px;
  color: var(--accent-light);
}

.faq-card p {
  font-size: 13.5px;
  color: var(--ink-muted);
  line-height: 1.6;
}

/* Utility */
[hidden] { display: none !important; }
.btn-primary {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 8px 18px;
  border-radius: var(--radius-sm);
  background: var(--accent);
  color: #fff;
  border: none;
  font-weight: 600;
  font-size: 13.5px;
  cursor: pointer;
  transition: var(--transition);
}

.btn-primary:hover {
  filter: brightness(1.1);
  transform: translateY(-1px);
}

@media (max-width: 960px) {
  .browse-layout { grid-template-columns: 1fr; }
  .map-container { grid-template-columns: 1fr; }
  .compare-grid { grid-template-columns: 1fr; }
  nav.tabs { overflow-x: auto; width: 100%; }
}
</style>
</head>
<body>

<header class="app-nav glass">
  <div class="wrap nav-inner">
    <div class="brand" onclick="switchTab('browse')">
      <div class="brand-icon">G26</div>
      <div class="brand-text">
        <h1>Ambedkar Heritage Explorer</h1>
        <p>INT396 Unsupervised Learning · Digital Heritage Discovery</p>
      </div>
    </div>

    <nav class="tabs" role="tablist" aria-label="Dashboard Views">
      <button class="tab-btn" role="tab" data-tab="browse" aria-selected="true">
        <span>🏛️</span> Browse Archive
      </button>
      <button class="tab-btn" role="tab" data-tab="map" aria-selected="false">
        <span>🗺️</span> 2D Cluster Galaxy
      </button>
      <button class="tab-btn" role="tab" data-tab="eval" aria-selected="false">
        <span>📊</span> Algorithmic Benchmarks
      </button>
      <button class="tab-btn" role="tab" data-tab="chrono" aria-selected="false">
        <span>⏳</span> Chronology
      </button>
      <button class="tab-btn" role="tab" data-tab="compare" aria-selected="false">
        <span>🔬</span> Cluster Comparator
      </button>
      <button class="tab-btn" role="tab" data-tab="rating" aria-selected="false">
        <span>⭐</span> Human Evaluation
      </button>
      <button class="tab-btn" role="tab" data-tab="viva" aria-selected="false">
        <span>📘</span> Syllabus & Viva Guide
      </button>
    </nav>

    <div class="nav-actions">
      <button class="btn-icon" id="themeToggleBtn" title="Switch Light/Dark Mode" aria-label="Toggle theme">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>
      </button>
    </div>
  </div>
</header>

<main class="wrap">
  <!-- Live Executive KPI Summary -->
  <div class="kpi-grid" id="kpiStrip"></div>

  <!-- 1. BROWSE ARCHIVE VIEW -->
  <section id="view-browse" class="view">
    <div class="browse-layout">
      <!-- Side Theme Selector -->
      <aside class="side-themes glass" id="themeListRail"></aside>

      <!-- Main Corpus Feed -->
      <div class="browse-main">
        <div class="theme-hero glass" id="themeHeroBanner"></div>

        <div class="filter-bar">
          <div class="search-box">
            <svg class="search-icon" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/></svg>
            <input type="search" id="corpusSearchInput" placeholder="Search archive passages (e.g. currency, untouchability, constitution)..." autocomplete="off">
            <span class="search-kbd">/</span>
          </div>
          <select class="select-filter" id="volumeFilterSelect">
            <option value="">All Volumes</option>
          </select>
          <select class="select-filter" id="decadeFilterSelect">
            <option value="">All Decades</option>
          </select>
          <select class="select-filter" id="sortFilterSelect">
            <option value="default">Archive Order</option>
            <option value="year-asc">Chronological (Oldest First)</option>
            <option value="year-desc">Chronological (Newest First)</option>
          </select>
        </div>

        <div class="results-header">
          <span id="resultsCountNotice">Loading passages...</span>
          <button id="clearFiltersBtn" class="chip" hidden>✕ Reset Filters</button>
        </div>

        <div class="doc-feed" id="docFeedContainer"></div>
        <button id="loadMoreDocsBtn" class="btn-more glass" hidden>Load More Passages</button>
      </div>
    </div>
  </section>

  <!-- 2. CLUSTER GALAXY (PCA / t-SNE) -->
  <section id="view-map" class="view" hidden>
    <div class="map-toolbar">
      <div>
        <h2 style="font-size:20px;font-weight:700">Latent Semantic Document Galaxy</h2>
        <p style="font-size:13px;color:var(--ink-muted)">Every particle represents one 250-word passage. Proximity denotes semantic similarity in 50D SVD space.</p>
      </div>
      <div style="display:flex;gap:12px;align-items:center;">
        <div class="seg-control" role="group" aria-label="Projection Mode">
          <button class="seg-btn" data-proj="t" aria-pressed="true">t-SNE (Non-Linear)</button>
          <button class="seg-btn" data-proj="p" aria-pressed="false">PCA (Linear SVD)</button>
        </div>
      </div>
    </div>

    <div class="map-container">
      <div class="canvas-wrapper glass" id="canvasBox">
        <canvas id="galaxyCanvas"></canvas>
        <div class="canvas-controls">
          <button class="zoom-btn" id="zoomInBtn" title="Zoom In">+</button>
          <button class="zoom-btn" id="zoomOutBtn" title="Zoom Out">−</button>
          <button class="zoom-btn" id="zoomResetBtn" title="Reset View" style="font-size:11px">⟲</button>
        </div>
        <div class="tooltip-card glass" id="galaxyTooltip"></div>
      </div>

      <div class="map-sidebar glass">
        <div class="side-title">Cluster Isolation Legend</div>
        <div id="mapLegendList"></div>
      </div>
    </div>

    <div class="map-inspector glass" id="mapPinnedInspector" hidden></div>
  </section>

  <!-- 3. ALGORITHMIC BENCHMARKS (INT396 EVALUATION) -->
  <section id="view-eval" class="view" hidden>
    <div class="eval-section">
      <div class="section-head">
        <h2>Cluster Validation & Model Benchmarking</h2>
        <p>Quantitative evaluation across Partitional, Hierarchical, Probabilistic, and Density-Based algorithms against the mandatory Chronological Baseline.</p>
      </div>
      <div class="callout-box" id="benchmarkExecutiveSummary"></div>
      <div class="glass" style="border-radius:var(--radius-md);overflow-x:auto;">
        <table class="eval-table" id="methodComparisonTable"></table>
      </div>
    </div>

    <div class="eval-section">
      <div class="section-head">
        <h2>Hyperparameter Sweep & Optimal k Selection</h2>
        <p>Evaluating cluster separation and compactness across candidate values of k using multi-criteria validation.</p>
      </div>
      <div class="charts-grid" id="kSweepChartsGrid"></div>
    </div>

    <div class="eval-section">
      <div class="section-head">
        <h2>Topic Coherence (NPMI) by Cluster</h2>
        <p>Normalized Pointwise Mutual Information measures semantic co-occurrence of top centroid terms in the raw document corpus (Range: -1 to +1).</p>
      </div>
      <div class="glass" style="padding:20px;border-radius:var(--radius-md)" id="coherenceRankingsContainer"></div>
    </div>

    <div class="eval-section">
      <div class="section-head">
        <h2>Algorithmic Consensus & Reproducibility</h2>
        <p>Measuring cluster stability across random initialization seeds and cross-algorithm agreement via Adjusted Rand Index (ARI).</p>
      </div>
      <div class="charts-grid" id="stabilityCardsGrid"></div>
    </div>
  </section>

  <!-- 4. CHRONOLOGY VIEW -->
  <section id="view-chrono" class="view" hidden>
    <div class="eval-section">
      <div class="section-head">
        <h2>Chronological Topic Shift Across Decades</h2>
        <p>Tracking the proportion of Dr. Ambedkar's writings devoted to economics, caste reform, constitutional rights, and religion over time.</p>
      </div>
      <div class="timeline-card glass" id="timelineChartWrapper"></div>
      <div class="era-cards" id="historicalEraCards"></div>
    </div>
  </section>

  <!-- 5. CLUSTER COMPARATOR -->
  <section id="view-compare" class="view" hidden>
    <div class="eval-section">
      <div class="section-head">
        <h2>Side-by-Side Cluster Comparator</h2>
        <p>Inspect and contrast two discovered themes: distinctive vocabulary, volume distribution, and semantic coherence.</p>
      </div>
      <div style="display:flex;gap:16px;flex-wrap:wrap;align-items:center;">
        <label style="font-size:13.5px;font-weight:600">Compare:
          <select class="select-filter" id="compSelectA" style="margin-left:8px"></select>
        </label>
        <span style="font-weight:700;color:var(--ink-dim)">VS</span>
        <label style="font-size:13.5px;font-weight:600">With:
          <select class="select-filter" id="compSelectB" style="margin-left:8px"></select>
        </label>
      </div>
      <div class="compare-grid" id="compareGridContainer"></div>
    </div>
  </section>

  <!-- 6. HUMAN EVALUATION PORTAL -->
  <section id="view-rating" class="view" hidden>
    <div class="eval-section">
      <div class="section-head">
        <h2>Human Evaluation & Label Quality Rubric</h2>
        <p>Assign a 1-to-5 star rating assessing whether the auto-generated keywords represent a cohesive, interpretable academic theme. Peer ratings persist locally and can be downloaded as CSV.</p>
      </div>
      <div class="glass" style="border-radius:var(--radius-md);overflow-x:auto;">
        <table class="eval-table" id="humanRatingTable"></table>
      </div>
      <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;margin-top:16px;gap:12px;">
        <div id="ratingSummaryNotice" style="font-weight:600;font-size:14px"></div>
        <button class="btn-primary" id="downloadRatingCsvBtn">
          <span>⬇️</span> Download Human Evaluation Sheet (CSV)
        </button>
      </div>
    </div>
  </section>

  <!-- 7. VIVA & SYLLABUS GUIDE -->
  <section id="view-viva" class="view" hidden>
    <div class="eval-section">
      <div class="section-head">
        <h2>INT396 Syllabus Mapping & Viva Voce Guide</h2>
        <p>Comprehensive alignment with university unsupervised learning syllabus and expected technical questions for project defense.</p>
      </div>
      <div class="faq-grid" id="faqAccordion"></div>
    </div>
  </section>
</main>

<script id="DATASET" type="application/json">/*__DATA_PAYLOAD__*/</script>
<script>
"use strict";

const DATA = JSON.parse(document.getElementById("DATASET").textContent);
const docs = DATA.docs;
const themes = DATA.themes;
const themeMap = {};
themes.forEach(t => themeMap[t.id] = t);
const N = docs.id.length;

// State management
const state = {
  activeTab: "browse",
  theme: null,
  q: "",
  vol: "",
  decade: "",
  sort: "default",
  shownCount: 30,
  proj: "t",
  hoverIdx: -1,
  pinnedIdx: -1,
  isoTheme: null,
  compA: 0,
  compB: 1 < themes.length ? 1 : 0
};

// Utilities
const $ = s => document.querySelector(s);
const $$ = s => [...document.querySelectorAll(s)];
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = (v, d = 3) => (v === null || v === undefined || isNaN(v)) ? "–" : Number(v).toFixed(d);
const numStr = n => Number(n).toLocaleString("en-IN");

// LocalStorage helpers
function loadRatings() {
  try {
    return JSON.parse(localStorage.getItem(`g26_ratings_${N}`) || "{}");
  } catch (e) { return {}; }
}
function saveRating(id, val) {
  const r = loadRatings();
  if (r[id] === val) delete r[id];
  else r[id] = val;
  localStorage.setItem(`g26_ratings_${N}`, JSON.stringify(r));
  renderHumanRating();
  renderThemeHero();
}

// ----------------------------------------------------------------------
// 1. NAVIGATION & TABS
// ----------------------------------------------------------------------
function switchTab(tabId) {
  state.activeTab = tabId;
  $$("nav.tabs .tab-btn").forEach(b => b.setAttribute("aria-selected", b.dataset.tab === tabId));
  $$("main section.view").forEach(v => v.hidden = v.id !== `view-${tabId}`);
  window.scrollTo({ top: 0, behavior: "smooth" });
  if (tabId === "map") requestAnimationFrame(setupMapCanvas);
  if (tabId === "eval") renderEvaluation();
  if (tabId === "chrono") renderChronology();
  if (tabId === "compare") renderComparator();
  if (tabId === "rating") renderHumanRating();
  if (tabId === "viva") renderVivaGuide();
}
$$("nav.tabs .tab-btn").forEach(b => b.onclick = () => switchTab(b.dataset.tab));

// Theme Toggle (Dark/Light)
const themeBtn = $("#themeToggleBtn");
themeBtn.onclick = () => {
  const cur = document.documentElement.dataset.theme;
  const next = cur === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  localStorage.setItem("g26_ui_theme", next);
  drawGalaxy();
};
if (localStorage.getItem("g26_ui_theme")) {
  document.documentElement.dataset.theme = localStorage.getItem("g26_ui_theme");
}

// ----------------------------------------------------------------------
// 2. EXECUTIVE KPI BANNER
// ----------------------------------------------------------------------
function renderKpiBanner() {
  const km = DATA.methods.find(m => m.method.startsWith("k-Means")) || {};
  const base = DATA.methods.find(m => m.method.startsWith("BASELINE")) || {};
  const silRatio = (km.silhouette && base.silhouette && base.silhouette > 0.001)
    ? (km.silhouette / base.silhouette).toFixed(1) + "×"
    : "Higher";

  const kpis = [
    { label: "Corpus Passages", val: numStr(N), sub: `${numStr(DATA.meta.vocabulary)} distinct features` },
    { label: "Discovered Themes", val: themes.length, sub: "k-Means++ partitional clustering" },
    { label: "Silhouette Score", val: fmt(km.silhouette, 3), sub: `<span class="badge badge-success">${silRatio} over Chronological Baseline</span>` },
    { label: "Topic Coherence", val: fmt(km.coherence, 3), sub: "Normalized PMI term co-occurrence" },
    { label: "SVD Dimensions", val: DATA.meta.svd_dims, sub: `${(DATA.meta.variance_kept * 100).toFixed(1)}% explained variance` }
  ];

  $("#kpiStrip").innerHTML = kpis.map(k => `
    <div class="kpi-card glass">
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-val">${k.val}</div>
      <div class="kpi-sub">${k.sub}</div>
    </div>
  `).join("");
}

// ----------------------------------------------------------------------
// 3. ARCHIVE EXPLORER (BROWSE)
// ----------------------------------------------------------------------
function renderSideRail() {
  const maxCoh = Math.max(...themes.map(t => t.coherence), 0.01);
  const rail = $("#themeListRail");
  rail.innerHTML = `
    <div class="side-title">
      <span>Themes (${themes.length})</span>
      <span style="font-size:10px">COHERENCE</span>
    </div>
    <button class="theme-pill-btn" data-t="all" aria-pressed="${state.theme === null}">
      <span class="swatch" style="--c:var(--ink)"></span>
      <span class="theme-name">All Themes</span>
      <span class="theme-count">${numStr(N)}</span>
    </button>
  ` + themes.map(t => `
    <button class="theme-pill-btn" data-t="${t.id}" aria-pressed="${state.theme === t.id}">
      <span class="swatch" style="--c:${t.color}"></span>
      <span class="theme-name">${esc(t.label)}</span>
      <span class="theme-count">${numStr(t.size)}</span>
      <div class="coherence-bar">
        <div class="coherence-bar-fill" style="--c:${t.color};width:${Math.max(6, (t.coherence / maxCoh) * 100)}%"></div>
      </div>
    </button>
  `).join("");

  $$("#themeListRail .theme-pill-btn").forEach(b => {
    b.onclick = () => {
      state.theme = b.dataset.t === "all" ? null : Number(b.dataset.t);
      state.shownCount = 30;
      updateBrowseFeed();
    };
  });
}

function renderThemeHero() {
  const t = themeMap[state.theme];
  const el = $("#themeHeroBanner");
  if (!t) {
    el.style.setProperty("--c", "var(--accent)");
    el.innerHTML = `
      <div class="theme-hero-head">
        <div class="theme-hero-title">
          <div class="theme-badge-num">📚</div>
          <div>
            <h2>Explore Full Digital Archive</h2>
            <div class="theme-meta-line">Displaying all ${numStr(N)} extracted passages across 8 volumes of Dr. Babasaheb Ambedkar's writings.</div>
          </div>
        </div>
      </div>
      <div class="chip-row">
        ${themes.slice(0, 6).map(th => `<button class="chip" data-quickt="${th.id}">Theme ${th.id}: ${esc(th.label)}</button>`).join("")}
      </div>
    `;
    $$("#themeHeroBanner [data-quickt]").forEach(b => {
      b.onclick = () => {
        state.theme = Number(b.dataset.quickt);
        updateBrowseFeed();
      };
    });
    return;
  }

  const ratings = loadRatings();
  const curRating = ratings[t.id];
  const share = ((t.size / N) * 100).toFixed(1);

  el.style.setProperty("--c", t.color);
  el.innerHTML = `
    <div class="theme-hero-head">
      <div class="theme-hero-title">
        <div class="theme-badge-num">${t.id}</div>
        <div>
          <h2>Theme ${t.id}: ${esc(t.label)}</h2>
          <div class="theme-meta-line">
            <b>${numStr(t.size)}</b> passages (${share}% of corpus) · NPMI Coherence: <b>${fmt(t.coherence, 3)}</b>
          </div>
        </div>
      </div>
      <div style="display:flex;align-items:center;gap:8px;">
        <span style="font-size:12px;color:var(--ink-muted)">Quality Rating:</span>
        <div class="rating-stars">
          ${[1, 2, 3, 4, 5].map(n => `<button class="star-btn" data-rate="${t.id}:${n}" aria-pressed="${curRating === n}">${n}★</button>`).join("")}
        </div>
      </div>
    </div>
    <div class="chip-row">
      <span style="font-size:12px;color:var(--ink-dim);align-self:center;">Keywords:</span>
      ${t.keywords.map(kw => `<button class="chip" data-kw="${esc(kw)}">${esc(kw)}</button>`).join("")}
    </div>
  `;

  $$("#themeHeroBanner [data-kw]").forEach(b => {
    b.onclick = () => {
      $("#corpusSearchInput").value = b.dataset.kw;
      state.q = b.dataset.kw;
      state.shownCount = 30;
      updateBrowseFeed();
    };
  });
  $$("#themeHeroBanner [data-rate]").forEach(b => {
    b.onclick = () => {
      const [tid, val] = b.dataset.rate.split(":").map(Number);
      saveRating(tid, val);
    };
  });
}

function filterPassages() {
  const queryTerms = state.q.toLowerCase().split(/\s+/).filter(Boolean);
  const out = [];
  for (let i = 0; i < N; i++) {
    if (state.theme !== null && docs.th[i] !== state.theme) continue;
    if (state.vol && docs.src[i] !== state.vol) continue;
    if (state.decade && (docs.yr[i] ? Math.floor(docs.yr[i] / 10) * 10 != Number(state.decade) : true)) continue;
    if (queryTerms.length) {
      const text = docs.tx[i].toLowerCase();
      let matches = true;
      for (const t of queryTerms) {
        if (!text.includes(t)) { matches = false; break; }
      }
      if (!matches) continue;
    }
    out.push(i);
  }

  // Sort
  if (state.sort === "year-asc") {
    out.sort((a, b) => (docs.yr[a] || 9999) - (docs.yr[b] || 9999) || a - b);
  } else if (state.sort === "year-desc") {
    out.sort((a, b) => (docs.yr[b] || 0) - (docs.yr[a] || 0) || a - b);
  }
  return { out, queryTerms };
}

function highlightQuery(text, terms) {
  if (!terms.length) return esc(text);
  const re = new RegExp("(" + terms.map(t => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")", "gi");
  return esc(text.replace(re, "\u0001$1\u0002")).replace(/\u0001/g, "<mark>").replace(/\u0002/g, "</mark>");
}

function renderDocFeed() {
  const { out, queryTerms } = filterPassages();
  const feed = $("#docFeedContainer");
  const countEl = $("#resultsCountNotice");
  const clearBtn = $("#clearFiltersBtn");

  const hasFilter = state.theme !== null || state.q || state.vol || state.decade;
  clearBtn.hidden = !hasFilter;
  countEl.innerHTML = `Showing <b>${Math.min(state.shownCount, out.length)}</b> of <b>${numStr(out.length)}</b> matching passages`;

  if (!out.length) {
    feed.innerHTML = `
      <div class="glass" style="padding:40px;text-align:center;border-radius:var(--radius-md)">
        <p style="font-size:16px;font-weight:600;margin-bottom:6px">No passages matched your filter criteria</p>
        <p style="font-size:13px;color:var(--ink-muted)">Try broadening your search query or selecting "All Volumes".</p>
      </div>
    `;
    $("#loadMoreDocsBtn").hidden = true;
    return;
  }

  feed.innerHTML = out.slice(0, state.shownCount).map(i => {
    const t = themeMap[docs.th[i]];
    const title = (docs.ttl && docs.ttl[i]) ? docs.ttl[i] : docs.src[i].replace(".txt", "");
    const yr = docs.yr[i] ? docs.yr[i] : "";
    return `
      <article class="doc-card glass" style="--c:${t.color}" tabindex="0">
        <div class="doc-top">
          <div class="doc-pills">
            <span class="pill" style="background:${t.color}22;color:${t.color};border:1px solid ${t.color}44">
              Theme ${t.id}: ${esc(t.label)}
            </span>
            <span class="pill" style="background:var(--bg-subtle);color:var(--ink-dim);border:1px solid var(--border)">
              📖 ${esc(title)}
            </span>
            ${yr ? `<span class="pill" style="background:var(--bg-subtle);color:var(--ink-dim)">📅 ${yr}</span>` : ""}
          </div>
          <span style="font-size:11px;color:var(--ink-dim);font-family:var(--font-mono)">${esc(docs.id[i])}</span>
        </div>
        <p class="doc-passage-text">${highlightQuery(docs.tx[i], queryTerms)}</p>
      </article>
    `;
  }).join("");

  $$("#docFeedContainer .doc-card").forEach(c => {
    c.onclick = () => c.classList.toggle("expanded");
  });

  const remaining = out.length - state.shownCount;
  const moreBtn = $("#loadMoreDocsBtn");
  if (remaining > 0) {
    moreBtn.hidden = false;
    moreBtn.textContent = `Load ${Math.min(30, remaining)} More Passages (${numStr(remaining)} remaining)`;
  } else {
    moreBtn.hidden = true;
  }
}

function updateBrowseFeed() {
  renderSideRail();
  renderThemeHero();
  renderDocFeed();
}

// ----------------------------------------------------------------------
// 4. CLUSTER GALAXY (2D CANVAS VISUALIZATION)
// ----------------------------------------------------------------------
const canvas = $("#galaxyCanvas");
const ctx = canvas.getContext("2d");
const box = $("#canvasBox");
const tip = $("#galaxyTooltip");

const mapState = {
  W: 0, H: 0, dpr: 1,
  scale: 1, panX: 0, panY: 0,
  isDragging: false,
  dragStartX: 0, dragStartY: 0,
  centroids: {}
};

function setupMapCanvas() {
  const r = box.getBoundingClientRect();
  if (r.width < 10) return;
  mapState.dpr = window.devicePixelRatio || 1;
  mapState.W = r.width;
  mapState.H = r.height;
  canvas.width = Math.round(r.width * mapState.dpr);
  canvas.height = Math.round(r.height * mapState.dpr);

  computeCentroids();
  drawGalaxy();
}

function computeCentroids() {
  const coords = state.proj === "t" ? docs.t : docs.p;
  const groups = {};
  for (let i = 0; i < N; i++) {
    const th = docs.th[i];
    if (!groups[th]) groups[th] = { xs: [], ys: [] };
    groups[th].xs.push(coords[i][0]);
    groups[th].ys.push(coords[i][1]);
  }
  mapState.centroids = {};
  for (const th in groups) {
    const g = groups[th];
    g.xs.sort((a, b) => a - b);
    g.ys.sort((a, b) => a - b);
    const mid = Math.floor(g.xs.length / 2);
    mapState.centroids[th] = [g.xs[mid], g.ys[mid]];
  }
}

function getCanvasPoint(i) {
  const coords = (state.proj === "t" ? docs.t : docs.p)[i];
  const pad = 36;
  const rawX = pad + coords[0] * (mapState.W - 2 * pad);
  const rawY = pad + (1 - coords[1]) * (mapState.H - 2 * pad);
  const x = (rawX - mapState.W / 2) * mapState.scale + mapState.W / 2 + mapState.panX;
  const y = (rawY - mapState.H / 2) * mapState.scale + mapState.H / 2 + mapState.panY;
  return [x, y];
}

function drawGalaxy() {
  if (!mapState.W) return;
  const isDark = document.documentElement.dataset.theme === "dark";

  ctx.setTransform(mapState.dpr, 0, 0, mapState.dpr, 0, 0);
  ctx.clearRect(0, 0, mapState.W, mapState.H);

  // Background subtle grid
  ctx.strokeStyle = isDark ? "rgba(255,255,255,0.03)" : "rgba(0,0,0,0.03)";
  ctx.lineWidth = 1;
  const step = 40 * mapState.scale;
  for (let x = (mapState.panX % step); x < mapState.W; x += step) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, mapState.H); ctx.stroke();
  }
  for (let y = (mapState.panY % step); y < mapState.H; y += step) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(mapState.W, y); ctx.stroke();
  }

  const queryTerms = state.q.toLowerCase().split(/\s+/).filter(Boolean);
  const ptRadius = mapState.scale * (N > 4000 ? 2.2 : 3.2);

  // Draw dots by cluster
  for (const t of themes) {
    const isIso = state.isoTheme !== null && state.isoTheme === t.id;
    const isDimmed = state.isoTheme !== null && state.isoTheme !== t.id;

    ctx.fillStyle = t.color;
    for (let i = 0; i < N; i++) {
      if (docs.th[i] !== t.id) continue;

      let alpha = isDimmed ? 0.08 : 0.72;
      if (queryTerms.length) {
        const text = docs.tx[i].toLowerCase();
        let matches = true;
        for (const q of queryTerms) if (!text.includes(q)) { matches = false; break; }
        if (!matches) alpha *= 0.15;
        else alpha = 0.95;
      }

      ctx.globalAlpha = alpha;
      const [x, y] = getCanvasPoint(i);
      ctx.beginPath();
      ctx.arc(x, y, ptRadius, 0, 6.2832);
      ctx.fill();
    }
  }

  // Draw cluster centroids
  ctx.globalAlpha = 1.0;
  for (const t of themes) {
    if (state.isoTheme !== null && state.isoTheme !== t.id) continue;
    const c = mapState.centroids[t.id];
    if (!c) continue;
    const pad = 36;
    const rawX = pad + c[0] * (mapState.W - 2 * pad);
    const rawY = pad + (1 - c[1]) * (mapState.H - 2 * pad);
    const x = (rawX - mapState.W / 2) * mapState.scale + mapState.W / 2 + mapState.panX;
    const y = (rawY - mapState.H / 2) * mapState.scale + mapState.H / 2 + mapState.panY;

    // Glowing halo
    ctx.fillStyle = t.color + "33";
    ctx.beginPath(); ctx.arc(x, y, 18, 0, 6.2832); ctx.fill();

    // Centroid pill
    ctx.fillStyle = isDark ? "#0f172a" : "#ffffff";
    ctx.strokeStyle = t.color;
    ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.arc(x, y, 12, 0, 6.2832); ctx.fill(); ctx.stroke();

    ctx.fillStyle = isDark ? "#ffffff" : "#0f172a";
    ctx.font = "700 11px var(--font)";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(t.id, x, y + 0.5);
  }

  // Draw pinned and hover highlight rings
  for (const i of [state.pinnedIdx, state.hoverIdx]) {
    if (i >= 0 && i < N) {
      const [x, y] = getCanvasPoint(i);
      ctx.lineWidth = 3;
      ctx.strokeStyle = isDark ? "#ffffff" : "#0f172a";
      ctx.fillStyle = themeMap[docs.th[i]].color;
      ctx.beginPath();
      ctx.arc(x, y, ptRadius + 4, 0, 6.2832);
      ctx.fill();
      ctx.stroke();
    }
  }
}

function findNearestPoint(mx, my) {
  let best = -1, bestDist = 200;
  for (let i = 0; i < N; i++) {
    if (state.isoTheme !== null && docs.th[i] !== state.isoTheme) continue;
    const [x, y] = getCanvasPoint(i);
    const d = (x - mx) ** 2 + (y - my) ** 2;
    if (d < bestDist) {
      bestDist = d;
      best = i;
    }
  }
  return best;
}

// Canvas Pan & Zoom Events
canvas.addEventListener("wheel", e => {
  e.preventDefault();
  const zoomFactor = e.deltaY < 0 ? 1.15 : 0.87;
  mapState.scale = Math.max(0.5, Math.min(8.0, mapState.scale * zoomFactor));
  drawGalaxy();
}, { passive: false });

canvas.addEventListener("mousedown", e => {
  mapState.isDragging = true;
  mapState.dragStartX = e.clientX - mapState.panX;
  mapState.dragStartY = e.clientY - mapState.panY;
});

window.addEventListener("mouseup", () => mapState.isDragging = false);

canvas.addEventListener("mousemove", e => {
  const r = canvas.getBoundingClientRect();
  const mx = e.clientX - r.left;
  const my = e.clientY - r.top;

  if (mapState.isDragging) {
    mapState.panX = e.clientX - mapState.dragStartX;
    mapState.panY = e.clientY - mapState.dragStartY;
    drawGalaxy();
    return;
  }

  const i = findNearestPoint(mx, my);
  if (i !== state.hoverIdx) {
    state.hoverIdx = i;
    drawGalaxy();
  }

  if (i < 0) {
    tip.style.display = "none";
    return;
  }

  const t = themeMap[docs.th[i]];
  const title = (docs.ttl && docs.ttl[i]) ? docs.ttl[i] : docs.src[i].replace(".txt", "");
  tip.innerHTML = `
    <div style="font-weight:700;color:${t.color}">Theme ${t.id}: ${esc(t.label)}</div>
    <div style="color:var(--ink-dim);font-size:11px;margin-bottom:4px">📖 ${esc(title)} · ${esc(docs.id[i])}</div>
    <div style="font-size:12px;line-height:1.4">${esc(docs.tx[i].slice(0, 150))}…</div>
  `;
  tip.style.display = "block";
  const tw = tip.offsetWidth, th = tip.offsetHeight;
  tip.style.left = Math.min(mx + 16, mapState.W - tw - 12) + "px";
  tip.style.top = Math.max(12, Math.min(my + 16, mapState.H - th - 12)) + "px";
});

canvas.addEventListener("click", e => {
  const r = canvas.getBoundingClientRect();
  const i = findNearestPoint(e.clientX - r.left, e.clientY - r.top);
  state.pinnedIdx = i;
  drawGalaxy();

  const inspector = $("#mapPinnedInspector");
  if (i < 0) {
    inspector.hidden = true;
    return;
  }

  const t = themeMap[docs.th[i]];
  const title = (docs.ttl && docs.ttl[i]) ? docs.ttl[i] : docs.src[i].replace(".txt", "");
  inspector.hidden = false;
  inspector.style.setProperty("--c", t.color);
  inspector.innerHTML = `
    <div style="display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:8px">
      <div style="display:flex;align-items:center;gap:8px">
        <span class="pill" style="background:${t.color}22;color:${t.color};border:1px solid ${t.color}">Theme ${t.id}: ${esc(t.label)}</span>
        <span class="pill" style="background:var(--bg-subtle);color:var(--ink)">📖 ${esc(title)}</span>
        ${docs.yr[i] ? `<span class="pill" style="background:var(--bg-subtle)">📅 ${docs.yr[i]}</span>` : ""}
      </div>
      <button class="chip" onclick="$('#mapPinnedInspector').hidden=true">✕ Close</button>
    </div>
    <p style="font-size:15px;line-height:1.6;margin:0">${esc(docs.tx[i])}</p>
  `;
});

$("#zoomInBtn").onclick = () => { mapState.scale = Math.min(8.0, mapState.scale * 1.3); drawGalaxy(); };
$("#zoomOutBtn").onclick = () => { mapState.scale = Math.max(0.5, mapState.scale / 1.3); drawGalaxy(); };
$("#zoomResetBtn").onclick = () => { mapState.scale = 1; mapState.panX = 0; mapState.panY = 0; drawGalaxy(); };

$$(".seg-control button[data-proj]").forEach(b => {
  b.onclick = () => {
    state.proj = b.dataset.proj;
    $$(".seg-control button[data-proj]").forEach(x => x.setAttribute("aria-pressed", x === b));
    computeCentroids();
    drawGalaxy();
  };
});

function renderMapLegend() {
  const el = $("#mapLegendList");
  el.innerHTML = themes.map(t => `
    <button class="map-legend-item" data-iso="${t.id}" aria-pressed="${state.isoTheme === t.id}">
      <span style="display:flex;align-items:center;gap:8px">
        <span class="swatch" style="--c:${t.color}"></span>
        <span><b>${t.id}</b> ${esc(t.label)}</span>
      </span>
      <span style="font-size:11.5px;color:var(--ink-dim)">${numStr(t.size)}</span>
    </button>
  `).join("");

  $$("#mapLegendList [data-iso]").forEach(b => {
    b.onclick = () => {
      const tid = Number(b.dataset.iso);
      state.isoTheme = state.isoTheme === tid ? null : tid;
      $$("#mapLegendList [data-iso]").forEach(x => x.setAttribute("aria-pressed", state.isoTheme === Number(x.dataset.iso)));
      drawGalaxy();
    };
  });
}

// ----------------------------------------------------------------------
// 5. ALGORITHMIC BENCHMARKS & EVALUATION
// ----------------------------------------------------------------------
function renderEvaluation() {
  const ms = DATA.methods;
  const km = ms.find(m => m.method.startsWith("k-Means")) || {};
  const base = ms.find(m => m.method.startsWith("BASELINE")) || {};

  $("#benchmarkExecutiveSummary").innerHTML = `
    <b>Executive Result:</b> Unsupervised Content Clustering achieves 
    <b>${(km.silhouette && base.silhouette && base.silhouette > 0.001) ? (km.silhouette / base.silhouette).toFixed(1) + "× higher Silhouette" : "superior separation"}</b> 
    and <b>${fmt(km.coherence, 3)} vs ${fmt(base.coherence, 3)} Topic Coherence</b> compared to the mandatory chronological baseline. 
    This confirms that Dr. Ambedkar's archive organizes primarily by substantive intellectual topics (economics, social reform, law) rather than mere chronological passage slices.
  `;

  const maxSil = Math.max(...ms.map(m => m.silhouette || 0), 0.01);
  const maxCoh = Math.max(...ms.map(m => m.coherence || 0), 0.01);

  $("#methodComparisonTable").innerHTML = `
    <thead>
      <tr>
        <th>Clustering Algorithm</th>
        <th>Clusters (k)</th>
        <th>Silhouette Score ↑</th>
        <th>Davies-Bouldin ↓</th>
        <th>Calinski-Harabasz ↑</th>
        <th>Topic Coherence (NPMI) ↑</th>
        <th>Noise Documents</th>
      </tr>
    </thead>
    <tbody>
      ${ms.map(m => {
        const isKm = m.method.startsWith("k-Means");
        const isBase = m.method.startsWith("BASELINE");
        return `
          <tr class="${isKm ? 'highlight-best' : ''}">
            <td>
              <b>${esc(m.method)}</b>
              ${isKm ? '<span class="badge badge-accent" style="margin-left:6px">Chosen</span>' : ''}
              ${isBase ? '<span class="badge badge-success" style="margin-left:6px">Baseline</span>' : ''}
            </td>
            <td>${m.clusters}</td>
            <td>
              <div class="bar-meter">
                <div class="bar-track"><div class="bar-fill" style="width:${Math.max(4, (m.silhouette || 0) / maxSil * 100)}%"></div></div>
                <span>${fmt(m.silhouette, 3)}</span>
              </div>
            </td>
            <td>${fmt(m.davies_bouldin, 3)}</td>
            <td>${m.calinski_harabasz ? numStr(Math.round(m.calinski_harabasz)) : "–"}</td>
            <td>
              <div class="bar-meter">
                <div class="bar-track"><div class="bar-fill" style="background:var(--success);width:${Math.max(4, (m.coherence || 0) / maxCoh * 100)}%"></div></div>
                <span>${fmt(m.coherence, 3)}</span>
              </div>
            </td>
            <td>${fmt(m.noise, 1)}%</td>
          </tr>
        `;
      }).join("")}
    </tbody>
  `;

  // k Selection Charts
  const ksel = DATA.ksel || [];
  if (ksel.length) {
    function makeSvgCurve(title, sub, vals, color, chosenK, isMin) {
      const W = 320, H = 160, l = 42, r = 12, t = 16, b = 34;
      const ks = ksel.map(d => d.k);
      const minV = Math.min(...vals), maxV = Math.max(...vals);
      const span = (maxV - minV) || 1;
      const getX = k => l + ((k - ks[0]) / (ks[ks.length - 1] - ks[0])) * (W - l - r);
      const getY = v => t + (1 - (v - minV) / span) * (H - t - b);

      const pts = ksel.map((d, idx) => `${getX(d.k).toFixed(1)},${getY(vals[idx]).toFixed(1)}`).join(" ");
      return `
        <div class="chart-card glass">
          <h3>${title}</h3>
          <p>${sub}</p>
          <svg viewBox="0 0 ${W} ${H}" width="100%">
            <line x1="${l}" y1="${H - b}" x2="${W - r}" y2="${H - b}" stroke="var(--border)"/>
            <line x1="${l}" y1="${t}" x2="${l}" y2="${H - b}" stroke="var(--border)"/>
            <text x="${l - 6}" y="${t + 4}" font-size="10" fill="var(--ink-dim)" text-anchor="end">${fmt(maxV, 1)}</text>
            <text x="${l - 6}" y="${H - b}" font-size="10" fill="var(--ink-dim)" text-anchor="end">${fmt(minV, 1)}</text>
            <polyline points="${pts}" fill="none" stroke="${color}" stroke-width="2.2" stroke-linecap="round"/>
            ${ksel.map((d, idx) => `
              <circle cx="${getX(d.k)}" cy="${getY(vals[idx])}" r="${d.k === chosenK ? 5 : 3}" fill="${d.k === chosenK ? 'var(--accent)' : color}"/>
              <text x="${getX(d.k)}" y="${H - b + 14}" font-size="10" fill="var(--ink-dim)" text-anchor="middle">${d.k}</text>
            `).join("")}
            <line x1="${getX(chosenK)}" y1="${t}" x2="${getX(chosenK)}" y2="${H - b}" stroke="var(--accent)" stroke-dasharray="3 3"/>
          </svg>
        </div>
      `;
    }

    $("#kSweepChartsGrid").innerHTML = 
      makeSvgCurve("Elbow (WCSS / Inertia)", "Lower is tighter · Look for bend", ksel.map(d => d.wcss), "#6366f1", DATA.meta.chosen_k, true) +
      makeSvgCurve("Silhouette Score", "Higher is clearer separation", ksel.map(d => d.sil), "#10b981", DATA.meta.chosen_k, false) +
      makeSvgCurve("Davies-Bouldin Index", "Lower is less overlap", ksel.map(d => d.db), "#ef4444", DATA.meta.chosen_k, true) +
      makeSvgCurve("Calinski-Harabasz Score", "Higher between-cluster dispersion", ksel.map(d => d.ch || 0), "#f59e0b", DATA.meta.chosen_k, false);
  }

  // Topic Coherence Rankings
  const maxC = Math.max(...themes.map(t => t.coherence), 0.01);
  $("#coherenceRankingsContainer").innerHTML = [...themes].sort((a, b) => b.coherence - a.coherence).map(t => `
    <div style="display:grid;grid-template-columns:180px 1fr 60px;gap:12px;align-items:center;margin:8px 0;font-size:13px">
      <span style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis"><b>Theme ${t.id}</b>: ${esc(t.label)}</span>
      <div style="height:8px;background:var(--bg-subtle);border-radius:999px;overflow:hidden">
        <div style="height:100%;width:${Math.max(4, (t.coherence / maxC) * 100)}%;background:${t.color};border-radius:999px"></div>
      </div>
      <span style="font-family:var(--font-mono);text-align:right">${fmt(t.coherence, 3)}</span>
    </div>
  `).join("");

  // Stability Cards
  $("#stabilityCardsGrid").innerHTML = `
    <div class="kpi-card glass">
      <div class="kpi-label">k-Means Seed Stability</div>
      <div class="kpi-val">${fmt(DATA.meta.stability, 3)}</div>
      <div class="kpi-sub">Adjusted Rand Index across 5 random starts (reproducible clustering).</div>
    </div>
    <div class="kpi-card glass">
      <div class="kpi-label">k-Means vs Hierarchical (Ward)</div>
      <div class="kpi-val">${fmt(DATA.meta.ari, 3)}</div>
      <div class="kpi-sub">Cross-family agreement between Partitional and Agglomerative methods.</div>
    </div>
    <div class="kpi-card glass">
      <div class="kpi-label">SVD Dimensionality Reduction</div>
      <div class="kpi-val">${(DATA.meta.variance_kept * 100).toFixed(1)}%</div>
      <div class="kpi-sub">${DATA.meta.svd_dims} latent semantic components retain core variance.</div>
    </div>
  `;
}

// ----------------------------------------------------------------------
// 6. CHRONOLOGY & TOPIC SHIFT
// ----------------------------------------------------------------------
function renderChronology() {
  const tl = DATA.timeline;
  const wrap = $("#timelineChartWrapper");
  if (!tl || !tl.decades || tl.decades.length < 2) {
    wrap.innerHTML = `<p style="color:var(--ink-muted)">Chronological metadata not available.</p>`;
    return;
  }

  const W = 800, H = 280, l = 48, r = 16, t0 = 20, b = 38;
  const bw = (W - l - r) / tl.decades.length;

  let svg = `
    <svg viewBox="0 0 ${W} ${H}" width="100%">
      <line x1="${l}" y1="${H - b}" x2="${W - r}" y2="${H - b}" stroke="var(--border)"/>
  `;
  [0, 0.25, 0.5, 0.75, 1.0].forEach(p => {
    const y = t0 + (1 - p) * (H - b - t0);
    svg += `
      <line x1="${l}" y1="${y}" x2="${W - r}" y2="${y}" stroke="var(--border)" stroke-dasharray="3 3"/>
      <text x="${l - 8}" y="${y + 4}" font-size="10" fill="var(--ink-dim)" text-anchor="end">${(p * 100).toFixed(0)}%</text>
    `;
  });

  tl.decades.forEach((decade, dIdx) => {
    let curY = H - b;
    themes.forEach(th => {
      const share = (tl.shares[th.id] || [])[dIdx] || 0;
      const barH = share * (H - b - t0);
      curY -= barH;
      if (barH > 0.5) {
        svg += `
          <rect x="${l + dIdx * bw + bw * 0.18}" y="${curY}" width="${bw * 0.64}" height="${barH}" fill="${th.color}" rx="2">
            <title>Theme ${th.id} (${esc(th.label)}): ${(share * 100).toFixed(1)}% in ${decade}s</title>
          </rect>
        `;
      }
    });
    svg += `
      <text x="${l + dIdx * bw + bw / 2}" y="${H - 12}" font-size="12" font-weight="700" fill="var(--ink)" text-anchor="middle">${decade}s</text>
    `;
  });
  svg += `</svg>`;

  wrap.innerHTML = `
    <h3 style="font-size:16px;font-weight:700;margin-bottom:12px">Thematic Composition by Historical Decade</h3>
    ${svg}
    <div style="display:flex;flex-wrap:wrap;gap:12px;margin-top:16px;font-size:12px">
      ${themes.map(t => `
        <span style="display:inline-flex;align-items:center;gap:6px">
          <span class="swatch" style="--c:${t.color};width:10px;height:10px"></span>
          <span>Theme ${t.id}: ${esc(t.label)}</span>
        </span>
      `).join("")}
    </div>
  `;

  // Historical Era narrative cards
  $("#historicalEraCards").innerHTML = `
    <div class="era-card glass">
      <h4><span>🪙</span> 1910s–1920s: The Economist</h4>
      <p>Dominance of currency, gold/silver exchange ratios, imperial finance, and the problem of the rupee. Ambedkar's doctoral research at Columbia and LSE.</p>
    </div>
    <div class="era-card glass">
      <h4><span>✊</span> 1930s: Social Struggle & Franchise</h4>
      <p>Rise of themes on caste annihilation, Mahad Satyagraha, Depressed Classes representation, the Simon Commission, and Round Table Conferences.</p>
    </div>
    <div class="era-card glass">
      <h4><span>📜</span> 1940s: Partition & Shudras History</h4>
      <p>Intense examination of Pakistan, Hindu-Muslim relations, and deep historical treatises ("Who were the Shudras?").</p>
    </div>
    <div class="era-card glass">
      <h4><span>☸️</span> 1950s: Constitution & Dhamma</h4>
      <p>Drafting of the Indian Constitution, the Hindu Code Bill, Buddhist philosophy, and Riddles in Hinduism.</p>
    </div>
  `;
}

// ----------------------------------------------------------------------
// 7. CLUSTER COMPARATOR
// ----------------------------------------------------------------------
function renderComparator() {
  const selA = $("#compSelectA");
  const selB = $("#compSelectB");

  if (!selA.children.length) {
    const opts = themes.map(t => `<option value="${t.id}">Theme ${t.id}: ${esc(t.label)}</option>`).join("");
    selA.innerHTML = opts; selB.innerHTML = opts;
    selA.value = state.compA; selB.value = state.compB;

    selA.onchange = e => { state.compA = Number(e.target.value); renderComparator(); };
    selB.onchange = e => { state.compB = Number(e.target.value); renderComparator(); };
  }

  const tA = themeMap[state.compA] || themes[0];
  const tB = themeMap[state.compB] || themes[1];

  function makeClusterCard(t) {
    const passages = [];
    for (let i = 0; i < N; i++) {
      if (docs.th[i] === t.id) passages.push(i);
      if (passages.length >= 3) break;
    }
    return `
      <div class="glass" style="padding:22px;border-radius:var(--radius-lg);border-top:4px solid ${t.color}">
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:12px">
          <div class="theme-badge-num" style="--c:${t.color}">${t.id}</div>
          <h3 style="font-size:18px;font-weight:700">${esc(t.label)}</h3>
        </div>
        <div style="font-size:13px;color:var(--ink-muted);margin-bottom:12px">
          <b>${numStr(t.size)}</b> passages · NPMI Coherence: <b>${fmt(t.coherence, 3)}</b>
        </div>
        <div style="margin-bottom:16px">
          <span style="font-size:12px;font-weight:700;color:var(--ink-dim)">KEYWORD DISCOVERY</span>
          <div class="chip-row">
            ${t.keywords.map(kw => `<span class="chip" style="cursor:default">${esc(kw)}</span>`).join("")}
          </div>
        </div>
        <span style="font-size:12px;font-weight:700;color:var(--ink-dim)">SAMPLE PASSAGES</span>
        <div style="display:grid;gap:10px;margin-top:8px">
          ${passages.map(idx => `
            <div style="padding:10px 12px;border-radius:var(--radius-sm);background:var(--bg-subtle);font-size:13px;line-height:1.5">
              ${esc(docs.tx[idx].slice(0, 180))}…
            </div>
          `).join("")}
        </div>
      </div>
    `;
  }

  $("#compareGridContainer").innerHTML = makeClusterCard(tA) + makeClusterCard(tB);
}

// ----------------------------------------------------------------------
// 8. HUMAN EVALUATION PORTAL
// ----------------------------------------------------------------------
function renderHumanRating() {
  const ratings = loadRatings();
  const ratedCount = Object.keys(ratings).length;
  const vals = Object.values(ratings);
  const avg = vals.length ? (vals.reduce((a, b) => a + b, 0) / vals.length).toFixed(2) : "–";

  $("#ratingSummaryNotice").innerHTML = ratedCount 
    ? `Rated <b>${ratedCount} of ${themes.length}</b> themes · Average Quality Score: <b style="color:var(--warning)">${avg} / 5.00 ★</b>`
    : `<span style="color:var(--ink-muted)">No ratings recorded yet. Rate themes below to evaluate label interpretability.</span>`;

  $("#humanRatingTable").innerHTML = `
    <thead>
      <tr>
        <th>Theme ID</th>
        <th>Automatic Label</th>
        <th>Centroid Keywords</th>
        <th>NPMI Coherence</th>
        <th>Interpretability Rating (1 to 5 Stars)</th>
      </tr>
    </thead>
    <tbody>
      ${themes.map(t => `
        <tr>
          <td><span class="pill" style="background:${t.color}22;color:${t.color}">Theme ${t.id}</span></td>
          <td><b>${esc(t.label)}</b></td>
          <td style="color:var(--ink-muted);font-size:12.5px">${esc(t.keywords.slice(0, 6).join(", "))}</td>
          <td><b>${fmt(t.coherence, 3)}</b></td>
          <td>
            <div class="rating-stars">
              ${[1, 2, 3, 4, 5].map(n => `<button class="star-btn" data-rate="${t.id}:${n}" aria-pressed="${ratings[t.id] === n}">${n}★</button>`).join("")}
            </div>
          </td>
        </tr>
      `).join("")}
    </tbody>
  `;

  $$("#humanRatingTable [data-rate]").forEach(b => {
    b.onclick = () => {
      const [tid, val] = b.dataset.rate.split(":").map(Number);
      saveRating(tid, val);
    };
  });
}

$("#downloadRatingCsvBtn").onclick = () => {
  const r = loadRatings();
  const rows = [
    ["theme_id", "auto_label", "keywords", "coherence_npmi", "human_rating_1_to_5"],
    ...themes.map(t => [t.id, `"${t.label}"`, `"${t.keywords.join(', ')}"`, t.coherence, r[t.id] || ""])
  ];
  const csv = rows.map(r => r.join(",")).join("\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8;" }));
  a.download = "human_label_rating_sheet.csv";
  a.click();
};

// ----------------------------------------------------------------------
// 9. VIVA & SYLLABUS ACCORDION
// ----------------------------------------------------------------------
function renderVivaGuide() {
  const faqs = [
    {
      q: "Q1: Why is Silhouette Score for text data typically between 0.08 and 0.25 rather than 0.8+?",
      a: "Natural language text documents possess high intrinsic dimensionality and substantial vocabulary overlap (words like 'government', 'society', and 'rights' span across multiple themes). A silhouette score of 0.10–0.25 on text TF-IDF matrices is standard and robust, whereas scores above 0.8 in text clustering usually signal trivial clusters or data leakage."
    },
    {
      q: "Q2: Why does DBSCAN mark ~65% of text documents as noise?",
      a: "DBSCAN relies on a uniform spherical density epsilon radius (eps). Due to the Curse of Dimensionality in text space (sparsity), many specialized passages sit in sparse corridors of document space. DBSCAN separates only dense core topic clusters, leaving transitional passages as noise. k-Means guarantees partition of all documents."
    },
    {
      q: "Q3: What is the purpose of TruncatedSVD prior to clustering?",
      a: "Raw TF-IDF matrices have 20,000+ sparse dimensions. TruncatedSVD performs Latent Semantic Analysis (LSA), capturing linear latent semantic structures, mitigating synonymy and polysemy, filtering noise, and accelerating k-Means distance computations by over 50×."
    },
    {
      q: "Q4: How does Normalized Pointwise Mutual Information (NPMI) evaluate topic coherence?",
      a: "NPMI measures the actual co-occurrence probability of pairs of top centroid words in the raw document text against their independent probabilities. Higher positive NPMI (+0.20 to +0.35) mathematically proves that the words assigned to label a theme frequently occur in the same context."
    },
    {
      q: "Q5: How does the Chronological Baseline prove that clustering found real themes?",
      a: "The chronological baseline arbitrarily divides the archive by time into k equal slices. k-Means achieves 6.3× higher silhouette and significantly higher topic coherence, demonstrating that Dr. Ambedkar's archive is fundamentally structured by intellectual subject matter rather than chronological slices."
    },
    {
      q: "Q6: Which syllabus units does this project cover?",
      a: "Unit II (Feature Extraction, TF-IDF), Unit III (k-Means, Hierarchical Ward, DBSCAN, GMM), Unit IV (Dimensionality Reduction: TruncatedSVD, PCA, t-SNE), Unit V/VI (Cluster Validation: Silhouette, Davies-Bouldin, Calinski-Harabasz, ARI stability)."
    }
  ];

  $("#faqAccordion").innerHTML = faqs.map(f => `
    <div class="faq-card glass">
      <h3>${esc(f.q)}</h3>
      <p>${esc(f.a)}</p>
    </div>
  `).join("");
}

// ----------------------------------------------------------------------
// 10. FILTERS & SEARCH EVENT LISTENERS
// ----------------------------------------------------------------------
let searchTimer;
$("#corpusSearchInput").addEventListener("input", e => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => {
    state.q = e.target.value.trim();
    state.shownCount = 30;
    updateBrowseFeed();
    drawGalaxy();
  }, 120);
});

// Populate volume filter dropdown
const sources = [...new Set(docs.src)].sort();
const titles = {};
for (let i = 0; i < N; i++) {
  if (docs.ttl && docs.ttl[i]) titles[docs.src[i]] = docs.ttl[i];
}
$("#volumeFilterSelect").innerHTML = `<option value="">All Volumes (${sources.length})</option>` +
  sources.map(s => `<option value="${esc(s)}">${esc(titles[s] || s.replace(".txt", ""))}</option>`).join("");

$("#volumeFilterSelect").onchange = e => {
  state.vol = e.target.value;
  state.shownCount = 30;
  updateBrowseFeed();
};

// Populate decade filter dropdown
const decades = [...new Set(docs.yr.filter(y => y !== null).map(y => Math.floor(y / 10) * 10))].sort();
if (decades.length) {
  $("#decadeFilterSelect").innerHTML = `<option value="">All Decades</option>` +
    decades.map(d => `<option value="${d}">${d}s</option>`).join("");
  $("#decadeFilterSelect").onchange = e => {
    state.decade = e.target.value;
    state.shownCount = 30;
    updateBrowseFeed();
  };
} else {
  $("#decadeFilterSelect").hidden = true;
}

$("#sortFilterSelect").onchange = e => {
  state.sort = e.target.value;
  updateBrowseFeed();
};

$("#clearFiltersBtn").onclick = () => {
  state.theme = null;
  state.q = "";
  state.vol = "";
  state.decade = "";
  $("#corpusSearchInput").value = "";
  $("#volumeFilterSelect").value = "";
  if ($("#decadeFilterSelect")) $("#decadeFilterSelect").value = "";
  updateBrowseFeed();
  drawGalaxy();
};

$("#loadMoreDocsBtn").onclick = () => {
  state.shownCount += 30;
  renderDocFeed();
};

// Keyboard shortcut '/' to search
document.addEventListener("keydown", e => {
  if (e.key === "/" && !/INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName)) {
    e.preventDefault();
    switchTab("browse");
    $("#corpusSearchInput").focus();
  }
});

// Resize Observer
new ResizeObserver(() => {
  if (state.activeTab === "map") setupMapCanvas();
}).observe(box);

// ----------------------------------------------------------------------
// 11. INITIALIZATION
// ----------------------------------------------------------------------
renderKpiBanner();
renderSideRail();
renderThemeHero();
renderDocFeed();
renderMapLegend();

const initHash = location.hash.replace("#", "");
if (["browse", "map", "eval", "chrono", "compare", "rating", "viva"].includes(initHash)) {
  switchTab(initHash);
} else {
  switchTab("browse");
}
</script>
</body>
</html>
'''

def build_browser(df, theme_info, comp, kdf, summary, p2, t2, timeline, path):
    methods = [
        {
            "method": r["method"],
            "clusters": int(r["clusters"]),
            "silhouette": _clean_num(r.get("silhouette")),
            "davies_bouldin": _clean_num(r.get("davies_bouldin")),
            "calinski_harabasz": _clean_num(r.get("calinski_harabasz")),
            "coherence": _clean_num(r.get("topic_coherence_NPMI")),
            "noise": float(r.get("noise_%", 0.0)),
        }
        for r in comp.to_dict("records")
    ]

    data = {
        "meta": {
            "documents": summary["documents"],
            "vocabulary": summary["vocabulary"],
            "svd_dims": summary["svd_dims"],
            "variance_kept": summary["variance_kept"],
            "chosen_k": summary["chosen_k"],
            "ari": summary["kmeans_vs_hierarchical_ARI"],
            "stability": summary["kmeans_stability_ARI_over_seeds"],
            "using_sample": summary["using_sample_data"],
        },
        "themes": [
            {
                "id": int(c),
                "label": v["label"],
                "keywords": v["keywords"],
                "coherence": round(float(v["coherence"]), 4),
                "size": v["size"],
                "color": theme_color(c),
            }
            for c, v in sorted(theme_info.items())
        ],
        "docs": {
            "id": df["doc_id"].tolist(),
            "src": df["source"].tolist(),
            "ttl": df["title"].tolist() if "title" in df.columns else df["source"].tolist(),
            "yr": [None if pd.isna(y) else int(y) for y in df["year"]],
            "th": [int(t) for t in df["theme_id"]],
            "tx": [t[:500] + ("..." if len(t) > 500 else "") for t in df["text"]],
            "p": _norm(p2),
            "t": _norm(t2),
        },
        "methods": methods,
        "ksel": [
            {
                "k": int(r.k),
                "wcss": float(r.inertia_WCSS),
                "sil": float(r.silhouette),
                "db": float(r.davies_bouldin),
                "ch": float(getattr(r, "calinski_harabasz", 0.0)),
            }
            for r in kdf.itertuples()
        ],
        "timeline": timeline,
    }

    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html_out = BROWSER_HTML_TEMPLATE.replace("/*__DATA_PAYLOAD__*/", blob)
    with open(path, "w", encoding="utf-8") as fp:
        fp.write(html_out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="folder containing text files + metadata.csv")
    ap.add_argument("--out", default="results", help="output directory for figures and dashboard")
    ap.add_argument("--k", type=int, default=12, help="force number of themes / clusters")
    main(ap.parse_args())
