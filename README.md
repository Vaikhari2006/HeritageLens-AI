# G26 HeritageLens AI – Archive Structure Discovery for a Digital Heritage Collection
**Course:** INT396 Unsupervised Learning  
**Inspiration:** Smart India Hackathon (SIH26096 / MoSJE – Digital Heritage Archive: Memorials, Manuscripts & Ambedkar)  
**Corpus:** Dr. Babasaheb Ambedkar: Writings and Speeches (Volumes 1–8; 7,085 passages; ~2.1 million words)

---

## 📌 Executive Summary
Heritage manuscript and speech archives often exist as massive, unstructured text repositories without standardized semantic categorization. This project implements an end-to-end unsupervised learning pipeline to:
1. **Ingest and tokenize** historical texts into standardized passage windows.
2. **Extract latent semantic representations** using Sublinear TF-IDF and Truncated SVD (Latent Semantic Analysis).
3. **Discover thematic structure** by benchmarking multiple clustering paradigms:
   - **Partitional:** $k$-Means++
   - **Hierarchical:** Agglomerative Clustering (Ward's Minimum Variance Linkage)
   - **Probabilistic:** Gaussian Mixture Models (GMM)
   - **Density-Based:** DBSCAN (with $\varepsilon$ sweep)
   - **Baseline Benchmark:** Chronological Partitioning (mandatory baseline to beat)
4. **Validate clusters mathematically** via Silhouette Coefficient, Davies-Bouldin Index, Calinski-Harabasz Variance Ratio Criterion, and Normalized Pointwise Mutual Information (NPMI) topic coherence.
5. **Project non-linear manifolds** using $t$-SNE alongside linear PCA.
6. **Track historical thematic shifts** across decades (1910s–1950s) using curated metadata.
7. **Deliver an interactive, executive-grade web dashboard** (`archive_browser.html`) for search, 2D particle exploration, cluster comparison, and peer evaluation.

---

## 🏛️ Syllabus Alignment (INT396)

| Pipeline Step | Algorithm / Technique | Syllabus Unit | Academic Purpose |
|---|---|---|---|
| **Corpus Chunking** | 250-word sliding windows | Preprocessing | Standardizes document length |
| **Feature Extraction** | Sublinear TF-IDF ($N$-grams 1-2) | Unit II | Numerical vectorization of text |
| **Dimensionality Reduction** | TruncatedSVD / LSA (50 components) | Unit IV | Mitigates Curse of Dimensionality & noise |
| **Partitional Clustering** | $k$-Means++ ($k=12$) | Unit III | Primary thematic grouping |
| **Hierarchical Clustering** | Agglomerative (Ward linkage) | Unit III | Bottom-up cluster hierarchy |
| **Probabilistic Clustering**| Gaussian Mixture Models (GMM) | Unit III | Soft density-based assignment |
| **Density-Based Clustering**| DBSCAN ($\varepsilon=0.40$) | Unit III | Outlier and core density detection |
| **Cluster Validity** | Silhouette, Davies-Bouldin, Calinski-Harabasz | Unit V | Mathematical evaluation of compactness & separation |
| **Topic Coherence** | Normalized Pointwise Mutual Info (NPMI) | Evaluation | Semantic interpretability of labels |
| **Manifold Learning** | $t$-SNE vs PCA | Unit IV | 2D visualization of document geometry |
| **Temporal Analysis** | Decadal Crosstabulation | Extension | Evolution of author's scholarly focus |

---

## 📊 Experimental Results Benchmark

| Algorithm / Paradigm | Clusters ($k$) | Silhouette Score ($\uparrow$) | Davies-Bouldin ($\downarrow$) | Calinski-Harabasz ($\uparrow$) | NPMI Coherence ($\uparrow$) | Noise % |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **$k$-Means++ (Chosen)** | **12** | **0.106** | **2.815** | **264.0** | **+0.289** | **0.0%** |
| **Hierarchical (Ward)** | 12 | 0.073 | 3.075 | 214.1 | +0.279 | 0.0% |
| **Gaussian Mixture (GMM)**| 12 | 0.087 | 2.822 | 243.8 | +0.293 | 0.0% |
| **DBSCAN ($\varepsilon=0.40$)**| 81 | 0.292* | 0.934* | 61.6 | +0.379 | 81.1% |
| **BASELINE: Chronological**| 12 | 0.033 | 4.575 | 137.7 | +0.226 | 0.0% |

> \* *Note on DBSCAN:* While DBSCAN achieves high silhouette on its core points, it excludes **81.1% of the corpus as noise**, making it unsuitable for complete archive indexing.  
> **Key Finding:** Content-based $k$-Means outperforms the chronological baseline by **3.2× in Silhouette**, **40% lower Davies-Bouldin**, and **+28% in NPMI Coherence**, proving that the archive is structured by conceptual topics rather than publication dates.

---

## 🏷️ Discovered Themes ($k=12$)

1. **Theme 0: Provincial Finance & Revenue** (`provincial, revenue, government, finance, imperial, expenditure`) — Vol 6
2. **Theme 1: Untouchability & Village Social Hierarchy** (`untouchables, hindus, village, untouchable, gandhi, harijans`) — Vol 5
3. **Theme 2: Ancient Hindu Law & Manu Smriti** (`manu, shudra, kshatriya, brahmin, king, vaishya, law`) — Vol 7
4. **Theme 3: Caste Annihilation & Social Philosophy** (`caste, social, religion, society, hindu, class, people`) — Vol 1, 3
5. **Theme 4: Partition of India & Pakistan** (`muslim, muslims, pakistan, hindus, congress, league`) — Vol 8
6. **Theme 5: Gold Standard & Currency Crisis** (`gold, currency, standard, silver, exchange, rupee, value`) — Vol 6
7. **Theme 6: Federal Constitutional Structure** (`federal, federation, legislature, states, constitution, executive`) — Vol 1, 2
8. **Theme 7: Depressed Classes Representation & Franchise** (`depressed, classes, representation, seats, committee, electorates`) — Vol 2
9. **Theme 8: Hindu Mythology & Ancient Deities** (`gods, king, son, brahma, indra, vishnu, krishna`) — Vol 4
10. **Theme 9: Bombay Legislative Debates & Reforms** (`amendment, house, committee, member, bombay, university`) — Vol 2
11. **Theme 10: Linguistic States & Regional Demographics** (`india, bombay, population, states, linguistic, maharashtra`) — Vol 1
12. **Theme 11: Antiquity of Shudras & Rig Vedic Roots** (`veda, shudras, vedas, rig, brahmins, aryans`) — Vol 7

---

## 🚀 How to Run

### 1. Requirements
Ensure Python 3.8+ is installed with scientific libraries:
```bash
pip install -r requirements.txt
# Requires: scikit-learn, numpy, pandas, matplotlib, pypdf
```

### 2. Execution
Run the clustering pipeline over the full dataset:
```bash
python heritage_clustering.py --data data --out results --k 12
```

### 3. Interactive Web Dashboard
Open `archive_browser.html` (or `results/archive_browser.html`) in Google Chrome, Edge, or Firefox.  
Features:
- **🏛️ Browse Archive:** Real-time multi-term search with text highlighting, volume & decade filters, and 5-star label quality rating widget.
- **🗺️ 2D Cluster Galaxy:** Interactive Canvas with smooth mouse-wheel zoom, drag-to-pan, reset view, cluster isolation, search term dot illumination, and passage tooltip preview.
- **📊 Algorithmic Benchmarks:** Interactive SVG curves for Elbow, Silhouette, Davies-Bouldin, and Calinski-Harabasz, model comparison tables, and ARI stability scores.
- **⏳ Chronology View:** Stacked decadal composition chart depicting Dr. Ambedkar's intellectual evolution from 1910s to 1950s.
- **🔬 Cluster Comparator:** Side-by-side keyword and document contrast between any two selected themes.


---

## 📁 Repository Structure

```
├── data/
│   ├── metadata.csv                     # Historical metadata (Volume, Year, Title, Author)
│   ├── Volume1.txt ... Volume8.txt      # Extracted text corpus (~2.1M words)
├── results/                             # Generated experimental outputs
│   ├── 1_choose_k.png                   # Elbow, Silhouette, DB, CH curves
│   ├── 2_method_comparison.csv          # Algorithmic benchmark matrix
│   ├── 3_pca_vs_tsne.png                # PCA & t-SNE 2D manifold maps
│   ├── 4_theme_by_decade.csv            # Historical decadal breakdown
│   ├── 4_theme_over_time.png            # Decadal topic composition chart
│   ├── 5_human_label_rating_sheet.csv   # Human rating collection rubric
│   ├── archive_browser.html             # Single-file modern interactive dashboard
│   ├── k_selection.csv                  # Hyperparameter validation metrics
│   └── summary.json                     # Statistical summary
├── archive_browser.html                 # Root dashboard ready to open directly
├── convert_pdfs.py                      # PDF extraction utility (pypdf)
├── heritage_clustering.py               # Complete ML & dashboard pipeline
├── ASSIGNMENT_REPORT.md                 # Academic report & viva defense notes
└── README.md                            # Project documentation
```

---


