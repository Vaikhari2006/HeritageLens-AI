# HeritageLens AI – Historical Archive Theme Discovery

An unsupervised learning project that discovers hidden thematic patterns in historical texts using machine learning and interactive data visualization.

**Course:** INT396 – Unsupervised Learning  
**Team:** Vaikhari Sanjay Matte & Ishu Pal  
**Institution:** Lovely Professional University

---

## 🔗 Project Links

- **GitHub Repository:** [HeritageLens-AI](https://github.com/Vaikhari2006/HeritageLens-AI)
- **Live Project:** [Open HeritageLens AI](https://vaikhari2006.github.io/HeritageLens-AI/)

---

## 📖 Overview

HeritageLens AI is an unsupervised text clustering system designed to discover thematic structures in historical archives without predefined labels.

The project analyzes eight volumes of *Dr. Babasaheb Ambedkar: Writings and Speeches*, transforming large collections of historical text into organized thematic groups.

The system uses TF-IDF, Latent Semantic Analysis (LSA), and multiple clustering algorithms to identify related passages and compare their performance.

**Dataset Statistics:**
- 8 historical volumes
- 7,085 text passages
- Approximately 2.1 million words
- 12 discovered thematic clusters

## ⚙️ Methodology

The project follows an end-to-end machine learning pipeline:

1. **Text Extraction:** Extracting text from historical PDF documents.
2. **Preprocessing:** Lowercasing, removing non-alphabetic characters, and eliminating stop words.
3. **Feature Extraction:** Sublinear TF-IDF using unigram features.
4. **Dimensionality Reduction:** Truncated SVD (LSA) with 50 components.
5. **Normalization:** L2 normalization of reduced feature vectors.
6. **Clustering:** Comparing four different clustering algorithms.
7. **Evaluation:** Comparing clustering quality using mathematical evaluation metrics.

### Algorithms Compared

| Algorithm | Approach |
|---|---|
| K-Means++ | Partitional clustering |
| Agglomerative (Ward) | Hierarchical clustering |
| Gaussian Mixture Model | Probabilistic clustering |
| DBSCAN | Density-based clustering |
| Chronological Baseline | Date-based comparison |

**Selected Model:** K-Means++ with 12 clusters.

## 📊 Experimental Results

The algorithms were evaluated using Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index, and NPMI Topic Coherence.

| Algorithm | Silhouette | Davies-Bouldin | NPMI |
|---|---:|---:|---:|
| **K-Means++** | **0.106** | **2.815** | 0.289 |
| Ward | 0.073 | 3.075 | 0.279 |
| GMM | 0.087 | 2.822 | **0.293** |
| DBSCAN | 0.292* | 0.934* | 0.379 |
| Chronological Baseline | 0.033 | 4.575 | 0.226 |

*DBSCAN's scores are calculated only on its non-noise points. It labels 81.1% of passages as noise.*

**Key Findings:**
- K-Means++ achieved the best geometric performance among full-coverage clustering methods.
- It successfully assigned all 7,085 passages.
- Its Silhouette score was approximately 3.2 times that of the chronological baseline.
- Its average stability across random initializations was ARI 0.729.
- GMM achieved slightly higher NPMI coherence, but lower geometric performance.

## 🏷️ Discovered Themes

The selected K-Means++ model identified 12 major themes:

1. Provincial Finance and Revenue
2. Untouchability and Village Social Hierarchy
3. Manu Smriti and Ancient Caste Law
4. Caste, Society and Social Philosophy
5. Partition of India and Pakistan
6. Gold Standard and Currency
7. Federation and Executive Powers
8. Depressed Classes Representation
9. Mythology and Vedic Deities
10. Bombay Legislature and Amendments
11. Demographics and Linguistic Provinces
12. Shudras and Rig Vedic Roots

These themes are interpretive labels based on the clusters' top keywords and are intended for exploratory analysis.

## 🖥️ Interactive Dashboard

HeritageLens AI includes an interactive web dashboard (`index.html` / `archive_browser.html`) for exploring the discovered archive structure.

**Key Features:**

- **Archive Browser:** Search historical passages with keyword highlighting and volume/decade filters.
- **2D Cluster Visualization:** Explore passage distributions with zooming, panning, and cluster isolation.
- **Algorithm Comparison:** Compare clustering algorithms through evaluation metrics and benchmark visualizations.
- **Chronology View:** Explore thematic composition across decades.
- **Cluster Comparator:** Compare keywords and passages from different clusters.
- **Human Evaluation:** Rate discovered themes for further qualitative assessment.

## 📁 Project Structure

```text
HeritageLens-AI/
│
├── data/
│   ├── metadata.csv
│   └── Volume1.txt ... Volume8.txt
│
├── pdfs/
│   └── Original historical PDF documents
│
├── results/
│   ├── Clustering evaluation outputs
│   ├── PCA and t-SNE visualizations
│   ├── Theme analysis
│   ├── Benchmark results
│   └── Interactive dashboard
│
├── outputs/
│   └── Generated project outputs
│
├── convert_pdfs.py
├── heritage_clustering.py
├── index.html
├── ASSIGNMENT_REPORT.md
├── README.md
└── requirements.txt
```

*Note: The repository also contains additional experimental result directories and generated files.*

## 🚀 Installation and Execution

**1. Clone the repository**

```bash
git clone https://github.com/Vaikhari2006/HeritageLens-AI.git
cd HeritageLens-AI
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

Required libraries include:
- scikit-learn
- NumPy
- pandas
- Matplotlib
- pypdf

**3. Run the clustering pipeline**

```bash
python heritage_clustering.py --data data --out results --k 12
```

**4. Open the dashboard**

Open `index.html` or the generated `archive_browser.html` in a modern web browser.

## 📚 Dataset

**Dataset Name:** Dr. Babasaheb Ambedkar: Writings and Speeches (Volumes 1–8)

**Source:** Ministry of External Affairs, Government of India.

[Access the MEA Online Collection](https://www.mea.gov.in/)

Additional catalogue references:
- [JNU Library Resource](https://libblog.jnu.ac.in/?p=2768)
- [Indiana University – Volume 1 Catalogue](https://dlc.dlib.indiana.edu/dlc/items/ec1f3008-e4a0-47e1-8c6e-9657a796fbc8/full)

## ⚠️ Limitations

- TF-IDF captures vocabulary patterns rather than complete semantic meaning.
- Passage boundaries may split arguments across different chunks.
- Cluster separation is modest, with a Silhouette score of 0.106.
- The number of clusters (k = 12) is a selected configuration, not an automatically proven optimum.
- Historical dates are available at volume level rather than individual passage level.
- Discovered themes require human interpretation and expert validation.

## 🔮 Future Scope

- Experimenting with transformer-based semantic embeddings.
- Improving passage-level historical metadata.
- Exploring automatic cluster-count selection.
- Conducting expert evaluation of discovered themes.
- Improving cluster interpretability and archive navigation.

---

**HeritageLens AI**  
*Making historical knowledge easier to explore through unsupervised learning.*
