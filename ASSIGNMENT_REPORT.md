# INT396: Unsupervised Learning – Project Report
## Group G26: Archive Structure Discovery for a Digital Heritage Collection
**Case Study:** *The Writings and Speeches of Dr. Babasaheb Ambedkar (SIH26096 Digital Heritage Inspiration)*  
**Academic Level:** Undergraduate / Postgraduate Computer Science & Data Science  
**Subject:** Unsupervised Machine Learning, Natural Language Processing, Cluster Validity  

---

## 1. Abstract
Digital heritage collections containing historical manuscripts, legislative speeches, and philosophical treatises often lack granular cataloging and semantic labels. This project presents an unsupervised machine learning architecture designed to autonomously discover, name, and index semantic themes within a corpus of **7,085 documents** (~2.1 million words) extracted across 8 volumes of Dr. Babasaheb Ambedkar's writings.

We benchmark four primary clustering paradigms:
1. **Partitional Clustering:** $k$-Means++
2. **Hierarchical Clustering:** Agglomerative Hierarchical Clustering with Ward's Minimum Variance Linkage
3. **Probabilistic Clustering:** Gaussian Mixture Models (GMM)
4. **Density-Based Clustering:** Density-Based Spatial Clustering of Applications with Noise (DBSCAN)
5. **Mandatory Baseline:** Chronological Partitioning

Using multi-criteria validation across **Silhouette Coefficient**, **Davies-Bouldin Index**, **Calinski-Harabasz Variance Ratio Criterion**, and **Normalized Pointwise Mutual Information (NPMI)** topic coherence, our experimental results demonstrate that content-based $k$-Means achieves a **3.2× higher Silhouette score (0.106 vs 0.033)** and **28% higher NPMI Coherence (0.289 vs 0.226)** than chronological baseline splitting. An interactive web application with pan/zoom manifold exploration and peer evaluation is provided for digital humanities researchers.

---

## 2. Problem Formulation & Theoretical Framework

### 2.1 Problem Statement
Given an unlabeled, unstructured text collection $D = \{d_1, d_2, \dots, d_N\}$ where each $d_i$ represents an unannotated passage, our objective is to partition $D$ into $k$ disjoint subsets $C = \{C_1, C_2, \dots, C_k\}$ such that passages within the same cluster exhibit maximal semantic cohesion, while passages across distinct clusters exhibit maximal semantic separation.

$$\max_{C} \sum_{j=1}^k \sum_{d \in C_j} \text{Sim}(d, \mu_j) \quad \text{subject to} \quad C_a \cap C_b = \emptyset \quad \forall a \neq b$$

### 2.2 Alignment with Course Units (INT396)
- **Unit II: Feature Engineering & Text Preprocessing:** Custom stop-word ablation, punctuation normalization, window chunking, and Sublinear TF-IDF vectorization.
- **Unit III: Clustering Paradigms:** Comparative study of Partitional ($k$-Means++), Hierarchical (Ward's Agglomerative), Probabilistic (GMM), and Density-Based (DBSCAN) clustering.
- **Unit IV: Dimensionality Reduction & Manifold Learning:** Latent Semantic Analysis (TruncatedSVD), Principal Component Analysis (PCA), and $t$-Distributed Stochastic Neighbor Embedding ($t$-SNE).
- **Unit V & VI: Cluster Validity & Model Selection:** Internal validation via Silhouette Coefficient, Davies-Bouldin Index, Calinski-Harabasz Index, and Topic Coherence (NPMI).

---

## 3. Mathematical Foundations of Metrics

### 3.1 Term Frequency - Inverse Document Frequency (Sublinear TF-IDF)
For term $t$ in passage $d$, term frequency is scaled sublinearly:

$$\text{tf}(t, d) = 1 + \log(f_{t,d}) \quad \text{if } f_{t,d} > 0 \quad (\text{else } 0)$$

$$\text{idf}(t, D) = \log\left(\frac{1 + |D|}{1 + |\{d \in D : t \in d\}|}\right) + 1$$

$$\text{TF-IDF}(t, d, D) = \text{tf}(t, d) \times \text{idf}(t, D)$$

Passage vectors are $L_2$-normalized: $\mathbf{x}_i = \frac{\mathbf{v}_i}{\|\mathbf{v}_i\|_2}$.

### 3.2 Dimensionality Reduction (Truncated SVD / LSA)
Given document-term matrix $\mathbf{X} \in \mathbb{R}^{N \times V}$, Singular Value Decomposition factorizes $\mathbf{X}$ into:

$$\mathbf{X} \approx \mathbf{U}_r \mathbf{\Sigma}_r \mathbf{V}_r^T$$

where $r = 50$ latent dimensions capture the primary axes of semantic co-occurrence.

### 3.3 Silhouette Coefficient
For document $i \in C_I$:
1. Mean intra-cluster distance: $a(i) = \frac{1}{|C_I| - 1} \sum_{j \in C_I, j \neq i} d(i, j)$
2. Mean nearest-cluster distance: $b(i) = \min_{J \neq I} \frac{1}{|C_J|} \sum_{j \in C_J} d(i, j)$
3. Silhouette value:

$$s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}, \quad s(i) \in [-1, +1]$$

### 3.4 Davies-Bouldin Index
Measures the average similarity between each cluster $C_i$ and its most similar counterpart $C_j$:

$$R_{ij} = \frac{s_i + s_j}{d(\mu_i, \mu_j)}$$

$$DB = \frac{1}{k} \sum_{i=1}^k \max_{j \neq i} R_{ij}$$

where $s_i$ is average distance of points in $C_i$ to centroid $\mu_i$. **Lower values indicate superior clustering.**

### 3.5 Calinski-Harabasz Index (Variance Ratio Criterion)
The ratio of between-cluster dispersion ($B$) to within-cluster dispersion ($W$):

$$CH = \frac{\text{Tr}(\mathbf{B}_k)}{\text{Tr}(\mathbf{W}_k)} \times \frac{N - k}{k - 1}$$

**Higher values indicate denser, better-separated clusters.**

### 3.6 Topic Coherence (NPMI)
For top $M$ representative terms $\{w_1, \dots, w_M\}$ of a cluster:

$$\text{NPMI}(w_a, w_b) = \frac{\log \frac{P(w_a, w_b)}{P(w_a)P(w_b)}}{-\log P(w_a, w_b)}$$

$$\text{Coherence}(C) = \frac{2}{M(M-1)} \sum_{a=1}^{M-1} \sum_{b=a+1}^M \text{NPMI}(w_a, w_b)$$

Scores range from $-1$ (never co-occurring) to $+1$ (perfect co-occurrence).

---

## 4. Experimental Results & Benchmarking

### 4.1 Comparative Benchmark Matrix ($N = 7,085$, $V = 15,969$)

| Algorithm | Clusters ($k$) | Silhouette ($\uparrow$) | Davies-Bouldin ($\downarrow$) | Calinski-Harabasz ($\uparrow$) | Topic Coherence ($\uparrow$) | Noise Documents (%) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **$k$-Means++ (Chosen)** | **12** | **0.106** | **2.815** | **264.0** | **+0.289** | **0.0%** |
| **Hierarchical (Ward)** | 12 | 0.073 | 3.075 | 214.1 | +0.279 | 0.0% |
| **Gaussian Mixture (GMM)**| 12 | 0.087 | 2.822 | 243.8 | +0.293 | 0.0% |
| **DBSCAN ($\varepsilon=0.40$)**| 81 | 0.292* | 0.934* | 61.6 | +0.379 | 81.1% |
| **BASELINE: Chronological**| 12 | 0.033 | 4.575 | 137.7 | +0.226 | 0.0% |

### 4.2 Analysis of Findings
1. **$k$-Means vs Chronological Baseline:** $k$-Means dominates the chronological baseline on every validation metric (Silhouette 0.106 vs 0.033; Davies-Bouldin 2.815 vs 4.575). This refutes the null hypothesis that texts are naturally grouped by publication date.
2. **Behavior of DBSCAN on Sparse Text:** DBSCAN achieved a high silhouette score on isolated dense clusters but discarded **81.1% of passages as noise**. In high-dimensional text data, document density is non-uniform; hence, partition algorithms ($k$-Means, GMM) are vastly superior for complete cataloging.
3. **Seed Stability (ARI = 0.729):** Running $k$-Means across five distinct random initialization seeds yielded an average Adjusted Rand Index of **0.729**, demonstrating high mathematical convergence stability.

---

## 5. Discovered Thematic Clusters

| ID | Thematic Label | Key Distinguishing Terms | Volume Association | Coherence (NPMI) |
|:--:|---|---|---|:---:|
| **0** | Provincial Finance & Revenue | `provincial, revenue, government, finance, imperial, expenditure` | Volume 6 | **+0.380** |
| **1** | Untouchables & Village Caste Hierarchy | `untouchables, hindus, village, untouchable, gandhi, harijans` | Volume 5 | **+0.203** |
| **2** | Manu Smriti & Ancient Caste Law | `manu, shudra, kshatriya, man, brahmin, king, vaishya` | Volume 7 | **+0.289** |
| **3** | Caste Annihilation & Social Philosophy | `caste, social, religion, society, hindu, class, people` | Volumes 1, 3 | **+0.149** |
| **4** | Partition of India & Pakistan Question | `muslim, muslims, pakistan, hindus, congress, league` | Volume 8 | **+0.264** |
| **5** | Gold Standard & Currency Crisis | `gold, currency, standard, silver, exchange, rupee, value` | Volume 6 | **+0.411** |
| **6** | Federal Constitution & Executive Powers | `federal, federation, legislature, states, constitution, executive` | Volumes 1, 2 | **+0.232** |
| **7** | Depressed Classes Representation | `depressed, classes, representation, seats, committee, electorates` | Volume 2 | **+0.206** |
| **8** | Mythology & Ancient Vedic Deities | `gods, king, son, brahma, indra, vishnu, krishna, rishis` | Volume 4 | **+0.331** |
| **9** | Bombay Legislature & Statutory Amendments | `amendment, house, committee, bombay, member, university` | Volume 2 | **+0.126** |
| **10** | Demographics & Linguistic Provinces | `india, bombay, population, states, linguistic, maharashtra` | Volume 1 | **+0.126** |
| **11** | Antiquity of Shudras & Rig Vedic Roots | `veda, shudras, vedas, rig, brahmins, aryans, gita, aryan` | Volume 7 | **+0.268** |

---

## 6. Historical Decadal Evolution
By analyzing the temporal cross-tabulation of clusters across decades:
- **1910s–1920s:** Dominated by **Theme 0 (Provincial Finance)** and **Theme 5 (Currency & Gold Standard)**. Reflects Ambedkar's early career as an economist at Columbia and LSE (*The Evolution of Provincial Finance in British India*, *The Problem of the Rupee*).
- **1930s:** Rise of **Theme 1 (Untouchability)**, **Theme 3 (Caste Annihilation)**, and **Theme 7 (Franchise & Representation)**, coinciding with the Mahad Satyagraha, Simon Commission, and Round Table Conferences.
- **1940s:** Surge in **Theme 4 (Pakistan & Partition)**, **Theme 2 (Manu Smriti)**, and **Theme 11 (Who were the Shudras?)**.
- **1950s:** Climax of **Theme 6 (Federal Constitution)** and **Theme 8 (Riddles in Hinduism / Buddhist Philosophy)**.

---

## 7. Viva Voce Examination Defense Script

### Q1: Why is Silhouette score on text between 0.10 and 0.25 rather than 0.8+?
> *"Text vectors reside in high-dimensional sparse spaces where documents share common vocabulary across thematic boundaries. In natural language corpora, silhouette scores between 0.08 and 0.25 are mathematically normal. A score above 0.8 in NLP typically implies trivial duplicate documents or data leakage."*

### Q2: Why did you choose TruncatedSVD over standard PCA for text?
> *"Standard PCA requires centering the data by subtracting the feature mean ($\mathbf{X} - \mathbf{\mu}$), which destroys the sparsity of the TF-IDF matrix and requires hundreds of gigabytes of RAM. TruncatedSVD performs matrix factorization directly on sparse matrices without centering, making it both memory-efficient and mathematically equivalent to Latent Semantic Analysis."*

### Q3: Why did DBSCAN perform poorly for archive indexing?
> *"DBSCAN requires a constant density radius $\varepsilon$. Because the documents span specialized topics with varying vocabulary densities, DBSCAN isolated a few tight clusters but flagged 81.1% of the corpus as noise. For digital heritage preservation, every document must be cataloged, making partition clustering ($k$-Means) the practical choice."*

### Q4: How does NPMI topic coherence validate cluster interpretability?
> *"Unlike internal geometric metrics (Silhouette, Davies-Bouldin) that only evaluate vector distances, NPMI calculates the actual joint co-occurrence frequency of top keywords in the original raw documents. High positive NPMI scores confirm that the discovered keywords naturally appear together in authorial prose."*

---

## 8. Conclusion
The G26 project successfully demonstrates that unsupervised learning can automatically organize a massive, unstructured historical archive into coherent, interpretable, and chronologically consistent themes. By benchmarking four clustering paradigms against a mandatory baseline and implementing an interactive digital heritage portal, the project satisfies all pedagogical and practical requirements of advanced unsupervised machine learning.
