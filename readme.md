# Software Development Project 2 – Neural LSH

**Team members:**  
- Konstantinos Fagogenis (sdi2100199)  
- Nikolaos Vourtsanis (sdi2200022)

---

## 1. Purpose

The goal of the project is to implement and evaluate a **Neural LSH** index for approximate k-nearest neighbor search (Approximate k-NN) on high-dimensional data (MNIST, SIFT).  

We want:

- to drastically reduce the **search time** compared to brute-force,  
- while keeping **Recall** as high as possible and the Approximation Factor close to 1,  
- and to qualitatively compare our method with the classic methods of Project 1 (LSH, Hypercube, IVF-Flat, IVFPQ).

---

## 2. Brief description of the Neural LSH method

The idea is to “split” the dataset into **blocks (buckets)** so that:

- points that are close (in the k-NN graph) belong to the same block,
- and then we use a **neural network (MLP)** to send each query to the correct block.

The pipeline has two phases:

1. **Offline (index construction)**  
   - We load the dataset and keep a subset (MNIST: n=2000, SIFT: n=20000).  
   - We build a **k-NN graph** (k=10) over the points.  
   - We use **KaHIP** to do **graph partitioning** into B blocks (e.g. B=8,16,32 for MNIST).  
   - We get a block label for each point and train an **MLP** that, given a vector x, predicts the block-id.  
   - From the labels we build **inverted lists** (block → list of point indices) and save to disk:
     - vectors X,  
     - blocks,  
     - inverted lists,  
     - the trained model.

2. **Online (query answering)**  
   For each query q:
   - we pass q through the MLP and get probabilities for all blocks,  
   - we select the best block (top-1),  
   - we compute distances only to the points of this block and find the k nearest,  
   - we also compute the **true** k-NN (brute-force over the whole dataset) to measure the metrics (AF, Recall, times).

This way the cost per query drops roughly from \(O(n)\) (brute-force) to \(O(n/B)\) (block size), plus a very small forward pass cost in the MLP.

---

## 3. Experimental setup

### 3.1 Datasets

- **MNIST**
  - 28×28 images → 784-dimensional vector.
  - We used a subset of **n = 2000** points.
  - Metric: Euclidean distance (L2).

- **SIFT**
  - 128-dimensional vector (SIFT descriptors).
  - We used a subset of **n = 20000** points.
  - Metric: Euclidean distance (L2).

### 3.2 Neural LSH parameters

- **k (neighbors)**: k = 10 (both for the k-NN graph and for the final k-NN query).  
- **Number of blocks B**:
  - MNIST: B ∈ {8, 16, 32}  
  - SIFT: B ∈ {32, 64, 128}
- **MLP**:
  - Two hidden layers (512 and 256 units, ReLU),
  - Softmax output with B classes (one block per class),
  - 10 epochs, batch size 256, learning rate 1e-3 (Adam).

The number of queries in each experiment is small (5 queries), in the same spirit as the evaluation of Project 1.

### 3.3 Metrics

For each experiment we measure:

- **Average Approximation Factor (AF)**  
  \[
  AF = \frac{d(q, \hat{n}_1)}{d(q, n_1)}
  \]
  where \(\hat{n}_1\) is the 1st approximate neighbor and \(n_1\) the 1st true one.

- **Recall@N** (here N = k = 10)  
  What percentage of the true k-NN are found within the set of the k approximate ones.

- **tApprox**: average approximate search time per query (sec).  
- **tTrue**: average brute-force search time per query (sec).  
- **QPS (Queries Per Second)**:  
  \[
  QPS = \frac{1}{tApprox}
  \]

---

## 4. Results and discussion

### 4.1 MNIST (n = 2000, k = 10)

Results for various values of blocks B (C++ backend for the k-NN graph):

| Dataset | B (blocks) | AF  | Recall | QPS        | tApprox  | tTrue   |
|--------|------------|-----|--------|------------|----------|---------|
| MNIST  | 8          | 1.0 | 0.88   | 85.83      | 0.01165  | 0.00817 |
| MNIST  | 16         | 1.0 | 0.90   | 423.71     | 0.00236  | 0.00669 |
| MNIST  | 32         | 1.0 | 0.84   | 658.61     | 0.00152  | 0.00471 |

**Comments:**

- **AF = 1.0 everywhere** → the first approximate neighbor is essentially the same as the true first neighbor.  
  This shows that, at least for the 1st neighbor, Neural LSH does not “hurt” the quality.

- **Trade-off Recall – QPS:**
  - From B=8 → B=16:
    - Recall rises from 0.88 to 0.90,
    - QPS skyrockets from ~86 to ~424 (≈ 5x faster).
  - From B=16 → B=32:
    - Recall drops to 0.84,
    - QPS rises even further (~659).

  So:
  - **Few blocks (B=8)**: larger blocks, higher Recall but slow search.  
  - **Many blocks (B=32)**: small blocks, very fast search, but we now “lose” a portion of the true neighbors.  

- **“Sweet spot”:**
  - For MNIST, **B = 16** seems to be the most balanced choice:
    - Recall 0.90 (very good),
    - QPS ~424 (significant speedup compared to brute-force).

### 4.1.1 sklearn backend (MNIST)

For B = 16, with the sklearn backend instead of C++:

| Dataset | Backend  | B | AF  | Recall | QPS    | tApprox   | tTrue    |
|--------|----------|---|-----|--------|--------|-----------|----------|
| MNIST  | sklearn  |16 | 1.0 | 0.90   | 91.83  | 0.01089   | 0.01986  |

**Comment:**  
The search code is the same, but the environment/implementation greatly affects the time (Python vs C++ etc.). With the sklearn backend the QPS drops sharply (~92 instead of ~424); nevertheless, the Recall remains the same (0.90), since the logic of the index does not change.

---

### 4.2 SIFT (n = 20000, k = 10)

Results for different blocks (C++ backend):

| Dataset | B (blocks) | AF  | Recall | QPS        | tApprox  | tTrue   |
|--------|------------|-----|--------|------------|----------|--------|
| SIFT   | 32         | 1.0 | 0.68   | 340.58     | 0.00294  | 0.00925 |
| SIFT   | 64         | 1.0 | 0.62   | 577.08     | 0.00173  | 0.00900 |
| SIFT   | 128        | 1.0 | 0.54   | 236.01     | 0.00424  | 0.00979 |

**Comments:**

- **AF = 1.0** here too → the first distance is very well approximated, even though the Recall for the 10 neighbors is lower than on MNIST.

- **Recall:**
  - B = 32 → Recall = 0.68  
  - B = 64 → Recall = 0.62  
  - B = 128 → Recall = 0.54  

  SIFT is a harder dataset (d=128, a more “sparse” high-dimensional space). The more blocks we split into, the more likely it is that some of the true 10 neighbors end up in other blocks that we do not examine.

- **QPS:**
  - Up to B = 64, the QPS increases (as we expect: smaller blocks → fewer distance computations).
  - At B = 128, the QPS drops again (~236). This shows that in practice:
    - the code overhead/small number of queries/asymmetry in block sizes can affect the numbers,  
    - it is not always “more blocks = free gain”.

- **Overall for SIFT:**
  - Neural LSH gives QPS from ~236 to ~577, compared to tTrue ~0.009 sec per query (brute-force).
  - The Recall, however, is clearly lower than on MNIST (0.54–0.68).

### 4.2.1 sklearn backend (SIFT)

For B = 64:

| Dataset | Backend | B  | AF  | Recall | QPS    | tApprox   | tTrue    |
|--------|---------|----|-----|--------|--------|-----------|----------|
| SIFT   | sklearn | 64 | 1.0 | 0.58   | 186.86 | 0.00535   | 0.01537  |

**Comment:**  
Again we see that with the sklearn backend the time suffers (QPS ~187 instead of ~577 with C++), while the quality (Recall, AF) remains similar. Essentially only the speed of the implementation changes, not the algorithm.

---

### 4.3 Comparison with Project 1 methods (qualitative)

Without writing out all the numbers of Project 1, we can make some **qualitative comparisons**:

- **With IVF-Flat / IVF-PQ:**
  - IVF-Flat: does clustering with k-means and builds inverted lists per cluster.  
  - Neural LSH: does partitioning with KaHIP (on a k-NN graph) and builds inverted lists per block.
  - Common idea: “take the query to a few buckets, not to the whole dataset”.
  - Difference:
    - IVF-Flat uses **geometric centers** (centroids),
    - Neural LSH uses **graph partitioning + MLP** (data-aware blocks that respect the structure of the k-NN graph).

- **With LSH / Hypercube:**
  - LSH/Hypercube: the buckets are defined by random projections, so they do not “know” the structure of the dataset.
  - Neural LSH: the blocks come from the k-NN graph → points that are truly close in L2 have a higher probability of ending up in the same block.
  - In theory this can give **better Recall for the same QPS**.

- **In practice:**  
  - On MNIST, with the right choice of B (e.g. 16) we achieve:
    - Recall ~0.90,
    - QPS ~400–600 (depending on backend),
    - AF ~1.0.
  - These are comparable to or even better than several IVF/LSH settings of Project 1, especially if we care a lot about the first neighbor.

---

## 5. Conclusions

### 5.1 Conclusions

1. Neural LSH achieves a **very good approximation of the 1st neighbor** (AF ≈ 1.0) on both MNIST and SIFT.  
2. There is a strong **trade-off between Recall and QPS**:
   - more blocks → faster search but lower Recall,
   - fewer blocks → slower search but better Recall.
3. On MNIST, values such as **B = 16** give very balanced results (Recall 0.90, high QPS).  
4. On SIFT, the Recall is lower (0.54–0.68), which is expected due to the difficulty of the dataset and the few queries.  
5. Compared to the classic methods of Project 1, Neural LSH:
   - follows the same philosophy as IVF-Flat / IVF-PQ,
   - but uses **learning (MLP)** and **graph partitioning** instead of simple k-means clustering or random projections.
---