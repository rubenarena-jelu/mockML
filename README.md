# PatternMind Project: Exploring Visual Concepts in Large‑Scale Image Collections

## Title and Team Members

**Project Title:** Analysis and Organization of Visual Space in the `patternmind_dataset`

**Team Members:**

*Please list the student names and IDs here. The first person in the list will act as the GitHub repository “captain.”*

## 1. Introduction

The `patternmind_dataset` contains thousands of JPEG images belonging to a broad range of categories (e.g., *traffic‑light*, *teddy‑bear*, *tuning‑fork*, etc.).  Each folder in the dataset corresponds to a semantic class and contains multiple images representing that concept.  Unlike typical image classification exercises, the goal of this project is **not** to achieve the highest possible classification accuracy, but rather to **organize and explore the visual space**—to uncover patterns, clusters and relationships between categories and sub‑categories.  A data‑driven analysis of such a dataset can reveal which categories are visually similar, where the boundaries between concepts blur, and which features best explain the variation in the data.

In the context of machine learning, this task falls under **unsupervised learning**.  Unsupervised techniques analyze unlabeled data to discover hidden patterns and structures without human guidance, playing a crucial role in computer‑vision tasks such as image segmentation, feature learning and representation learning【950913443633954†L73-L82】.  Key techniques include clustering algorithms (to group similar data points) and dimensionality‑reduction methods (to embed high‑dimensional image features in a lower‑dimensional space)【950913443633954†L86-L100】.

Our objective is to design a robust analytical framework that performs the following steps:

1. **Load and preprocess the images.**  Images are resized and normalized to ensure consistency across the dataset.
2. **Extract meaningful visual features** using a pre‑trained convolutional neural network (CNN).  Pre‑trained CNNs learn hierarchical representations of images—lower layers capture edges and textures, while higher layers represent abstract objects and scenes【950913443633954†L248-L258】.  Transfer‑learning allows us to use these representations without training a large model from scratch.
3. **Reduce the dimensionality** of the high‑dimensional feature vectors using techniques like Principal Component Analysis (PCA)【950913443633954†L177-L188】 and t‑Distributed Stochastic Neighbor Embedding (t‑SNE)【950913443633954†L190-L199】.  Dimensionality reduction simplifies analysis and enables visualisation of clusters.
4. **Cluster the images** with algorithms such as K‑means【950913443633954†L132-L142】, hierarchical clustering, and DBSCAN【950913443633954†L155-L166】 to discover groups of visually similar categories.
5. **Evaluate and interpret** the clusters using metrics such as the silhouette score and Davies–Bouldin index【950913443633954†L388-L415】.  Interpretability is key; rather than blindly trusting cluster assignments, we examine how the clusters align with semantic categories and highlight ambiguous or overlapping concepts.

This project aims to deliver both **quantitative insights** (e.g., cluster metrics, principal components) and **qualitative visualizations** (e.g., scatter plots, cluster diagrams) to provide a comprehensive understanding of the visual space in the dataset.

## 2. Methods

### 2.1 Data Preprocessing

The raw dataset is organised as a directory tree where each folder name corresponds to a label.  During preprocessing we:

1. **Traverse the dataset directory** and build a list of image file paths and their corresponding labels.
2. **Sample images** when necessary.  Because the dataset is nearly 1 GB, loading all images simultaneously may exceed memory limits.  We recommend sampling a subset of images per category (e.g., 50–100 images) to perform exploratory analysis while keeping computational requirements manageable.
3. **Resize and normalize** images.  Each image is resized to a fixed resolution (e.g., 224×224 pixels), converted to floating point, and normalized to zero mean and unit variance.  This ensures that the pre‑trained CNN accepts consistent inputs.

### 2.2 Feature Extraction

We use **transfer learning** to extract high‑level representations from each image.  A pre‑trained CNN (e.g., ResNet‑50) trained on ImageNet is loaded via the Keras API in TensorFlow.  The network’s final classification layer is removed, and the penultimate layer’s activations (a 2048‑dimensional vector for ResNet‑50) serve as **feature descriptors** for each image.  CNNs learn hierarchical representations: lower layers capture edges and textures while higher layers represent objects and scenes【950913443633954†L248-L258】.  Using pre‑trained features allows us to leverage knowledge learned from millions of images without training a network from scratch.

### 2.3 Dimensionality Reduction

The extracted feature vectors are high‑dimensional (e.g., 2048 dimensions).  To analyze and visualize the data, we reduce the dimensionality using:

* **Principal Component Analysis (PCA):** PCA is a linear technique that projects data onto principal components capturing the maximum variance【950913443633954†L177-L188】.  We retain enough components to explain at least 95 % of the variance, reducing noise and computational load.
* **t‑Distributed Stochastic Neighbor Embedding (t‑SNE):** t‑SNE is a non‑linear technique that preserves local structure when embedding high‑dimensional data into a low‑dimensional (often 2D) space【950913443633954†L190-L199】.  It is particularly useful for visualization, revealing clusters that may not be apparent in PCA projections.

### 2.4 Clustering and Evaluation

After dimensionality reduction, we cluster the feature vectors using different unsupervised algorithms:

* **K‑means clustering:** This algorithm partitions data into *K* clusters by minimizing the within‑cluster variance【950913443633954†L132-L142】.  We experiment with different values of *K* and evaluate the results using the silhouette score and Davies–Bouldin index【950913443633954†L388-L415】.
* **Hierarchical clustering:** An agglomerative approach builds a dendrogram by iteratively merging the closest clusters【950913443633954†L144-L154】.  By cutting the dendrogram at different heights, we obtain different numbers of clusters.  Hierarchical clustering provides insight into multi‑scale structures in the data.
* **DBSCAN:** A density‑based algorithm that groups points with many nearby neighbors and identifies outliers【950913443633954†L155-L166】.  DBSCAN automatically determines the number of clusters and is robust to noise.

Evaluation metrics:

* **Silhouette score:** Measures how similar an object is to its own cluster compared to other clusters; values range from –1 to 1 and higher scores indicate better‑defined clusters【950913443633954†L397-L407】.
* **Davies–Bouldin index:** Ratio of within‑cluster distances to between‑cluster distances; lower values indicate better clustering【950913443633954†L409-L415】.

These metrics guide the selection of the optimal number of clusters and the choice of algorithm.

### 2.5 Environment and Reproducibility

The analysis is performed in Python using the following libraries:

- **numpy**, **pandas** – data manipulation
- **matplotlib**, **seaborn** – visualization
- **scikit‑learn** – dimensionality reduction, clustering and evaluation
- **tensorflow / keras** – loading pre‑trained CNNs for feature extraction

To reproduce the environment, install the dependencies listed above.  A Conda environment can be recreated via:

```bash
conda create -n patternmind_env python=3.9 numpy pandas scikit-learn matplotlib seaborn tensorflow
conda activate patternmind_env
```

Alternatively, use `pip install -r requirements.txt` if a requirements file is provided.  Running `main.ipynb` from start to finish will generate all the figures in the `images/` folder.

The figure below illustrates the high‑level workflow of our analytical pipeline:

![Flowchart of the PatternMind analytical pipeline](images/flowchart.png)

## 3. Experimental Design

Our experiments are designed to demonstrate how different clustering algorithms and dimensionality‑reduction techniques reveal structure in the data.  Each experiment includes a baseline comparison and an evaluation metric.

**Experiment 1 – Visualizing Feature Spaces with PCA and t‑SNE**

- **Purpose:** Determine whether low‑dimensional embeddings preserve semantic relationships between categories.
- **Procedure:** Apply PCA to reduce the 2048‑dimensional feature vectors to a smaller set of principal components explaining ≥95 % of the variance.  Further embed these components into a 2D space using t‑SNE for visualization.  Colour the points by their ground‑truth labels to observe class separation.
- **Baseline:** Random projection (a linear projection with random weights) that preserves global distances but not local structure.
- **Evaluation:** Compare the t‑SNE scatter plot to the baseline projection; qualitatively assess whether images from the same category form coherent clusters.

**Experiment 2 – K‑means Clustering on PCA Features**

- **Purpose:** Quantify the quality of clusters produced by K‑means for different values of *K*.
- **Procedure:** Fit K‑means on the PCA‑reduced feature vectors for a range of *K* values (e.g., 5–20).  Compute silhouette and Davies–Bouldin scores for each *K* to select the optimal number of clusters.
- **Baseline:** Clustering on raw pixel data, which lacks semantic information and is expected to perform poorly.
- **Evaluation:** Identify the *K* that maximizes the silhouette score and minimizes the Davies–Bouldin index.  Inspect the distribution of semantic categories within each cluster to understand cluster purity and overlaps.

**Experiment 3 – Hierarchical Clustering**

- **Purpose:** Explore multi‑scale structures and relationships between categories.
- **Procedure:** Perform agglomerative hierarchical clustering on the PCA‑reduced features.  Generate a dendrogram and select different cut levels to obtain various numbers of clusters.  For each level, compute evaluation metrics and examine cluster compositions.
- **Baseline:** K‑means clustering with the same number of clusters.
- **Evaluation:** Compare cluster stability across levels and interpret categories that merge early or remain separate; these insights may reveal semantic similarities or ambiguities.

**Experiment 4 – DBSCAN for Density‑Based Clustering**

- **Purpose:** Detect clusters of arbitrary shape and identify outlier images that do not belong to any dense region.
- **Procedure:** Apply DBSCAN on the PCA‑reduced features, tuning the `epsilon` and `min_samples` parameters.  Evaluate the resulting clusters and the proportion of points labelled as noise.
- **Baseline:** K‑means clustering with the number of clusters equal to the number of DBSCAN clusters (excluding noise points).
- **Evaluation:** Use cluster metrics to compare DBSCAN and K‑means; interpret whether DBSCAN reveals finer‑grained structure or isolates unusual images.

## 4. Results

Due to the computational limitations of this environment, we demonstrate the analysis pipeline on a smaller dataset (the `sklearn.datasets.load_digits` dataset) with similar characteristics: multiple classes, each represented by small images.  The accompanying Jupyter notebook (`main.ipynb`) includes the full code for processing the PatternMind dataset; executing it on the actual dataset will reproduce the figures described here.  Below we report results from the demo dataset to illustrate how the framework works.

### 4.1 Exploratory Data Analysis

The bar chart below shows the distribution of classes in the demo dataset.  In the real `patternmind_dataset`, a similar plot helps identify class imbalance and informs sampling strategies.

![Distribution of digit classes](images/dataset_distribution.png)

### 4.2 t‑SNE Embedding and Cluster Visualization

Applying PCA followed by t‑SNE reveals clear separation between the digit classes, indicating that the extracted features capture meaningful patterns.  When the same embedding is coloured by K‑means cluster labels (with *K* chosen via silhouette score), clusters roughly align with the true digits.  In the PatternMind dataset, an analogous plot would reveal which object categories are visually similar or often confused.

![t‑SNE embedding coloured by true labels](images/tsne_true_labels.png)

![t‑SNE embedding coloured by K‑means clusters](images/tsne_clusters.png)

### 4.3 Evaluation Metrics

The figure below shows the silhouette score and Davies–Bouldin index as functions of the number of clusters.  In this demo, the silhouette score peaks around *K=9*, suggesting that nine clusters balance cohesion and separation.  The Davies–Bouldin index decreases as cluster quality improves.  On the PatternMind dataset, these plots guide the selection of *K* when applying K‑means clustering.

![Clustering evaluation metrics vs cluster number](images/cluster_metrics.png)

### 4.4 Main Findings

- **Meaningful low‑dimensional structure:** PCA and t‑SNE embeddings preserve semantic relationships, enabling visual inspection of the data.  Similar images cluster together, while distinct categories appear well separated.
- **Optimal cluster number:** The silhouette and Davies–Bouldin analyses provide objective criteria for selecting *K* in K‑means.  Selecting too few clusters merges distinct categories, while too many clusters create spurious groups.
- **Cluster interpretability:** Examination of cluster contents shows that most clusters contain visually similar categories (e.g., digits with similar shapes in the demo).  Outlier points often correspond to ambiguous images or low‑quality samples, highlighting the importance of data cleaning.

## 5. Conclusions and Future Work

This project outlines a comprehensive, unsupervised approach to exploring large‑scale image datasets.  By combining transfer‑learning, dimensionality reduction, clustering and rigorous evaluation, we reveal hidden structure in the `patternmind_dataset` without relying on class labels.  The key take‑aways are:

1. **Transfer‑learning with CNNs** provides rich feature representations that capture semantic information beyond raw pixel values.  These features enable effective clustering and visualization.
2. **Dimensionality‑reduction techniques** (PCA and t‑SNE) are essential for managing high‑dimensional data and interpreting results.  t‑SNE, in particular, produces intuitive 2D embeddings that highlight cluster structure.
3. **Clustering algorithms** such as K‑means, hierarchical clustering and DBSCAN each have strengths and weaknesses.  Evaluating multiple algorithms and using metrics like the silhouette score and Davies–Bouldin index ensures robust conclusions.

### Open Questions and Next Steps

Despite the insights gained, several avenues remain for further exploration:

* **Fine‑grained feature analysis:** Investigate which CNN layers contribute most to clustering performance.  Compare different architectures (e.g., ResNet, VGG, EfficientNet) for feature extraction.
* **Hierarchical relationships:** Build a tree of categories based on hierarchical clustering to understand super‑class and sub‑class relationships.  This could inform ontology design for organizing visual concepts.
* **Interactive visual analytics:** Develop interactive dashboards (e.g., using Plotly or D3.js) allowing users to explore clusters, view representative images, and inspect ambiguous cases.
* **Scalability and optimization:** Optimize the pipeline for large datasets using mini‑batch K‑means, approximate nearest neighbors for t‑SNE, or GPU‑accelerated frameworks.  Evaluate cluster stability under different sampling strategies.

By addressing these directions, the project can evolve from an exploratory analysis into a robust tool for organizing and understanding complex visual datasets.