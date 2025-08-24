# 🎧 Music Recommender with KMeans Clustering + PCA

This is a mini recommendation system built using unsupervised learning techniques on high-dimensional music embedding data.
It uses **PCA** for dimensionality reduction and **KMeans clustering** to identify similar songs, and provides recommendations based on user listening history.

---

## 🚀 Overview

- **Input:** User-selected songs (from cohort presets or manual selection)
- **Algorithm:** 
  - PCA reduces embedding vectors (768D → 4D)
  - KMeans assigns clusters in PCA space
- **Output:** A recommended song from the most-listened cluster, closest to the centroid

---

## 🧠 Key Concepts

| Concept | Description |
|--------|-------------|
| 🎼 Music Embeddings | Numeric vector representation of songs |
| 🔄 PCA | Principal Component Analysis compresses 768D → 4D |
| 🧪 KMeans | Clusters songs based on similarity in PCA space |
| 📌 Recommendation Logic | Recommends song from user's most-listened cluster, closest to its centroid |

---

## 🖥️ App Features

- ✅ Interactive UI built with **Streamlit**
- ✅ Choose from **predefined cohorts** or pick songs manually
- ✅ See **cluster-based recommendation** in real time
- ✅ Visual + textual explanation of logic

---

## 📁 Project Structure

```
music-recommendation/
│
├── recommender.py           # Streamlit app (main entrypoint)
├── clustering.ipynb         # Notebook that trains PCA + KMeans
├── data/
│   └── music_embeds.csv     # Embedding data for all songs
│
├── kmeans_model.pkl         # Trained KMeans model
├── pca_model.pkl            # Trained PCA model
├── README.md                # You're reading it!
```

---

## 📦 Setup Instructions

1. **Clone the repo:**

```bash
git clone https://github.com/mjcolon218/music-recommendation.git
cd music-recommendation
```

2. **Install dependencies:**

```bash
pip install -r requirements.txt
```

3. **Run the app:**

```bash
streamlit run recommender.py
```

---

## 🧪 Training Your Own Model

To retrain PCA and KMeans using `clustering.ipynb`:

```python
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import joblib

pca = PCA(n_components=4)
X_pca = pca.fit_transform(X_scaled)
joblib.dump(pca, "pca_model.pkl")

kmeans = KMeans(n_clusters=5, random_state=42)
kmeans.fit(X_pca)
joblib.dump(kmeans, "kmeans_model.pkl")
```

---

## 📊 Recommendation Logic

1. User selects known songs
2. PCA compresses their embeddings to 4D
3. KMeans identifies cluster of each song
4. Most common cluster is chosen
5. A **new song** in that cluster is selected based on proximity to the centroid

---

## 📚 Educational Value

This project teaches:
- Real-world usage of **unsupervised learning**
- Importance of consistent **data transformation**
- How to build interactive ML prototypes using **Streamlit**
- Conceptual connections between **clusters**, **embeddings**, and **recommendations**

---

## 🙋‍♂️ Author

**Maurice J. Colon**  
Data Science Instructor & AWS Analytics Consultant  
📍 Bronx, NY  
🔗 GitHub: [github.com/mjcolon218](https://github.com/mjcolon218)
