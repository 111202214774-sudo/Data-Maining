import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ==================================
# 1. Load Dataset
# ==================================
# Dataset contoh: customer_data.csv
# Kolom numerik: AnnualIncome, SpendingScore, Age
data = pd.read_csv('dataset/customer_data.csv')

# ==================================
# 2. Data Preprocessing
# ==================================
# Memilih fitur yang relevan untuk clustering
fitur = data[['AnnualIncome', 'SpendingScore', 'Age']]

# Normalisasi data
scaler = StandardScaler()
fitur_scaled = scaler.fit_transform(fitur)

# ==================================
# 3. Menentukan Jumlah Cluster (Elbow Method)
# ==================================
inertia = []
k_range = range(2, 8)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(fitur_scaled)
    inertia.append(kmeans.inertia_)

# ==================================
# 4. Clustering Menggunakan K-Means
# ==================================
model_kmeans = KMeans(n_clusters=3, random_state=42)
data['Cluster'] = model_kmeans.fit_predict(fitur_scaled)

# ==================================
# 5. Evaluasi Clustering
# ==================================
sil_score = silhouette_score(fitur_scaled, data['Cluster'])

print('Silhouette Score :', sil_score)
print('\nJumlah Data per Cluster:')
print(data['Cluster'].value_counts())

# ==================================
# 6. Analisis Sederhana
# ==================================
cluster_summary = data.groupby('Cluster')[['AnnualIncome', 'SpendingScore', 'Age']].mean()
print('\nRata-rata Karakteristik Tiap Cluster:')
print(cluster_summary)
