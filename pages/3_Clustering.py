import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

# --- Configuration de la page ---
st.set_page_config(page_title="Q3: Clustering", layout="wide")
st.title("🤖 Question 3 : Profils naturels de patients")

# --- Chargement sécurisé des données ---
@st.cache_data
def load_data():
    chemin_csv = "data/patients_paludisme.csv"
    if os.path.exists(chemin_csv):
        return pd.read_csv(chemin_csv)
    return None

df = load_data()

if df is None:
    st.error("Le fichier `data/patients_paludisme.csv` est introuvable.")
    st.info("Veuillez d'abord exécuter `data/generator.py` pour générer les données.")
    st.stop()

col_temp = "Température corporelle à l'admission (°C)"
col_densite = "Densité parasitaire (parasites/µL de sang)"

st.write("L'objectif ici est de voir si, sans tenir compte du diagnostic final du médecin, les patients se regroupent naturellement en fonction de leur température et de leur densité parasitaire.")

# --- Étape 1 : Standardisation ---
st.markdown("### 1. Préparation des données (Standardisation)")
st.write("La température (autour de 38-40) et la densité parasitaire (en milliers) n'ont pas du tout la même échelle. Pour que l'algorithme de clustering fonctionne correctement, nous devons les centrer et les réduire.")

X = df[[col_temp, col_densite]]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

st.success("Données standardisées avec succès.")

# --- Étape 2 : Méthode du coude ---
st.markdown("### 2. Choix du nombre de groupes (Méthode du coude)")
st.write("Nous calculons l'inertie intra-classe pour déterminer le nombre optimal de clusters ($k$). On cherche le point d'inflexion (le 'coude').")

inertias = []
K_range = range(1, 11)
for k in K_range:
    # n_init=10 permet de relancer l'algorithme 10 fois pour stabiliser le résultat
    kmeans_test = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans_test.fit(X_scaled)
    inertias.append(kmeans_test.inertia_)

fig_elbow, ax_elbow = plt.subplots(figsize=(8, 4))
ax_elbow.plot(K_range, inertias, marker='o', linestyle='--', color='b')
ax_elbow.set_title("Méthode du coude pour déterminer k")
ax_elbow.set_xlabel("Nombre de clusters (k)")
ax_elbow.set_ylabel("Inertie intra-classe")
ax_elbow.set_xticks(K_range)
ax_elbow.grid(True, linestyle=':', alpha=0.6)

st.pyplot(fig_elbow)

# --- Étape 3 et 4 : Application du K-means et Visualisation ---
st.markdown("### 3. Application de l'algorithme K-means")

# Interactivité : on laisse le jury choisir le 'k' via un curseur !
k_choisi = st.slider("Choisissez le nombre de profils à créer (k) :", min_value=2, max_value=6, value=3)

# Entraînement du modèle final
kmeans_final = KMeans(n_clusters=k_choisi, random_state=42, n_init=10)
df['Cluster'] = kmeans_final.fit_predict(X_scaled)
# On renomme les clusters pour que ça soit plus lisible (1, 2, 3...)
df['Cluster'] = df['Cluster'] + 1 

fig_cluster, ax_cluster = plt.subplots(figsize=(10, 6))
sns.scatterplot(
    data=df, 
    x=col_temp, 
    y=col_densite, 
    hue='Cluster', 
    palette='Set1', 
    s=100, 
    alpha=0.7, 
    ax=ax_cluster
)
ax_cluster.set_title(f"Répartition des patients en {k_choisi} profils naturels")
ax_cluster.grid(True, linestyle=':', alpha=0.6)

st.pyplot(fig_cluster)

# --- Description clinique ---
st.markdown("### 4. Description clinique des groupes")
st.write("Moyennes des variables pour chaque profil détecté :")

# Calcul des moyennes par cluster
profils = df.groupby('Cluster')[[col_temp, col_densite]].mean().reset_index()
st.dataframe(profils.style.format({col_temp: "{:.1f}", col_densite: "{:.0f}"}), use_container_width=True)

st.info("🗣️ **Traduction clinique :** L'algorithme a automatiquement séparé les patients. On observe généralement un groupe avec des symptômes légers (température et densité modérées), et d'autres groupes représentant des cas beaucoup plus sévères, tout cela sans jamais lui donner l'étiquette d'hospitalisation !")

# --- Limites et fragilités ---
st.markdown("---")
st.header("⚠️ Limites et fragilité de l'analyse")
st.error("""
* **Subjectivité :** Le choix du nombre de groupes ($k$) reste en partie subjectif[cite: 90], même avec l'aide de la méthode du coude.
* **Forme des groupes :** L'algorithme K-means suppose des groupes de forme sphérique et est très sensible aux valeurs atypiques [cite: 91] (identifiées lors de la Question 1). Les extrêmes peuvent étirer les centroïdes.
* **Instabilité de l'initialisation :** Les résultats initiaux du K-means dépendent du placement aléatoire de départ. Nous avons pallié cette limite en forçant l'algorithme à se relancer plusieurs fois (`n_init=10`) pour stabiliser le résultat[cite: 92].
""")