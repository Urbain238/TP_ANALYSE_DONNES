import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- Configuration de la page ---
st.set_page_config(page_title="Analyse Univariée", layout="wide")
st.title("Répartition des mesures cliniques")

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

# Définition des colonnes
col_temp = "Température corporelle à l'admission (°C)"
col_densite = "Densité parasitaire (parasites/µL de sang)"

st.write("Analyse descriptive univariée des deux variables cliniques mesurées à l'admission du patient.")

# --- Création des onglets pour séparer les deux analyses ---
tab1, tab2 = st.tabs(["🌡️ Température corporelle", "🦠 Densité parasitaire"])

# ==========================================
# ONGLET 1 : TEMPÉRATURE
# ==========================================
with tab1:
    temperatures = df[col_temp]
    
    st.markdown("### 1. Indicateurs de tendance centrale et de dispersion")
    moyenne_t = temperatures.mean()
    mediane_t = temperatures.median()
    ecart_type_t = temperatures.std()
    q1_t = temperatures.quantile(0.25)
    q3_t = temperatures.quantile(0.75)
    iqr_t = q3_t - q1_t

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Moyenne", f"{moyenne_t:.2f} °C")
    col2.metric("Médiane", f"{mediane_t:.2f} °C")
    col3.metric("Écart-type", f"{ecart_type_t:.2f} °C")
    col4.metric("Écart Interquartile (IQR)", f"{iqr_t:.2f} °C")

    st.markdown("### 2. Visualisation de la distribution")
    fig_t, (ax_box_t, ax_hist_t) = plt.subplots(2, 1, sharex=True, figsize=(10, 5), gridspec_kw={"height_ratios": (0.2, 0.8)})
    sns.boxplot(x=temperatures, ax=ax_box_t, color="lightcoral")
    ax_box_t.set_xlabel("")
    ax_box_t.set_title("Boxplot et Histogramme de la température")
    sns.histplot(temperatures, bins=20, kde=True, ax=ax_hist_t, color="skyblue")
    ax_hist_t.set_xlabel("Température (°C)")
    ax_hist_t.set_ylabel("Nombre de patients")
    st.pyplot(fig_t)

    st.markdown("### 3. Détection des valeurs atypiques")
    borne_inf_t = q1_t - 1.5 * iqr_t
    borne_sup_t = q3_t + 1.5 * iqr_t
    outliers_t = df[(temperatures < borne_inf_t) | (temperatures > borne_sup_t)]
    st.write(f"**Intervalle normal estimé :** [{borne_inf_t:.2f} °C ; {borne_sup_t:.2f} °C]")
    if not outliers_t.empty:
        st.warning(f"⚠️ **{len(outliers_t)} patients** présentent une température atypique.")
    else:
        st.success("Aucune valeur atypique détectée avec la méthode de l'IQR.")

    st.markdown("### 4. Traduction pour la coordinatrice")
    st.info(f"🗣️ **Résumé clinique :** La moitié des patients ont une température comprise entre **{q1_t:.1f}°C et {q3_t:.1f}°C**, avec un cas typique autour de **{mediane_t:.1f}°C**.")

# ==========================================
# ONGLET 2 : DENSITÉ PARASITAIRE
# ==========================================
with tab2:
    densites = df[col_densite]
    
    st.markdown("### 1. Indicateurs de tendance centrale et de dispersion")
    moyenne_d = densites.mean()
    mediane_d = densites.median()
    ecart_type_d = densites.std()
    q1_d = densites.quantile(0.25)
    q3_d = densites.quantile(0.75)
    iqr_d = q3_d - q1_d

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Moyenne", f"{moyenne_d:.0f} /µL")
    col2.metric("Médiane", f"{mediane_d:.0f} /µL")
    col3.metric("Écart-type", f"{ecart_type_d:.0f} /µL")
    col4.metric("Écart Interquartile (IQR)", f"{iqr_d:.0f} /µL")

    st.markdown("### 2. Visualisation de la distribution")
    fig_d, (ax_box_d, ax_hist_d) = plt.subplots(2, 1, sharex=True, figsize=(10, 5), gridspec_kw={"height_ratios": (0.2, 0.8)})
    sns.boxplot(x=densites, ax=ax_box_d, color="mediumseagreen")
    ax_box_d.set_xlabel("")
    ax_box_d.set_title("Boxplot et Histogramme de la densité parasitaire")
    sns.histplot(densites, bins=20, kde=True, ax=ax_hist_d, color="palegreen")
    ax_hist_d.set_xlabel("Densité parasitaire (parasites/µL)")
    ax_hist_d.set_ylabel("Nombre de patients")
    st.pyplot(fig_d)

    st.markdown("### 3. Détection des valeurs atypiques")
    borne_inf_d = q1_d - 1.5 * iqr_d
    borne_sup_d = q3_d + 1.5 * iqr_d
    outliers_d = df[(densites < borne_inf_d) | (densites > borne_sup_d)]
    st.write(f"**Intervalle normal estimé :** [{borne_inf_d:.0f} /µL ; {borne_sup_d:.0f} /µL]")
    if not outliers_d.empty:
        st.warning(f"⚠️ **{len(outliers_d)} patients** présentent une densité parasitaire atypique.")
    else:
        st.success("Aucune valeur atypique détectée avec la méthode de l'IQR.")

    st.markdown("### 4. Traduction pour la coordinatrice")
    st.info(f"🗣️ **Résumé clinique :** La charge parasitaire typique médiane est de **{mediane_d:.0f} parasites/µL**. Les variations entre patients sont cependant très fortes comme le montre l'écart-type.")

# ==========================================
# PARTIE COMMUNE : LIMITES
# ==========================================
st.markdown("---")
st.header("⚠️ Limites et fragilité de l'analyse")
st.error("""
* **Bruit statistique vs Urgence vitale :** La méthode de l'IQR isole des "valeurs atypiques" mathématiques. Cependant, en médecine, une température extrêmement haute ou une densité très élevée n'est pas une donnée aberrante à "nettoyer". C'est une **véritable urgence clinique**. Il ne faut jamais écarter ces cas extrêmes des modèles prédictifs.
* **Taille de l'échantillon :** Les indicateurs (notamment la moyenne et l'écart-type) sont très sensibles aux valeurs extrêmes. L'échantillon peut être biaisé si le centre de santé a reçu une vague de cas particulièrement sévères ce jour-là.
* **Absence de temporalité :** Ces statistiques donnent une image "à un instant T" (l'admission) mais ne disent rien de la vitesse d'évolution des symptômes du patient.
""")