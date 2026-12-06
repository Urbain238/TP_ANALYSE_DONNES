import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import os

# --- Configuration de la page ---
st.set_page_config(page_title="Q2: Régression", layout="wide")
st.title("📈 Question 2 : Lien entre les mesures cliniques (Bivariée)")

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

st.write("L'objectif est de vérifier si les deux mesures cliniques évoluent ensemble. Peut-on estimer la densité parasitaire juste en regardant la température ?")

# --- Étape 1 : Indicateurs de Tendance Centrale (Ajouté) ---
st.markdown("### 1. Rappel des indicateurs de tendance centrale")
st.write("Avant d'étudier leur liaison, voici les valeurs typiques de notre échantillon de patients :")

col_stat_t, col_stat_d = st.columns(2)

with col_stat_t:
    st.info("**🌡️ Température corporelle**")
    mean_t = df[col_temp].mean()
    median_t = df[col_temp].median()
    c1, c2 = st.columns(2)
    c1.metric("Moyenne (𝑿̄)", f"{mean_t:.2f} °C")
    c2.metric("Médiane", f"{median_t:.2f} °C")

with col_stat_d:
    st.info("**🦠 Densité parasitaire**")
    mean_d = df[col_densite].mean()
    median_d = df[col_densite].median()
    c3, c4 = st.columns(2)
    c3.metric("Moyenne (𝒀̄)", f"{mean_d:.0f} /µL")
    c4.metric("Médiane", f"{median_d:.0f} /µL")

# --- Étape 2 : Coefficient de corrélation ---
st.markdown("### 2. Coefficient de corrélation")

# Calcul de la corrélation de Pearson
correlation = df[col_temp].corr(df[col_densite])

st.metric("Coefficient de corrélation (r)", f"{correlation:.3f}")
if correlation > 0.7:
    st.success("Il y a une **forte corrélation positive** entre la température et la densité parasitaire.")
elif correlation > 0.3:
    st.info("Il y a une **corrélation positive modérée**.")
else:
    st.warning("La corrélation linéaire est **faible**.")

# --- Étape 3 : Modèle de Régression Linéaire ---
st.markdown("### 3. Modèle de Régression Linéaire")

# Préparation des données pour scikit-learn
X = df[[col_temp]] # Les features doivent être en 2D (DataFrame)
y = df[col_densite]  # La cible en 1D (Series)

modele = LinearRegression()
modele.fit(X, y)

# Prédictions pour tracer la droite
y_pred = modele.predict(X)

# Récupération des paramètres mathématiques
pente = modele.coef_[0]
ordonnee = modele.intercept_
r2 = r2_score(y, y_pred)

col_eq, col_r2 = st.columns(2)
with col_eq:
    st.info(f"**Équation de la droite d'ajustement :**\n\nDensité = ({pente:.1f} × Température) + ({ordonnee:.1f})")
with col_r2:
    st.info(f"**Coefficient de détermination (R²) : {r2:.3f}**\n\nCela signifie que **{r2*100:.1f}%** de la variance de la densité parasitaire est expliquée par la température.")

# --- Étape 4 : Visualisation (Scatterplot) ---
st.markdown("### 4. Visualisation : Nuage de points et Droite de régression")

fig, ax = plt.subplots(figsize=(10, 6))

# 1. Le nuage de points (Scatterplot)
sns.scatterplot(data=df, x=col_temp, y=col_densite, ax=ax, color="royalblue", alpha=0.7, label="Patients observés")

# 2. La droite de régression
ax.plot(df[col_temp], y_pred, color="red", linewidth=2, label="Droite de régression linéaire")

# 3. Point d'intersection des moyennes (Le centre de gravité du nuage)
ax.scatter(mean_t, mean_d, color="black", s=150, zorder=5, marker="X", label=f"Point des moyennes ({mean_t:.1f}°C, {mean_d:.0f}/µL)")

ax.set_title("Densité parasitaire en fonction de la Température à l'admission")
ax.set_xlabel("Température (°C)")
ax.set_ylabel("Densité parasitaire (parasites/µL)")
ax.legend()
ax.grid(True, linestyle='--', alpha=0.6)

st.pyplot(fig)

# --- Traduction clinique ---
st.markdown("### 5. Traduction pour la coordinatrice")
st.info(f"""
🗣️ **Résumé clinique simple :** Le centre de gravité de nos patients se situe autour d'une température moyenne de **{mean_t:.1f}°C** et d'une charge de **{mean_d:.0f} parasites/µL**. L'analyse bivariée confirme que ces deux mesures évoluent ensemble : chaque degré de température supplémentaire au-dessus de la normale se traduit en moyenne par une augmentation d'environ **{pente:.0f} parasites/µL** dans le sang.
""")

# --- Limites et fragilités (Vigilance demandée par le guide) ---
st.markdown("---")
st.header("⚠️ Limites et fragilité de l'analyse")
st.error("""
* **Corrélation n'est pas causalité :** Ce n'est pas la hausse de la température qui fabrique biologiquement les parasites. Ce sont deux réponses simultanées à l'infection.
* **Le danger de l'extrapolation :** Utiliser cette formule pour un patient à 42.5°C donnerait une charge parasitaire mathématique astronomique mais biologiquement fausse ou mortelle. La validité est restreinte aux plages observées.
* **Sensibilité aux valeurs extrêmes :** La moyenne ($\bar{X}$ et $\bar{Y}$) ainsi que la pente sont très influencées par les valeurs atypiques extrêmes isolées à la Question 1.
""")