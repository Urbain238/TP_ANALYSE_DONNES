import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score
import os

# --- Configuration de la page ---
st.set_page_config(page_title="Q4: Prédiction", layout="wide")
st.title("🎯 Question 4 : Prédiction automatique du protocole")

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
col_cible = "Protocole administré"

st.write("À partir des deux mesures cliniques d'un nouveau patient, peut-on deviner automatiquement s'il ira vers une prise en charge 'ambulatoire' ou une 'hospitalisation' ?")

# --- Étape 1 : Préparation et séparation des données ---
st.markdown("### 1. Séparation des données (Entraînement / Test)")

X = df[[col_temp, col_densite]]
# On transforme la cible en numérique pour faciliter le calcul des scores (1 = hospitalisation, 0 = ambulatoire)
y = (df[col_cible] == "hospitalisation (traitement intensif)").astype(int)

# Séparation 70% entraînement / 30% test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# Standardisation (Recommandé pour la régression logistique)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

st.write(f"Modèle entraîné sur **{len(X_train)} patients** (70%) et évalué sur **{len(X_test)} patients** (30%) qu'il n'a jamais vus.")

# --- Étape 2 : Entraînement du modèle ---
st.markdown("### 2. Entraînement du modèle (Régression Logistique)")

modele = LogisticRegression()
modele.fit(X_train_scaled, y_train)
y_pred = modele.predict(X_test_scaled)

st.success("Régression logistique entraînée avec succès !")

# --- Étape 3 : Évaluation (Matrice de confusion) ---
st.markdown("### 3. Évaluation du modèle")

col1, col2 = st.columns([1, 1])

with col1:
    st.write("**Matrice de confusion**")
    cm = confusion_matrix(y_test, y_pred)
    
    fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax_cm, 
                xticklabels=["Ambulatoire", "Hospitalisation"], 
                yticklabels=["Ambulatoire", "Hospitalisation"])
    ax_cm.set_ylabel('Réalité (Vrai Protocole)')
    ax_cm.set_xlabel('Prédiction du Modèle')
    st.pyplot(fig_cm)

with col2:
    st.write("**Indicateurs de performance**")
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    
    st.metric("Accuracy (Précision globale)", f"{acc*100:.1f} %")
    st.metric("Précision (Sur la classe Hospitalisation)", f"{prec*100:.1f} %")
    st.metric("Rappel / Sensibilité (Sur la classe Hospitalisation)", f"{rec*100:.1f} %")

# --- Étape 4 : Risque Clinique (Point crucial du guide) ---
st.markdown("### 4. Analyse du risque clinique")
faux_negatifs = cm[1, 0] # Ligne 1 (Réel = Hosp), Colonne 0 (Prédit = Amb)

if faux_negatifs > 0:
    st.error(f"⚠️ **DANGER :** Le modèle a commis {faux_negatifs} faux négatif(s). Il a prédit un protocole 'Ambulatoire' pour des patients qui nécessitaient en réalité une 'Hospitalisation'.")
else:
    st.success("✅ **EXCELLENT :** Le modèle n'a commis aucun faux négatif sur ce jeu de test.")

st.info("🗣️ **Recommandation à la coordinatrice :** Dans ce contexte médical, un faux négatif est bien plus dangereux qu'un faux positif. Ce système doit impérativement rester une aide à la décision et ne jamais remplacer le jugement du médecin à l'admission.")

# --- Bonus : Tester un nouveau patient ---
st.markdown("### 🔍 Tester avec un nouveau patient")
with st.form("form_prediction"):
    col_t, col_d = st.columns(2)
    with col_t:
        new_temp = st.number_input("Température (°C)", min_value=35.0, max_value=42.0, value=39.0, step=0.1)
    with col_d:
        new_densite = st.number_input("Densité parasitaire", min_value=0, max_value=20000, value=5000, step=100)
    
    submit = st.form_submit_button("Prédire le protocole")
    
    if submit:
        # Standardiser la nouvelle entrée
        new_X = scaler.transform([[new_temp, new_densite]])
        prob_hosp = modele.predict_proba(new_X)[0][1]
        
        if prob_hosp >= 0.5:
            st.error(f"**Prédiction : HOSPITALISATION** (Probabilité : {prob_hosp*100:.1f}%)")
        else:
            st.success(f"**Prédiction : AMBULATOIRE** (Probabilité : {(1-prob_hosp)*100:.1f}%)")


# --- Limites et fragilités ---
st.markdown("---")
st.header("⚠️ Limites et fragilité de l'analyse")
st.error("""
* **Taille d'échantillon :** La taille de l'échantillon est potentiellement insuffisante pour bien généraliser les résultats à l'ensemble de la population.
* **Complexité clinique :** Deux variables seulement (température et densité) ne suffisent probablement pas à capter toute la complexité clinique réelle d'un patient atteint de paludisme.
* **Déploiement :** Il y a une nécessité absolue de recalibrer et de revalider le modèle sur de nouvelles données avant tout déploiement réel, vu les conséquences graves pour le patient en cas d'erreur.
""")