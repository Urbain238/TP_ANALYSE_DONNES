import streamlit as st
import pandas as pd
import os

# Configuration de la page 
st.set_page_config(
    page_title="Accueil - TP Paludisme",
    layout="wide"
)

# Configuration de la barre latérale
st.sidebar.title("TP INF232 - Thème E")

# En-tête et Contexte 
st.title("Lutte contre le paludisme au Cameroun")

st.header("1. Comprendre le contexte")
st.markdown("""
> **Contexte :** Un programme national de lutte contre le paludisme veut savoir si, à partir de deux mesures cliniques faites à l'admission (température et densité parasitaire), on peut aider un centre de santé à décider plus vite quel protocole de traitement donner à un patient, sans attendre tous les examens complémentaires.
""")

st.write("Ce projet simule un raisonnement statistique complet sur un jeu de données fictif généré à partir du nom du chef de groupe.")

# Chargement et Affichage des Données
st.header("2. Traduire le contexte en données concrètes")

# Chemin vers le fichier CSV généré par generator.py
chemin_csv = "data/patients_paludisme.csv"

# Vérification de l'existence du fichier
if os.path.exists(chemin_csv):
    # Chargement des données
    df = pd.read_csv(chemin_csv)
    
    # Enregistrement dans la session Streamlit pour y accéder sur les autres pages
    st.session_state['df'] = df
    
    st.success(f"Données chargées avec succès ! Le jeu de données contient **{len(df)} patients**.")
    
    # Affichage des informations de génération (pour cocher la case du rapport)
    col1, col2 = st.columns(2)
    with col1:
        st.info("**Chef de groupe** : NYENDENDJANAURBAIN")
    with col2:
        st.info("**Graine (Seed)** : *Générée via MD5 dans le script data/generator.py*")
        
    st.subheader("Extrait du jeu de données (5 premières lignes)")
    st.dataframe(df.head(5), use_container_width=True)
    
    st.markdown("""
    **Justification des variables (selon le guide) :**
    * **Température** : Signe clinique classique, mesurable en quelques secondes.
    * **Densité parasitaire** : Indicateur de gravité, plus long à obtenir.
    * **Protocole** : La cible à prédire (Ambulatoire vs Hospitalisation).
    """)

else:
    st.error(f"Le fichier `{chemin_csv}` est introuvable.")
    st.warning("Veuillez d'abord exécuter le script `generator.py` dans le dossier `data/` pour créer le fichier CSV des patients.")