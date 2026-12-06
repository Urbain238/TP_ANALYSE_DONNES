import pandas as pd
import numpy as np
import hashlib
import os

# --- 1. Définition des fonctions ---

def name_to_seed(name):
    """
    Transforme le nom en une graine numérique de manière déterministe.
    """
    chaine_normalisee = str(name).strip().upper()
    # Utilisation de md5 pour avoir le même résultat à chaque exécution
    seed_hash = hashlib.md5(chaine_normalisee.encode('utf-8')).hexdigest()
    # On convertit les 8 premiers caractères du hash en entier
    seed = int(seed_hash[:8], 16)
    return seed, chaine_normalisee

def generate_patients(seed, n_patients=300):
    """
    Génère le dataset avec un lien logique entre les variables et un ID Patient.
    """
    np.random.seed(seed)
    
    # 0. Génération des IDs patients (P001, P002, ..., P300)
    ids = [f"P{i:03d}" for i in range(1, n_patients + 1)]
    
    # 1. Température (ex: entre 36.5 et 41)
    temperature = np.random.normal(loc=38.5, scale=1.0, size=n_patients)
    # Limiter à des valeurs réalistes
    temperature = np.clip(temperature, 36.0, 41.5) 
    
    # 2. Densité parasitaire (corrélée à la température pour la Q2)
    densite = 2000 * (temperature - 36) + np.random.normal(loc=0, scale=1500, size=n_patients)
    densite = np.abs(densite) # Pas de valeurs négatives
    
    # 3. Protocole administré (Cible pour la Q4)
    score_gravite = 1.2 * (temperature - 38.5) + 0.0004 * (densite - 4000)
    prob_hosp = 1 / (1 + np.exp(-score_gravite))
    
    protocole = np.where(np.random.rand(n_patients) < prob_hosp, 
                         "hospitalisation (traitement intensif)", 
                         "ambulatoire (ACT oral)")
    
    # 4. Création du DataFrame avec la nouvelle colonne ID Patient
    df = pd.DataFrame({
        "ID Patient": ids,
        "Température corporelle à l'admission (°C)": np.round(temperature, 1),
        "Densité parasitaire (parasites/µL de sang)": np.round(densite, 0).astype(int),
        "Protocole administré": protocole
    })
    
    return df

# --- 2. Exécution du script ---

DOSSIER_DATA = "." # Définir le dossier actuel pour la sauvegarde

nom_chef_groupe = "NYENDENDJANAURBAIN" 

seed, chaine_normalisee = name_to_seed(nom_chef_groupe)

print(f"\nChef de groupe         : {nom_chef_groupe}")
print(f"Nom normalisé          : {chaine_normalisee}")
print(f"Graine du groupe       : {seed}")

df = generate_patients(seed, n_patients=300)

chemin_csv = f"{DOSSIER_DATA}/patients_paludisme.csv"
df.to_csv(chemin_csv, index=False, encoding="utf-8")

print(f"Jeu de données généré  : {len(df)} patients -> {chemin_csv}\n")
print("Extrait (5 premières lignes) :")
print(df.head(5).to_string(index=False))
print()