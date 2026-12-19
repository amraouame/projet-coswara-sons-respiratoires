---
title: "Sons respiratoires et COVID-19 : embeddings audio gelés, clustering et classification sur le corpus Coswara"
subtitle: "Projet 10 · Module Machine Learning · Rapport de projet"
author:
  - "Groupe 1 : Amr Aouame, Khalil Lahouiti, Réda Issami"
  - "École Mohammadia d'Ingénieurs, Rabat · Encadrant : Pr. Lamrani Alaoui"
date: "Décembre 2026"
lang: fr-FR

---



## Table des matières

Résumé

1. Introduction (contexte, problématique, démarche)
2. Éléments théoriques (représentations audio, réduction de dimension, clustering, classifieurs, validation, métriques, interprétabilité)
3. Données et exploration
4. Méthodologie
5. Résultats (non supervisé, baselines et modèles avancés, CV imbriquée, test final, fuite, interprétabilité, anomalies, démonstration)
6. Discussion
7. Conclusion

Références · Annexe A : conformité aux consignes · Annexe B : reproduction



## Résumé

Ce travail examine si des représentations audio pré-entraînées, utilisées sans réentraînement, contiennent une information exploitable sur l'infection au COVID-19 à partir d'enregistrements de toux et de respiration. Nous utilisons un sous-ensemble ouvert du corpus Coswara (954 participants, 35 % de positifs, quatre enregistrements respiratoires par personne). Quatre représentations sont comparées : des coefficients MFCC servant de référence, wav2vec 2.0, CLAP et BEATs. Elles sont étudiées de deux façons. Sans étiquettes, par réduction de dimension (ACP, UMAP) et clustering (K-means, mélange gaussien, HDBSCAN). Avec étiquettes, par des classifieurs allant d'une baseline triviale et d'une régression logistique jusqu'à un SVM, LightGBM et un kNN, évalués par validation croisée groupée par participant puis sur un jeu de test tenu à l'écart.

Aucune structure non supervisée ne s'aligne sur le statut COVID (ARI au plus 0,12). En supervisé, BEATs obtient la meilleure AUC en validation croisée (0,764 sur la toux forte, contre 0,688 pour la meilleure configuration MFCC), et 0,799 sur le test, avec un intervalle de confiance qui recoupe ceux des autres encodeurs. Ne pas grouper la validation par participant gonfle l'AUC de 2 à 6 points. Les mêmes vecteurs prédisent le sexe avec une AUC de 0,85, ce qui montre que l'identité du locuteur domine ce qu'ils encodent. Le pouvoir prédictif reste modeste et ne justifie aucun usage clinique.

Mots-clés : sons respiratoires, COVID-19, embeddings audio, apprentissage auto-supervisé, validation croisée groupée, fuite de données, interprétabilité.

## 1. Introduction

### 1.1 Contexte

Pendant la pandémie de COVID-19, plusieurs équipes ont proposé de dépister l'infection à partir de sons enregistrés au téléphone : toux, respiration, voix. L'idée est séduisante, car un tel test serait gratuit, immédiat et sans contact. Des corpus ouverts ont été constitués pour l'étudier. Coswara, collecté par l'Indian Institute of Science de Bangalore, en fait partie : plus de 2 700 participants y ont déposé neuf enregistrements chacun, accompagnés de leur statut COVID déclaré et de leurs symptômes [1].

Les résultats publiés sur ces corpus varient beaucoup. Une partie de cet écart vient de l'évaluation. Quand les enregistrements d'une même personne se retrouvent à la fois en apprentissage et en test, le modèle peut reconnaître la voix plutôt que la maladie [10]. Une étude à grande échelle sur des données britanniques a montré qu'une fois ces biais corrigés, les classifieurs audio ne font pas mieux qu'un simple questionnaire de symptômes [11].

Par ailleurs, les encodeurs audio pré-entraînés de façon auto-supervisée (wav2vec 2.0, BEATs) ou contrastive (CLAP) fournissent aujourd'hui des représentations génériques qu'on peut extraire une fois et réutiliser. Ils n'ont jamais vu de données médicales. On peut donc se demander si l'information pathologique y apparaît d'elle-même.

### 1.2 Problématique

Nous posons deux questions.

1. Des représentations audio gelées, pré-entraînées sur d'autres données, font-elles apparaître sans étiquettes une structure liée à la pathologie respiratoire ?
2. Quel pouvoir prédictif gardent-elles pour le statut COVID-19 quand on empêche toute fuite d'information entre participants, et qu'est-ce qui porte ce pouvoir prédictif ?

### 1.3 Démarche

Nous suivons les consignes du projet : séparation des données avant tout prétraitement, comparaison d'une baseline simple à plusieurs modèles plus avancés, validation groupée par participant, encodeurs gelés et vecteurs sauvegardés, au moins deux encodeurs et une réduction de dimension, analyse d'interprétabilité, données ouvertes, démonstration déployable et dépôt Git reproductible.

## 2. Éléments théoriques

### 2.1 Représentations du signal audio

**MFCC.** Le signal est découpé en trames de 32 ms. Sur chaque trame, on calcule le spectre de puissance, on le projette sur 64 filtres répartis selon l'échelle de Mel (proche de la perception humaine des hauteurs), on prend le logarithme puis une transformée en cosinus discrète. Les 20 premiers coefficients décrivent l'enveloppe spectrale. On y ajoute leurs dérivées temporelles Δ et ΔΔ, puis on résume chaque coefficient par sa moyenne et son écart-type sur l'enregistrement, soit 120 dimensions. C'est notre représentation de référence : elle est classique, rapide et sans apprentissage.

**wav2vec 2.0** [2]. Un encodeur convolutif transforme le signal brut en une suite de vecteurs (un toutes les 20 ms), qu'un Transformer de 12 couches contextualise. Le modèle est pré-entraîné sur 960 heures de parole anglaise (LibriSpeech) : on masque une partie des vecteurs et le réseau doit retrouver, parmi des distracteurs, la version quantifiée du segment masqué (perte contrastive). Nous prenons la sortie de la couche 6, moyennée dans le temps (768 dimensions), car les couches intermédiaires gardent plus d'information acoustique que les dernières, spécialisées vers les phonèmes.

**CLAP** [3]. CLAP aligne un encodeur audio et un encodeur de texte par apprentissage contrastif sur des paires son-description. L'encodeur audio utilisé, HTS-AT [4], est un Transformer hiérarchique à fenêtres glissantes appliqué au spectrogramme. Il a été entraîné sur des sons généraux, pas seulement de la parole. Nous utilisons l'embedding audio projeté (512 dimensions), calculé sur les dix premières secondes rééchantillonnées à 48 kHz.

**BEATs** [5]. BEATs découpe le spectrogramme en patchs et les traite par un Transformer. Il est pré-entraîné sur AudioSet (environ deux millions d'extraits de sons variés) à prédire, pour les patchs masqués, des étiquettes discrètes produites par un tokenizer acoustique, lui-même affiné de façon itérative. Nous utilisons la version iter3+ affinée sur AudioSet (AS2M), et la dernière couche moyennée dans le temps (768 dimensions).

Dans les trois cas, l'encodeur reste gelé : aucun poids n'est modifié, les vecteurs sont extraits une fois puis sauvegardés.

### 2.2 Réduction de dimension

L'analyse en composantes principales (ACP) projette les données sur les directions de plus grande variance. Nous gardons le nombre de composantes qui explique 95 % de la variance. UMAP [6] construit un graphe des plus proches voisins dans l'espace d'origine, puis cherche une représentation de faible dimension qui en préserve la structure locale. Elle sert ici à la visualisation (2 dimensions) et au clustering par densité (10 dimensions).

### 2.3 Clustering et mesures d'accord

K-means partitionne les points en k groupes en minimisant la variance intra-groupe ; k est choisi entre 2 et 8 par le coefficient de silhouette. Le mélange gaussien (GMM, covariance diagonale) modélise la densité par k gaussiennes estimées par l'algorithme EM ; k est choisi par le critère BIC. HDBSCAN [7] construit une hiérarchie de clusters par densité et garde les plus stables ; il fixe lui-même le nombre de groupes et peut laisser des points hors cluster (bruit).

Le coefficient de silhouette, entre −1 et 1, compare la distance moyenne d'un point à son groupe et au groupe voisin, sans étiquette. Pour comparer une partition à des étiquettes connues, nous utilisons l'indice de Rand ajusté (ARI) [8], qui vaut 0 pour un accord dû au hasard et 1 pour un accord parfait, et l'information mutuelle normalisée (NMI), entre 0 et 1.

### 2.4 Classifieurs

Deux baselines servent de point de comparaison. La première (Dummy) prédit toujours la proportion de positifs du train ; son AUC vaut 0,5 par construction. La seconde est une régression logistique régularisée (L2, C = 0,1), modèle linéaire simple. Les modèles plus avancés sont un SVM à noyau gaussien (RBF), le même SVM précédé d'une ACP, LightGBM [9] (gradient boosting d'arbres de décision) et un kNN à 15 voisins pondérés par la distance. Toutes les classes sont pondérées pour compenser le déséquilibre (35 % de positifs).

### 2.5 Validation et fuite de données

Chaque participant fournit jusqu'à quatre enregistrements. Si deux enregistrements d'une même personne se retrouvent de part et d'autre d'une séparation train/validation, le modèle peut s'appuyer sur la voix ou le micro de cette personne. Nous utilisons donc `StratifiedGroupKFold`, qui place tous les enregistrements d'un participant dans le même pli tout en équilibrant la proportion de positifs. Les hyperparamètres sont vérifiés par validation croisée imbriquée [12] : une boucle interne choisit les hyperparamètres, une boucle externe mesure la performance du choix.

### 2.6 Métriques de classification

L'aire sous la courbe ROC (AUC) est la probabilité qu'un positif tiré au hasard reçoive un score plus élevé qu'un négatif tiré au hasard. Elle ne dépend pas du seuil. Pour décider, il faut un seuil : nous le choisissons par l'indice de Youden [13] (sensibilité + spécificité − 1 maximal) sur des prédictions hors-pli internes au train, jamais sur les données évaluées. Nous rapportons alors la sensibilité (part des positifs détectés) et la spécificité (part des négatifs reconnus). L'incertitude de l'AUC sur le test est estimée par bootstrap (2 000 rééchantillonnages des participants).

### 2.7 Interprétabilité et détection d'anomalies

L'importance par permutation mesure la baisse d'AUC quand on mélange aléatoirement une variable, ce qui casse son lien avec la cible. Les valeurs SHAP [14] répartissent la prédiction d'un modèle entre ses variables selon la valeur de Shapley de la théorie des jeux ; pour les arbres, elles se calculent exactement (TreeExplainer).

Enfin, une approche par détection d'anomalies traite les positifs comme des écarts à une normalité apprise sur les seuls négatifs. Isolation Forest [15] isole les points par des coupures aléatoires : un point anormal est isolé en peu de coupures. Le Local Outlier Factor (LOF) [16] compare la densité locale d'un point à celle de ses voisins.


## 3. Données et exploration

### 3.1 Source et sous-ensemble

Les données viennent du dépôt public Coswara (licence CC BY 4.0) [1]. Le corpus complet pèse plusieurs dizaines de gigaoctets ; nous avons téléchargé 22 dossiers de dates : le 2 mai 2020 (surtout des participants sains) et les dossiers du 20 août 2020 au 16 août 2021 (plus riches en positifs). Le script `00_fetch_subset.sh` n'extrait des archives que les quatre enregistrements respiratoires de chaque participant : respiration profonde, respiration superficielle, toux forte et toux légère.

Le statut binaire est défini ainsi :

- COVID+ : `positive_mild`, `positive_moderate`, `positive_asymp` ;
- COVID− : `healthy`, `no_resp_illness_exposed`, `resp_illness_not_identified`, `recovered_full` ;
- les participants `under_validation`, dont le statut n'est pas connu, sont exclus.

On obtient 954 participants, dont 334 positifs (35,0 %).

### 3.2 Exploration

**Tableau 1.** Composition du sous-ensemble par split.

| variable | modalité | train | test | total |
|---|---|---|---|---|
| statut déclaré | sain (`healthy`) | 335 | 87 | 422 |
| | exposé sans maladie respiratoire | 83 | 19 | 102 |
| | guéri (`recovered_full`) | 56 | 13 | 69 |
| | maladie respiratoire non identifiée | 22 | 5 | 27 |
| | positif léger | 176 | 49 | 225 |
| | positif modéré | 56 | 13 | 69 |
| | positif asymptomatique | 35 | 5 | 40 |
| sexe | homme | 524 | 123 | 647 |
| | femme | 238 | 68 | 306 |
| | autre | 1 | 0 | 1 |
| période | 2020 | 335 | 80 | 415 |
| | 2021 | 428 | 111 | 539 |
| total | | 763 | 191 | 954 |

Après prétraitement, la durée utile médiane est de 9,3 s pour la respiration profonde, 6,5 s pour la respiration superficielle, 1,8 s pour la toux forte et 1,6 s pour la toux légère, avec 3 à 7 épisodes détectés par enregistrement.

Trois constats orientent la suite. Les positifs sont plus âgés en moyenne (39,7 ans contre 34,3 ans). Les hommes représentent deux tiers des participants. Surtout, la part de positifs passe de 24 % pour les enregistrements de 2020 à 43 % pour ceux de 2021 : la date est liée au statut, en partie à cause de notre choix de dossiers. Ces variables peuvent servir de raccourcis au modèle ; nous les contrôlons au § 5.5.

![Figure 1. Exploration du sous-ensemble : statuts déclarés, âge par statut et durée utile par modalité après segmentation.](results/figures/exploration.png)

## 4. Méthodologie

### 4.1 Vue d'ensemble

La chaîne est entièrement scriptée (dossier `scripts/`, lancement par `run_all.sh`) :

| étape | script | rôle |
|---|---|---|
| 0 | `00_fetch_subset.sh` | téléchargement du sous-ensemble et des poids BEATs |
| 0b | `00b_split.py` | séparation train / test par participant |
| 1 | `01_preprocess.py` | rééchantillonnage, filtrage, segmentation, filtre qualité |
| 1b | `01b_explore.py` | statistiques descriptives |
| 2 | `02_embeddings.py` | extraction des vecteurs avec les encodeurs gelés |
| 3 | `03_unsupervised.py` | ACP, UMAP, K-means, GMM, HDBSCAN |
| 4 | `04_supervised.py` | baselines et classifieurs, CV groupée, test final |
| 5 | `05_interpret.py` | permutation, SHAP, erreurs, facteurs de confusion |
| 6 | `06_summary.py` | tableaux de synthèse |
| 7 | `07_bootstrap_test.py` | intervalles de confiance de l'AUC test |
| 8 | `08_nested_cv.py` | validation croisée imbriquée des hyperparamètres |
| 9 | `09_anomaly.py` | détection d'anomalies |

### 4.2 Séparation des données

La séparation est faite en premier, au niveau du participant : 80 % pour le train (763 participants, 267 positifs) et 20 % pour le test (191 participants, 67 positifs), stratifiée sur le statut, graine fixée. Le test n'est lu qu'une fois, pour l'évaluation finale des modèles choisis. Tout ce qui s'ajuste (standardisation, ACP, UMAP, classifieurs, seuil de décision) est ajusté sur le train ou, en validation croisée, sur le pli d'entraînement.

### 4.3 Prétraitement

Chaque enregistrement est :

1. rééchantillonné à 16 kHz en mono ;
2. filtré par un passe-haut de Butterworth d'ordre 4 à 50 Hz, appliqué dans les deux sens (sans déphasage) pour retirer le ronflement et les bruits de manipulation ;
3. normalisé par son maximum d'amplitude ;
4. segmenté par énergie : les zones à moins de 30 dB (toux) ou 40 dB (respiration, plus faible) sous le maximum sont retirées, les épisodes séparés de moins de 100 ms sont fusionnés, ceux de moins de 0,15 s (toux) ou 0,3 s (respiration) sont écartés, et les épisodes restants sont concaténés.

Les enregistrements annotés de mauvaise qualité (note 0) par l'équipe Coswara sont écartés (486 sur 3 816), ainsi que ceux où aucun épisode n'est détecté (45). Il reste 3 285 enregistrements. Ces opérations n'apprennent aucun paramètre sur les données, elles ne créent donc pas de fuite.

### 4.4 Extraction des embeddings

Chaque enregistrement nettoyé passe dans les quatre encodeurs (§ 2.1), en mode inférence, sans gradient. Les sorties sont moyennées dans le temps pour obtenir un vecteur par enregistrement, puis sauvegardées au format Parquet (`donnees/embeddings/`). Pour limiter la mémoire, wav2vec 2.0 et BEATs lisent au plus 30 s, CLAP les 10 premières secondes (sa fenêtre native). Les poids proviennent de Hugging Face : `facebook/wav2vec2-base`, `laion/clap-htsat-unfused` et, pour BEATs, une copie du fichier officiel `BEATs_iter3_plus_AS2M.pt` (dépôt `lpepino/beats_ckpts`), chargée en mode « poids seuls », avec le code source de Microsoft (licence MIT) copié dans `third_party/beats/`.

### 4.5 Analyse non supervisée

Pour chaque encodeur et chaque modalité, sur les seuls participants du train : standardisation, puis K-means et GMM sur l'espace ACP à 95 %, et HDBSCAN sur l'espace UMAP à 10 dimensions (taille minimale de cluster : 2 % des points). Les partitions sont comparées par ARI et NMI au statut COVID, à une étiquette à trois classes (sain sans symptôme, symptomatique non COVID, COVID+), à la présence de symptômes, au sexe et à la période d'enregistrement.

### 4.6 Analyse supervisée

Trois configurations sont évaluées pour chaque encodeur :

- une modalité à la fois (un enregistrement par participant) ;
- la fusion : concaténation des quatre vecteurs d'un participant (participants complets seulement) ;
- « pooled » : les quatre enregistrements d'un participant comme quatre exemples distincts. Cette configuration est évaluée deux fois, avec une validation groupée et une validation non groupée, pour mesurer l'effet de la fuite.

Chacun des six classifieurs (§ 2.4) est évalué par `StratifiedGroupKFold` à 5 plis, répété 3 fois avec des graines différentes. Dans chaque pli, le seuil de Youden est choisi sur des prédictions hors-pli obtenues par une validation interne à 3 plis, elle aussi groupée. Le meilleur modèle de chaque encodeur est choisi sur l'AUC de validation croisée, puis réentraîné sur tout le train et évalué une seule fois sur le test.

### 4.7 Validation croisée imbriquée

Les hyperparamètres de § 4.6 ont été fixés a priori. Pour vérifier que ce choix ne favorise pas un encodeur, nous refaisons l'évaluation de la régression logistique, du SVM et de LightGBM par validation croisée imbriquée sur la toux forte et la respiration profonde. La boucle externe (5 plis groupés) estime la performance. Dans chaque pli externe, une recherche sur grille (`GridSearchCV`, 3 plis groupés) choisit C pour la régression logistique, C et γ pour le SVM, le nombre de feuilles et le taux d'apprentissage pour LightGBM.

### 4.8 Interprétabilité, erreurs et facteurs de confusion

Pour les modèles retenus, nous calculons l'importance par permutation (10 répétitions, AUC sur le test) et, pour LightGBM sur les MFCC, les valeurs SHAP. L'analyse porte sur la toux forte pour les trois encodeurs (MFCC, CLAP, BEATs) afin de les comparer sur la même modalité. Nous mesurons aussi le taux d'erreur sur le test par sous-groupe (statut détaillé, symptômes, sexe, âge, période). Enfin, pour estimer les raccourcis possibles, nous testons si les mêmes vecteurs prédisent le sexe et la période d'enregistrement, et si l'AUC COVID se maintient quand on se restreint à une seule période.

### 4.9 Détection d'anomalies

Pour chaque encodeur et chaque modalité, Isolation Forest et LOF sont entraînés sur les seuls négatifs du pli d'entraînement (validation croisée groupée à 5 plis sur le train), après standardisation et ACP. Le score d'anomalie sert de score de prédiction sur le pli de validation, et nous en mesurons l'AUC.

### 4.10 Démonstration et déploiement

`app/app.py` est une interface Gradio. L'utilisateur dépose ou enregistre un son. L'application applique exactement le prétraitement et l'encodeur de l'entraînement, puis le modèle sauvegardé, et affiche le score, le seuil et le signal segmenté. Un `Dockerfile` permet de déployer l'application sur n'importe quel serveur, et la même arborescence peut être publiée telle quelle comme Space Hugging Face.


## 5. Résultats

### 5.1 Structure non supervisée

Aucune partition ne retrouve le statut COVID. Sur les 48 combinaisons (4 encodeurs, 4 modalités, 3 méthodes), l'ARI avec le statut COVID ne dépasse pas 0,12 et la NMI 0,07. Le maximum est obtenu par K-means à deux groupes sur la respiration profonde encodée par CLAP, ce qui reste un accord très faible.

HDBSCAN trouve des groupes denses dans l'espace UMAP (silhouette de 0,29 à 0,55, jusqu'à 50 % de points classés comme bruit). Ces groupes ne correspondent pas davantage au sexe ou à la période d'enregistrement : la NMI reste inférieure ou égale à 0,03 pour ces deux variables. K-means et le GMM retiennent deux groupes dans 26 cas sur 32, avec des silhouettes faibles (−0,04 à 0,27). L'espace des embeddings n'a donc pas de structure discrète nette, et ce qui le structure n'est pas la maladie.

![Figure 2. Projections UMAP des embeddings BEATs, sur le train. En haut, points colorés par statut COVID ; en bas, par cluster HDBSCAN (gris : bruit).](results/figures/umap_beats.png)

### 5.2 Baselines et modèles avancés

La figure 3 et le tableau 2 donnent l'AUC en validation croisée groupée du meilleur classifieur pour chaque encodeur et chaque modalité.

![Figure 3. AUC en validation croisée groupée (5 plis × 3 répétitions) du meilleur classifieur, par encodeur et par modalité. Barres d'erreur : écart-type entre plis.](results/figures/auc_encodeurs.png)

**Tableau 2.** AUC en CV groupée sur le train, meilleur classifieur de chaque case (le nom du classifieur est entre parenthèses).

| modalité | MFCC | wav2vec 2.0 | CLAP | BEATs |
|---|---|---|---|---|
| respiration profonde | 0,688 (LightGBM) | 0,724 (ACP+SVM) | 0,702 (SVM) | **0,741** (ACP+SVM) |
| respiration superficielle | 0,613 (SVM) | 0,638 (LightGBM) | 0,632 (LightGBM) | **0,691** (ACP+SVM) |
| toux forte | 0,683 (SVM) | 0,664 (ACP+SVM) | 0,746 (SVM) | **0,764** (ACP+SVM) |
| toux légère | 0,682 (LightGBM) | 0,662 (SVM) | 0,717 (LightGBM) | **0,735** (SVM) |
| fusion des 4 modalités | 0,653 (LightGBM) | 0,685 (LightGBM) | 0,739 (LightGBM) | **0,739** (ACP+SVM) |

Pour situer ces valeurs, le tableau 3 compare, sur la toux forte, les deux baselines aux modèles plus avancés.

**Tableau 3.** Baselines et modèles avancés sur la toux forte (AUC en CV groupée).

| classifieur | MFCC | wav2vec 2.0 | CLAP | BEATs |
|---|---|---|---|---|
| Dummy (baseline triviale) | 0,500 | 0,500 | 0,500 | 0,500 |
| Régression logistique (baseline simple) | 0,639 | 0,611 | 0,737 | 0,700 |
| kNN | 0,600 | 0,608 | 0,729 | 0,703 |
| LightGBM | 0,680 | 0,650 | 0,734 | 0,743 |
| SVM RBF | 0,683 | 0,662 | 0,746 | 0,762 |
| ACP + SVM RBF | 0,682 | 0,664 | 0,743 | **0,764** |

Quatre constats se dégagent.

1. Tous les modèles dépassent nettement le hasard. La baseline simple de référence, une régression logistique sur les MFCC, atteint 0,639 sur la toux forte ; le meilleur modèle (BEATs, ACP + SVM) gagne 0,125 point d'AUC sur elle.
2. Le choix de la représentation compte plus que celui du classifieur. Sur CLAP, la régression logistique (0,737) est à moins de 0,01 du SVM. Sur MFCC, aucun classifieur ne dépasse 0,69.
3. BEATs est le meilleur encodeur dans les cinq configurations (à égalité avec CLAP pour la fusion). BEATs et CLAP, entraînés sur des sons généraux, battent les MFCC partout. wav2vec 2.0, entraîné sur de la parole, ne se distingue que sur la respiration profonde.
4. La fusion par concaténation n'apporte rien par rapport à la meilleure modalité seule, et la respiration superficielle est la modalité la moins informative. L'ACP avant le SVM change l'AUC de moins de 0,01 avec 3 à 10 fois moins de dimensions.

### 5.3 Validation croisée imbriquée

**Tableau 4.** AUC par validation croisée imbriquée (hyperparamètres choisis par grid search interne groupé).

| encodeur | modalité | régression logistique | SVM | LightGBM |
|---|---|---|---|---|
| MFCC | toux forte | 0,664 | 0,682 | 0,664 |
| MFCC | respiration profonde | 0,673 | 0,687 | 0,701 |
| wav2vec 2.0 | toux forte | 0,667 | 0,657 | 0,653 |
| wav2vec 2.0 | respiration profonde | 0,729 | 0,715 | 0,724 |
| CLAP | toux forte | 0,722 | 0,740 | 0,733 |
| CLAP | respiration profonde | 0,722 | 0,712 | 0,711 |
| BEATs | toux forte | 0,732 | **0,759** | 0,748 |
| BEATs | respiration profonde | 0,733 | 0,739 | 0,722 |

L'optimisation des hyperparamètres déplace les AUC de quelques centièmes au plus, dans les deux sens. La régression logistique gagne le plus (jusqu'à +0,06 pour wav2vec 2.0 sur la respiration profonde), car la valeur C = 0,1 fixée a priori était trop forte pour certains encodeurs. Le classement des encodeurs ne change pas : BEATs puis CLAP sur la toux forte. Les hyperparamètres fixés à la main ne biaisent donc pas la comparaison.

### 5.4 Test final

Le meilleur modèle de chaque encodeur, choisi sur la CV, est réentraîné sur tout le train et évalué une seule fois sur le test.

**Tableau 5.** Évaluation sur le test (IC à 95 % par bootstrap, 2 000 tirages).

| encodeur | configuration | AUC CV | AUC test [IC 95 %] | sensibilité | spécificité |
|---|---|---|---|---|---|
| MFCC | resp. profonde, LightGBM | 0,688 | 0,753 [0,66 ; 0,83] | 0,70 | 0,68 |
| wav2vec 2.0 | resp. profonde, ACP+SVM | 0,724 | 0,767 [0,67 ; 0,85] | 0,65 | 0,77 |
| CLAP | toux forte, SVM | 0,746 | 0,764 [0,68 ; 0,84] | 0,73 | 0,68 |
| BEATs | toux forte, ACP+SVM | **0,764** | **0,799** [0,72 ; 0,87] | 0,74 | 0,76 |

Le test confirme le classement de la CV : BEATs obtient la meilleure AUC (0,80) et le meilleur équilibre entre sensibilité et spécificité. Mais le test ne compte que 154 à 176 participants selon la modalité, et les intervalles de confiance se recoupent. Le test seul ne permet donc pas de dire qu'un encodeur est significativement meilleur ; c'est la cohérence entre la CV répétée, la CV imbriquée et le test qui appuie la conclusion. Les AUC de test un peu supérieures à celles de la CV sont compatibles avec la variance d'un petit échantillon.

### 5.5 Effet de la fuite entre participants

**Tableau 6.** Configuration « pooled » (4 enregistrements par participant) : AUC en CV non groupée et groupée.

| encodeur, classifieur | CV non groupée | CV groupée | écart |
|---|---|---|---|
| MFCC, kNN | 0,674 | 0,613 | **+0,061** |
| MFCC, SVM | 0,713 | 0,672 | +0,041 |
| wav2vec 2.0, SVM | 0,710 | 0,674 | +0,036 |
| CLAP, SVM | 0,728 | 0,708 | +0,020 |
| BEATs, SVM | 0,795 | 0,743 | +0,052 |

Quand la même personne apparaît en apprentissage et en validation, l'AUC est surestimée de 2 à 6 points, pour tous les encodeurs et tous les classifieurs. Le kNN, qui s'appuie directement sur les voisins les plus proches, est le plus touché. BEATs l'est aussi (+0,05) : c'est l'encodeur qui code le mieux l'identité de la personne (§ 5.6). Une validation non groupée aurait fait passer BEATs de 0,74 à près de 0,80, sans aucun gain réel.

### 5.6 Interprétabilité, erreurs et facteurs de confusion

**Variables utiles (MFCC, toux forte, LightGBM).** L'importance par permutation et les valeurs SHAP désignent les mêmes variables : les moyennes des MFCC 4, 6 et 16, et la dispersion des ΔΔ-MFCC 6, 8 et 12. Les premières décrivent la forme de l'enveloppe spectrale dans les fréquences moyennes, les secondes la vitesse à laquelle le spectre change. Aucune variable ne domine : la plus importante ne fait perdre que 0,014 d'AUC quand on la permute. Pour CLAP et BEATs, les dimensions n'ont pas de sens physique et la plus importante coûte moins de 0,004 d'AUC : l'information est répartie sur de nombreuses dimensions.

![Figure 4. Valeurs SHAP du modèle LightGBM sur les MFCC de la toux forte (test) : les 15 variables les plus influentes.](results/figures/shap_mfcc_cough-heavy_LightGBM.png)

**Erreurs par sous-groupe (test).** Avec BEATs, le taux d'erreur est de 17 % chez les positifs modérés, 27 % chez les positifs légers et 40 % chez les positifs asymptomatiques (5 cas seulement). Les modèles détectent donc mieux les formes symptomatiques. Les femmes sont plus souvent mal classées que les hommes : 30 % contre 21 % avec BEATs, 41 % contre 24 % avec CLAP. Elles sont aussi deux fois moins nombreuses dans le train.

**Facteurs de confusion.** Le tableau 7 résume les contrôles faits en CV groupée sur le train, avec les mêmes vecteurs et un classifieur LightGBM.

**Tableau 7.** Ce que les embeddings permettent de prédire (AUC).

| cible | MFCC | CLAP | BEATs |
|---|---|---|---|
| sexe | 0,81 | 0,82 | 0,85 |
| période (2020 ou 2021) | 0,62 | 0,60 | 0,63 |
| COVID, enregistrements de 2020 seulement (73 positifs) | 0,58 | 0,61 | 0,65 |
| COVID, enregistrements de 2021 seulement (175 positifs) | 0,67 | 0,76 | 0,74 |

Les embeddings codent très bien le sexe, et un peu la période. À l'intérieur d'une seule période, l'AUC COVID se maintient en 2021 (0,74 à 0,76 pour CLAP et BEATs) mais baisse en 2020, où les positifs sont moins nombreux. Le signal ne se réduit donc pas à la date d'enregistrement, mais une part de confusion liée aux conditions de collecte (appareil, variant, protocole) ne peut pas être exclue.

### 5.7 Détection d'anomalies

**Tableau 8.** AUC du score d'anomalie appris sur les seuls négatifs (CV groupée, meilleur des deux détecteurs).

| modalité | MFCC | wav2vec 2.0 | CLAP | BEATs |
|---|---|---|---|---|
| respiration profonde | 0,65 | 0,49 | 0,63 | 0,60 |
| respiration superficielle | 0,58 | 0,53 | 0,62 | 0,59 |
| toux forte | 0,57 | 0,51 | 0,64 | 0,61 |
| toux légère | 0,54 | 0,51 | 0,53 | 0,52 |

Traiter les positifs comme des anomalies donne des AUC de 0,49 à 0,65, bien en dessous de l'approche supervisée (0,61 à 0,76). Les sons des positifs ne sont pas atypiques au sens d'Isolation Forest ou de LOF : ce qui rend un enregistrement atypique (bruit, micro, locuteur) n'est pas la maladie. Ce résultat rejoint celui du § 5.1.

### 5.8 Démonstration

L'application Gradio a été testée de bout en bout : un enregistrement de toux forte du corpus est prétraité, encodé par CLAP, puis classé par le SVM sauvegardé ; l'interface renvoie le score, le seuil et le signal segmenté. Le modèle par défaut est CLAP + SVM, plus léger à déployer que BEATs (dont le fichier de poids pèse 360 Mo) pour une AUC proche. Le modèle BEATs se charge avec l'option `--bundle`.

## 6. Discussion

### 6.1 Structure sans étiquettes

Les encodeurs gelés ne font pas apparaître de structure liée au COVID sans supervision. Ni le clustering ni la détection d'anomalies ne séparent les positifs. Ce que ces représentations organisent en priorité, c'est la personne : son sexe se prédit avec une AUC supérieure à 0,8, alors que le COVID plafonne vers 0,76. C'est cohérent avec leur pré-entraînement, qui récompense la description du son, pas celle de l'état de santé de celui qui le produit.

### 6.2 Pouvoir prédictif

Une information liée au COVID existe bien dans ces vecteurs, mais elle est faible et diffuse. Avec une validation qui empêche la fuite, l'AUC atteint 0,76 en CV et 0,80 sur le test pour le meilleur modèle. Les encodeurs entraînés sur des sons variés (BEATs, CLAP) font mieux que les MFCC et que wav2vec 2.0, et la toux forte est la modalité la plus informative. Ces ordres de grandeur sont ceux de la littérature sur Coswara [1] et restent loin de ce qu'exige un test de dépistage : à 74 % de sensibilité, un quart des positifs passent inaperçus.

### 6.3 Poids du protocole d'évaluation

L'écart de 2 à 6 points entre validation groupée et non groupée est du même ordre que les écarts entre encodeurs. Un protocole qui ne groupe pas par participant aurait donc pu changer les conclusions. C'est le principal enseignement méthodologique du projet, conforme aux mises en garde de [10] et [11].

### 6.4 Instabilité du seuil pour LightGBM

La version précédente du projet rapportait, pour LightGBM sur le test, des sensibilités très basses (0,13 à 0,50) et des spécificités élevées (0,85 à 0,97). La nouvelle exécution, avec des versions plus récentes des bibliothèques, donne exactement les mêmes AUC mais un déséquilibre inverse : sensibilités de 0,44 à 0,84, spécificités de 0,41 à 0,77. Les SVM, eux, donnent les mêmes valeurs d'une exécution à l'autre. Le seuil de Youden est choisi sur les probabilités de modèles entraînés sur deux tiers du train, puis appliqué au modèle réentraîné sur tout le train ; pour le boosting, ces deux distributions de probabilités diffèrent et le seuil transféré est instable. Nous retenons donc l'AUC comme critère principal, et les métriques à seuil comme indicatives.

### 6.5 Limites

- Sous-ensemble de 954 participants sur environ 2 700, choisi pour sa proportion de positifs, ce qui lie la date au statut.
- Statut et symptômes déclarés par les participants ; type de test COVID variable.
- Test de 154 à 176 participants : intervalles de confiance larges.
- Une seule couche testée pour wav2vec 2.0 et BEATs ; CLAP limité aux 10 premières secondes ; agrégation par simple moyenne temporelle.
- Pas d'appariement sur l'âge et le sexe, alors que les positifs sont plus âgés.

### 6.6 Pistes

Refaire l'étude sur le corpus complet avec un test temporel (participants les plus récents en test) ; apparier les groupes sur l'âge, le sexe et la période ; comparer les couches des encodeurs ; agréger les modalités au niveau des scores plutôt que des vecteurs ; affiner légèrement un encodeur avec une validation groupée stricte.

## 7. Conclusion

Nous avons construit une chaîne complète et reproductible, du téléchargement des données Coswara jusqu'à une démonstration déployable, pour évaluer quatre représentations audio gelées sur la détection du COVID-19 à partir de la toux et de la respiration. Sans étiquettes, aucune structure liée à la maladie n'apparaît. Avec étiquettes, BEATs et CLAP dépassent la référence MFCC et la baseline logistique, avec une AUC de 0,76 en validation croisée groupée et de 0,80 sur le test pour BEATs, mais ce pouvoir prédictif reste modeste. Le résultat le plus solide porte sur la méthode : sans groupement par participant, l'AUC est surestimée de 2 à 6 points, et les mêmes vecteurs reconnaissent mieux la personne que sa maladie.

## Références

[1] N. Sharma, P. Krishnan, R. Kumar, S. Ramoji, S. R. Chetupalli, N. R., P. K. Ghosh, S. Ganapathy. « Coswara: A database of breathing, cough, and voice sounds for COVID-19 diagnosis ». *Interspeech*, 2020.

[2] A. Baevski, H. Zhou, A. Mohamed, M. Auli. « wav2vec 2.0: A framework for self-supervised learning of speech representations ». *NeurIPS*, 2020.

[3] Y. Wu, K. Chen, T. Zhang, Y. Hui, T. Berg-Kirkpatrick, S. Dubnov. « Large-scale contrastive language-audio pretraining with feature fusion and keyword-to-caption augmentation ». *ICASSP*, 2023.

[4] K. Chen, X. Du, B. Zhu, Z. Ma, T. Berg-Kirkpatrick, S. Dubnov. « HTS-AT: A hierarchical token-semantic audio transformer for sound classification and detection ». *ICASSP*, 2022.

[5] S. Chen, Y. Wu, C. Wang, S. Liu, D. Tompkins, Z. Chen, F. Wei. « BEATs: Audio pre-training with acoustic tokenizers ». *ICML*, 2023.

[6] L. McInnes, J. Healy, J. Melville. « UMAP: Uniform manifold approximation and projection for dimension reduction ». arXiv:1802.03426, 2018.

[7] R. J. G. B. Campello, D. Moulavi, J. Sander. « Density-based clustering based on hierarchical density estimates ». *PAKDD*, 2013.

[8] L. Hubert, P. Arabie. « Comparing partitions ». *Journal of Classification*, 2(1), 1985.

[9] G. Ke et al. « LightGBM: A highly efficient gradient boosting decision tree ». *NeurIPS*, 2017.

[10] S. Kapoor, A. Narayanan. « Leakage and the reproducibility crisis in machine-learning-based science ». *Patterns*, 4(9), 2023.

[11] H. Coppock et al. « Audio-based AI classifiers show no evidence of improved COVID-19 screening over simple symptoms checkers ». *Nature Machine Intelligence*, 6, 2024.

[12] G. C. Cawley, N. L. C. Talbot. « On over-fitting in model selection and subsequent selection bias in performance evaluation ». *Journal of Machine Learning Research*, 11, 2010.

[13] W. J. Youden. « Index for rating diagnostic tests ». *Cancer*, 3(1), 1950.

[14] S. M. Lundberg, S.-I. Lee. « A unified approach to interpreting model predictions ». *NeurIPS*, 2017.

[15] F. T. Liu, K. M. Ting, Z.-H. Zhou. « Isolation forest ». *IEEE ICDM*, 2008.

[16] M. M. Breunig, H.-P. Kriegel, R. T. Ng, J. Sander. « LOF: Identifying density-based local outliers ». *ACM SIGMOD*, 2000.

## Annexe A. Conformité aux consignes du projet

| consigne | mise en œuvre |
|---|---|
| préparation et exploration des données | § 3, § 4.3 ; `01_preprocess.py`, `01b_explore.py` |
| baseline simple contre au moins deux modèles avancés | Dummy et régression logistique contre SVM, ACP+SVM, LightGBM, kNN (§ 5.2) |
| validation adaptée | `StratifiedGroupKFold` par participant, CV imbriquée (§ 4.6, § 4.7) |
| pas de fuite, séparation avant tout prétraitement | split par participant en premier (§ 4.2), fuite mesurée (§ 5.5) |
| encodeur gelé, vecteurs sauvegardés | `02_embeddings.py`, `donnees/embeddings/*.parquet` |
| au moins deux encodeurs et une réduction de dimension | quatre représentations ; ACP et UMAP (§ 2.2, § 5.1) |
| interprétabilité | permutation, SHAP, erreurs par sous-groupe, confusions (§ 5.6) |
| données ouvertes | Coswara, CC BY 4.0 (§ 3.1) |
| déploiement | application Gradio, `Dockerfile`, Space Hugging Face (§ 4.10, § 5.8) |
| dépôt Git, code Python | dépôt GitHub de l'équipe ; scikit-learn, LightGBM, PyTorch, Hugging Face |

## Annexe B. Reproduction

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run_all.sh data work
```

Sur un processeur à 4 cœurs, l'exécution complète prend environ 3 heures, dont l'essentiel pour l'extraction des embeddings wav2vec 2.0, CLAP et BEATs et pour la validation croisée des modèles. Les embeddings fournis dans `donnees/embeddings/` permettent de relancer les étapes 3 à 10 sans retélécharger l'audio.

