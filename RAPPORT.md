# Projet 10 : sons respiratoires, embeddings audio et clustering de pathologies

*Version 2, 14 décembre 2026 (ajout de BEATs). Chiffres obtenus sur un sous-ensemble de Coswara (voir § 3.1).*

## 1. Contexte et problématique

Pendant la pandémie de COVID-19, plusieurs équipes ont cherché à dépister l'infection à partir de sons
enregistrés au téléphone (toux, respiration, voix). Coswara (IISc Bangalore, CC BY 4.0) est l'un des
corpus ouverts les plus utilisés : plus de 2 700 participants, 9 enregistrements chacun, statut COVID-19
et symptômes déclarés.

Questions traitées :
1. Des représentations audio **gelées**, pré-entraînées sur d'autres données, capturent-elles une
   structure liée à la pathologie **sans étiquettes** ?
2. Quel **pouvoir prédictif** gardent-elles pour le statut COVID-19, une fois la fuite par participant
   empêchée ?

## 2. Éléments théoriques

**MFCC** (référence). Spectre de puissance sur une échelle de Mel, logarithme, puis transformée en
cosinus discrète : 20 coefficients décrivant l'enveloppe spectrale, plus leurs dérivées Δ et ΔΔ.
On agrège par moyenne et écart-type dans le temps (120 dimensions).

**wav2vec 2.0** (base, 95 M paramètres). Encodeur convolutif puis Transformer, pré-entraîné de façon
auto-supervisée sur 960 h de parole (LibriSpeech) par une tâche contrastive sur des représentations
quantifiées masquées. On prend la sortie de la couche 6 (les couches intermédiaires sont plus
« acoustiques », les dernières plus « phonétiques »), moyennée dans le temps (768 dimensions).

**CLAP** (HTSAT, LAION). Encodeur audio de type Swin Transformer sur spectrogramme, entraîné par
apprentissage contrastif audio-texte sur des sons généraux (pas seulement de la parole). Embedding
audio projeté de 512 dimensions.

**BEATs** (iter3+, AS2M, Microsoft). Transformer sur spectrogramme découpé en patchs, pré-entraîné
de façon auto-supervisée sur AudioSet (2 M clips de sons variés) en prédisant des étiquettes
acoustiques discrètes produites par un tokenizer appris itérativement. On prend la dernière couche,
moyennée dans le temps (768 dimensions). Poids chargés en mode « poids seuls » depuis une copie
Hugging Face du fichier officiel (le lien officiel est sur OneDrive).

**Réduction de dimension.** ACP (linéaire, 95 % de variance) et UMAP (graphe des k plus proches voisins,
préserve la structure locale).

**Clustering.** K-means (partition en sphères, k choisi par silhouette), mélange gaussien (densité
paramétrique, k choisi par BIC), HDBSCAN (densité hiérarchique, nombre de clusters libre, points de
bruit autorisés) appliqué après UMAP en 10 dimensions.

**Métriques.** Silhouette : cohésion contre séparation, de −1 à 1, sans étiquette. ARI (indice de Rand
ajusté au hasard) et NMI (information mutuelle normalisée) : accord entre clusters et étiquettes,
0 = hasard. AUC ROC : probabilité qu'un positif soit mieux classé qu'un négatif. Sensibilité et
spécificité au seuil choisi.

## 3. Méthodologie

### 3.1 Données (sous-ensemble)
Le dépôt complet pèse plusieurs dizaines de Go. On a téléchargé 22 dossiers de dates :
20200502 (surtout des sains) et 20200820 → 20210816 (riches en positifs). Cela donne **954 participants**,
dont 334 COVID+ (35 %).
- COVID+ : `positive_mild`, `positive_moderate`, `positive_asymp`.
- COVID− : `healthy`, `no_resp_illness_exposed`, `resp_illness_not_identified`, `recovered_full`.
- `under_validation` est exclu (hypothèse).
- Modalités retenues : respiration profonde et superficielle, toux forte et légère.

### 3.2 Séparation des données, avant tout le reste
Split **par participant**, 80 / 20 stratifié sur le statut (763 train, 191 test), fait avant le
prétraitement. Le test sert une seule fois, pour l'évaluation finale. La validation se fait par
`StratifiedGroupKFold` (5 plis × 3 répétitions, groupes = participant) à l'intérieur du train.
Tout ce qui s'ajuste (standardisation, ACP, UMAP, modèles, seuil) est ajusté sur le train ou sur le pli
d'entraînement.

### 3.3 Prétraitement (`01_preprocess.py`)
1. Rééchantillonnage à 16 kHz mono.
2. Filtre Butterworth passe-haut 50 Hz, d'ordre 4, sans déphasage.
3. Normalisation par le pic.
4. Segmentation des épisodes par énergie : seuil à 30 dB sous le maximum pour la toux et 40 dB pour la
   respiration. Les épisodes séparés de moins de 100 ms sont fusionnés. On garde ceux d'au moins 0,15 s
   (toux) ou 0,3 s (respiration), puis on les concatène.
5. Les enregistrements annotés de mauvaise qualité (0) par l'équipe Coswara sont écartés (486 sur 3 816).
   Ceux sans épisode détecté sont aussi écartés (45).

Ces étapes n'apprennent aucun paramètre, donc on peut les appliquer à tous les fichiers sans fuite.

### 3.4 Modèles
- Non supervisé (`03`) : pour chaque modalité, sur le train.
- Supervisé (`04`) : SVM RBF, ACP + SVM, LightGBM et kNN (k = 15), avec classes équilibrées.
  - **Seuil de décision** : choisi par l'indice de Youden sur des prédictions hors-pli internes
    (elles aussi groupées), jamais sur les données évaluées.
  - **Configurations** : une modalité à la fois ; fusion (4 modalités concaténées) ; « pooled »
    (4 enregistrements par participant comme échantillons distincts), qui sert à mesurer la fuite.

## 4. Résultats

### 4.1 Non supervisé
Les embeddings ne se regroupent **pas** selon le statut COVID. Tous encodeurs et toutes modalités
confondus, l'ARI avec le statut COVID reste ≤ 0,12 et la NMI ≤ 0,07. Le maximum (CLAP, respiration
profonde, K-means à 2 clusters) reste faible.

HDBSCAN trouve des clusters denses (silhouette de 0,26 à 0,52), avec 0 à 50 % de points de bruit.
Ces clusters n'ont pas plus de lien avec le sexe ou la période d'enregistrement qu'avec le COVID :
NMI ≤ 0,03 dans tous les cas. K-means et le GMM choisissent presque toujours 2 ou 3 clusters, avec une
silhouette faible (< 0,27). L'espace n'a donc pas de structure discrète nette.

Figures UMAP : `results/figures/umap_{mfcc,wav2vec2,clap,beats}.png`. Tableau complet : `results/summary.md`.

### 4.2 Supervisé : AUC en CV groupée (train), meilleur classifieur par case

| modalité | MFCC | wav2vec 2.0 | CLAP | BEATs |
|---|---|---|---|---|
| respiration profonde | 0,688 | 0,724 | 0,702 | **0,741** |
| respiration superficielle | 0,613 | 0,637 | 0,637 | **0,691** |
| toux forte | 0,683 | 0,664 | 0,746 | **0,764** |
| toux légère | 0,682 | 0,662 | 0,717 | **0,735** |
| fusion 4 modalités | 0,653 | 0,684 | **0,741** | 0,739 |

Écart-type entre plis : environ 0,03 à 0,06.

**Meilleur modèle par encodeur** (choisi sur la CV), évalué une fois sur le test :

| encodeur | configuration | AUC CV | AUC test [IC 95 % bootstrap] | sensibilité | spécificité |
|---|---|---|---|---|---|
| MFCC (référence) | resp. profonde, LightGBM | 0,688 | 0,753 [0,66 ; 0,84] | 0,35 | 0,94 |
| wav2vec 2.0 | resp. profonde, ACP + SVM | 0,724 | 0,767 [0,68 ; 0,85] | 0,65 | 0,77 |
| CLAP | toux forte, SVM | 0,746 | 0,764 [0,69 ; 0,84] | 0,73 | 0,68 |
| BEATs | toux forte, ACP + SVM | **0,764** | **0,799** [0,72 ; 0,87] | 0,74 | 0,76 |

- En CV, BEATs est le meilleur encodeur dans 4 configurations sur 5 ; pour la fusion, il est à égalité
  avec CLAP (0,739 contre 0,741). Les deux encodeurs de sons généraux (BEATs, CLAP) dépassent la
  référence MFCC dans les 5 configurations.
- BEATs a aussi le meilleur résultat sur le test (0,80) et le meilleur équilibre entre sensibilité
  et spécificité, mais son intervalle de confiance recoupe encore ceux des autres encodeurs.
- wav2vec 2.0, pré-entraîné sur de la parole, ne gagne que sur la respiration profonde.
- Sur le test (154 à 176 participants), les intervalles de confiance se chevauchent : le test seul
  ne permet pas de départager les encodeurs de façon significative.
- Les AUC test sont un peu plus élevées que les AUC CV. C'est compatible avec la variance d'un petit test.
- L'ACP avant le SVM change très peu l'AUC (±0,01), avec 3 à 10 fois moins de dimensions.

### 4.3 Mesure de la fuite

| | CV non groupée | CV groupée | écart |
|---|---|---|---|
| MFCC, kNN | 0,674 | 0,613 | **+0,060** |
| MFCC, SVM | 0,713 | 0,672 | +0,041 |
| wav2vec 2.0, SVM | 0,710 | 0,674 | +0,035 |
| CLAP, SVM | 0,728 | 0,708 | +0,020 |
| BEATs, SVM | 0,795 | 0,743 | +0,052 |

Ici, chaque participant compte 4 enregistrements. Si on ne groupe pas la CV par participant, la même
personne se trouve à la fois en train et en validation, et l'AUC est surestimée de 2 à 6 points. Le kNN,
qui mémorise des voisins, est le plus touché. BEATs est aussi très touché (+0,05) : c'est
l'encodeur qui code le mieux l'identité de la personne (AUC 0,85 pour prédire le sexe, voir § 4.4).
CLAP l'est le moins.

### 4.4 Interprétabilité et analyse des erreurs (`05_interpret.py`)
- **Permutation et SHAP (MFCC, toux forte, LightGBM).** Les variables les plus utiles sont les moyennes
  des MFCC 4 et 6, ainsi que la dispersion des ΔΔ-MFCC 5, 6, 8 et 12. Les premières décrivent la forme
  de l'enveloppe spectrale dans les médiums ; les secondes, la variabilité rapide du spectre. Aucune
  variable ne domine : la plus forte fait perdre au plus 0,014 d'AUC quand on la permute. Le signal est
  donc diffus. Figures : `results/figures/permutation_*.png` et `shap_*.png`.
- **Erreurs par sous-groupe (test).** Les positifs asymptomatiques sont les moins bien détectés : 60 %
  d'erreurs avec CLAP, sur seulement 5 cas. Les positifs modérés sont mieux détectés. Le modèle MFCC
  rate surtout les `positive_mild` (62 % d'erreurs). Le modèle CLAP fait plus d'erreurs chez les
  femmes que chez les hommes (41 % contre 24 %).
- **Facteurs de confusion.**
  - Avec les mêmes embeddings, le sexe se prédit très bien (AUC 0,81 avec MFCC, 0,82 avec CLAP,
    0,85 avec BEATs). La période d'enregistrement (2020 ou 2021) se prédit un peu (AUC 0,59 à 0,63).
  - Restreinte à une seule période, l'AUC COVID baisse en 2020 (0,58 à 0,66, avec seulement 73
    positifs) mais reste correcte en 2021 (0,67 à 0,76). Avec BEATs : 0,66 en 2020, 0,74 en 2021.
  - Erreurs de BEATs sur le test : 27 % chez les `positive_mild`, 17 % chez les modérés, 22 % chez
    les sains ; 30 % chez les femmes contre 21 % chez les hommes.
  - Le signal ne vient donc pas seulement de la date, mais une part de confusion liée au moment de
    collecte (appareil, variant, protocole) reste possible.

### 4.5 Démonstration et déploiement
`app/app.py` est une interface Gradio. On dépose un enregistrement ; le prétraitement, l'embedding et
le modèle sont exactement ceux de l'entraînement. L'interface affiche le score, le seuil et le signal
segmenté. Le modèle par défaut est CLAP + SVM sur la toux forte : il est plus léger à déployer
que BEATs, qui demande un fichier de poids de 360 Mo et torchaudio. Le modèle BEATs se charge avec
`--bundle work/models/beats_cough-heavy_PCA+SVM.joblib`. Un `Dockerfile` est fourni, ainsi que
les instructions pour un Space Hugging Face.

## 5. Discussion et limites
- **Pouvoir prédictif modeste.** Les AUC sont de l'ordre de 0,70 à 0,76 en validation honnête, ce qui
  rejoint les résultats publiés sur Coswara. C'est insuffisant pour un usage clinique.
- **Pas de structure non supervisée liée à la pathologie.** Ce que les encodeurs gelés capturent en
  priorité (locuteur, sexe, conditions d'enregistrement) domine. L'information liée au COVID n'apparaît
  qu'avec la supervision.
- **Sous-ensemble.** 954 participants sur environ 2 700. Le sous-ensemble a été choisi pour sa
  proportion de positifs, ce qui crée un lien entre date et statut. On l'a mesuré au § 4.4. Il faudrait
  refaire l'étude sur le corpus complet.
- **Étiquettes auto-déclarées**, avec des symptômes binaires et un test COVID de type variable.
- **Choix non optimisés** : hyperparamètres fixes, couche 6 de wav2vec 2.0, dernière couche de
  BEATs, CLAP limité aux 10 premières secondes.
- **Pistes** :
  - comparer les couches de wav2vec 2.0 et de BEATs ;
  - agréger plusieurs modalités au niveau du score plutôt que par concaténation ;
  - stratifier ou apparier les données par période et par sexe ;
  - évaluer sur le jeu complet avec un test temporel.

## 6. Hypothèses prises (à valider)
1. Définition binaire du statut COVID (§ 3.1) ; `under_validation` exclu.
2. Seuils de segmentation fixés à la main.
3. Sous-ensemble de 22 dossiers plutôt que le corpus complet.
4. Pour le non supervisé, une étiquette à 3 classes : sain asymptomatique / symptomatique non-COVID /
   COVID+.

## Reproduction
Voir `README.md` : `bash run_all.sh data work`. Sur CPU 4 cœurs, l'exécution complète prend environ
2 h, dont l'essentiel pour l'extraction des embeddings wav2vec 2.0, CLAP et BEATs.
