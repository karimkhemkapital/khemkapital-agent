# Résultats de la campagne locale sur RTX 2050

**8 missions réussies sur 8 · 16 tests numériques réussis · 44 tests de plateforme réussis, aucun ignoré.**

Mesures du 2026-12-28 sous Windows, Python 3.12.10, PyTorch 2.12.0+cu126, CUDA 12.6, pilote 621.47. Révision locale `27007c6c1565`. Les poids sont chargés en NF4 avec calcul en float16. Les deux modèles tournent en alternance sur une NVIDIA GeForce RTX 2050 de 4 Go.

## Résultats numériques

Les quatre premières missions partent sans module. Les quatre suivantes corrigent des sources défectueuses. Deux tests par projet et un contrôle numérique externe déterminent le résultat. La colonne « revue » donne la réponse binaire de Jet-Nemotron.

| Mission | Mesure | Valeur | Seuil ou cible | Revue |
|---|---|---:|---:|---|
| Chaleur · Crank–Nicolson | Erreur maximale sur trois maillages | 0,0001225 | < 0,001 | PASS |
| Kepler · Verlet | Dérive relative maximale de l’énergie | 8,527e-06 | < 0,001 | PASS |
| QR · Householder | Écart maximal des valeurs propres | 4,619e-14 | < 10⁻⁷ | PASS |
| Schrödinger 1D | Énergie fondamentale à N = 40 | 0,4973 | 0,5 ± 0,02 | PASS |
| Van der Pol · RK4 | Erreur après une période | 3,188e-09 | < 10⁻⁶ | PASS |
| Boris · Lorentz | Erreur maximale sur la vitesse au carré | 1,998e-15 | < 10⁻¹⁰ | PASS |
| FFT · Cooley–Tukey | Écart maximal avec la DFT | 6,758e-13 | < 10⁻⁹ | PASS |
| Double pendule | Dérive maximale de l’énergie | 1,215e-06 | < 10⁻⁴ | PASS |

Le moment angulaire de Kepler dérive au plus de 8,216e-15. L’oscillateur de Van der Pol atteint -2,009 et 2,009. La position x obtenue par Boris vaut 50,27 pour une cible de 50 ± 2. La FFT a été comparée à une DFT complexe pour les puissances de deux de 1 à 64.

## Temps et tokens des huit missions

| Mission | Entrée | Sortie | Total | Durée (s) | Appels LLM (s) | Sortie par seconde, appels LLM |
|---|---:|---:|---:|---:|---:|---:|
| Chaleur · Crank–Nicolson | 836 | 572 | 1 408 | 60,56 | 58,37 | 9,80 |
| Kepler · Verlet | 794 | 381 | 1 175 | 17,57 | 15,34 | 24,84 |
| QR · Householder | 1 349 | 1 171 | 2 520 | 40,02 | 37,68 | 31,08 |
| Schrödinger 1D | 913 | 557 | 1 470 | 20,93 | 18,68 | 29,82 |
| Van der Pol · RK4 | 1 198 | 640 | 1 838 | 28,65 | 26,28 | 24,35 |
| Boris · Lorentz | 809 | 492 | 1 301 | 23,33 | 20,47 | 24,04 |
| FFT · Cooley–Tukey | 960 | 564 | 1 524 | 24,88 | 22,53 | 25,03 |
| Double pendule | 590 | 323 | 913 | 16,74 | 13,65 | 23,66 |
| **Ensemble** | 7 449 | 4 700 | 12 149 | 232,68 | 213,00 | 22,07 |

Les durées couvrent la préparation de chaque projet, les appels, les outils, la vérification et la clôture. L’initialisation commune du processus est exclue. Le premier appel de chaque modèle inclut le chargement à la demande. Les appels sont chronométrés avec synchronisation CUDA. Le débit inclut le traitement du prompt. Sur le parcours complet, les sorties représentent **20,20 tokens/s**.

| Périmètre | Entrée | Sortie | Total | Appels | Durée cumulée des appels (s) |
|---|---:|---:|---:|---:|---:|
| Ministral-3-3B-Instruct | 5 665 | 4 692 | 10 357 | 34 | 191,36 |
| Jet-Nemotron-4B | 1 784 | 8 | 1 792 | 8 | 21,63 |
| Plateforme, hors missions | 331 | 44 | 375 | 10 | 66,01 |
| Ensemble instrumenté | 7 780 | 4 744 | 12 524 | 52 | 279,01 |

Les compteurs viennent de `RoleEngine.generate`. La colonne entrée inclut les consignes et le formatage. Les données en cache et les relectures CUDA ne sont pas ajoutées. Deux appels directs de comparaison à `TextHarness` échappent à ce compteur. Les anciens essais sont exclus.

## Deux modèles sur 4 Go

- Les quatre premières générations de contrôle alternent Jet, Ministral, Jet, Ministral. Chaque modèle reproduit les mêmes identifiants de tokens à sa seconde intervention. Le moteur garde les deux modèles chargés à partir du deuxième appel. Les graphes sont distincts et réutilisés. Ce test ne mesure pas une génération simultanée.
- Sur les 44 tests, le pic PyTorch atteint 2 898,18 Mio alloués et 3 048,00 Mio réservés. Le maximum échantillonné sur toute la carte après les appels est de 3 969,90 Mio. Le pic réservé sur les huit missions atteint 3 130,00 Mio.
- Sur les missions, 34 générations sont capturées, avec 4 658 tokens rejoués. Les huit avis de Jet utilisent le choix contraint PASS/FAIL hors graphe. La revue seule ne constitue pas une preuve de justesse.
- Le test d’alternance vérifie aussi la croissance du cache KV, la concordance avec TextHarness et la libération des rôles. Après une proposition vérifiée, Jet active 239 076 neurones sur 283 392. Une erreur numérique injectée augmente ensuite ce budget, sans changer le graphe de Ministral. Le journal ne donne pas la nouvelle valeur exacte.

## R+, R−, contradictions et mémoire

Les huit journaux de la campagne contiennent **86 R+**, **0 R−** et **0 Σ**. Ce sont des événements, plusieurs par mission. Un R+ technique indique qu’une opération s’est déroulée correctement. Il ne représente pas une réponse scientifique supplémentaire.

| Origine du retour | Événements | Correspondances dans le coffre final |
|---|---:|---:|
| runtime | 42 | 16 |
| terminal | 16 | 16 |
| step | 8 | 8 |
| review | 8 | 8 |
| tool | 8 | 8 |
| codechain | 4 | 4 |

Le coffre garde le dernier état d’exécution de chaque rôle par mission. CodeChain garde la chronologie. La correspondance repose sur l’identifiant d’événement et l’empreinte du contenu. Les cibles absolues sont réduites au nom du fichier dans les extraits publics.

- **Échecs observés avant cette campagne.** Les [18 blocs R− archivés](r-moins.json) comprennent 17 échecs du terminal et une erreur de syntaxe. Chacun a une note correspondante dans le coffre. Ils proviennent de 7 missions. Ils sont exclus des durées et des tokens ci-dessus.
- **Autres archives.** Le [relevé antérieur](historique.json) contient 50 autres R−, dont 14 liés au conseil et 11 aux boucles. 41 correspondent à une note du dossier des erreurs. Les neuf autres restent attestés uniquement par leur chaîne dans ce rapprochement. Les 68 blocs historiques ne représentent pas 68 missions distinctes.
- **Contrôles négatifs effectués dans cette campagne.** `test_failing_edited_test_records_single_terminal_r_minus` vérifie l’enregistrement unique d’un échec simulé. `test_corrected_step_keeps_history` vérifie qu’une correction désactive le R−, conserve l’historique, réduit l’incertitude et laisse la chaîne valide.
- **Contradiction.** `test_council_disagreement` simule deux réponses incompatibles. Le test exige un Σ pour chaque rôle et refuse de considérer le gagnant comme vérifié. Cette simulation est distincte des huit avis réels.
- **Réparation.** Les contrôles intermédiaires ont rejeté 4 candidats sur Boris et le pendule avant validation. Ces essais locaux ne sont pas comptés comme R− sauf inscription dans la chaîne.

## Introspection et intégrité

| Mission | Itérations | Avant outil | Résultats outil | Obligations manquantes | Blocs de chaîne |
|---|---:|---:|---:|---:|---:|
| Chaleur · Crank–Nicolson | 5 | 8 | 8 | 0 | 17 |
| Kepler · Verlet | 5 | 8 | 8 | 0 | 17 |
| QR · Householder | 10 | 8 | 8 | 0 | 22 |
| Schrödinger 1D | 6 | 10 | 10 | 0 | 18 |
| Van der Pol · RK4 | 4 | 10 | 10 | 0 | 17 |
| Boris · Lorentz | 4 | 10 | 10 | 0 | 17 |
| FFT · Cooley–Tukey | 4 | 10 | 10 | 0 | 17 |
| Double pendule | 4 | 10 | 10 | 0 | 17 |

Les journaux SQLite donnent 8 tours, 42 itérations, 74 événements avant outil, 74 observations et 8 réponses finales. Les huit contrats ont enregistré inspection, assertions et tests. Les listes de tâches ouvertes sont vides. Les tests de plateforme vérifient aussi le rejet des preuves périmées, des tests vides et d’un verdict indépendant négatif.

Les empreintes et les liens entre les 142 blocs ont été recalculés avant extraction. Les huit têtes de chaîne concordent. Les 16 fichiers correspondent aux blocs de vérification. 16 fichiers sur 16 sont identiques à ceux de la campagne précédente.

## Périmètre et pièces justificatives

La suite de plateforme a exécuté 44 tests en 92,377 secondes. Elle couvre notamment l’allocation, les masques de neurones, le stockage, le décodage JSON, le routage, les boucles, la mémoire, les preuves et les contrôles de projet. L’inventaire de 286 références a été reconstitué depuis la liste fournie. Son contrôle est statique. Il ne démontre pas l’activation simultanée de ces 286 éléments.

Les missions sont guidées par les consignes enregistrées et un plan par fonction. La génération est neuve. L’agent assemble les fonctions, combine deux propositions pour QR et teste des changements de signe ciblés pour Boris et le pendule. Le contrôle numérique externe sert aussi à choisir les corrections sur ces deux missions. Les résultats concernent les entrées testées.

- [Plateforme, matériel, appels CUDA et journal des 44 tests](plateforme.json)
- [Huit résultats, mesures par appel, tests, empreintes et chronologie d’introspection](resultats.json)
- [Retours de la campagne et correspondances dans le coffre](retours.json)
- [R− historiques et règles de correction](r-moins.json)
- [Empreintes SHA-256 des pièces publiables](SHA256SUMS)

Les fichiers de résultats sont des extraits sans chemins personnels. Les empreintes permettent de vérifier ces pièces. La reproduction intégrale des exécutions nécessiterait aussi les sources et les données de test retirées du dossier.
