# `tiny-eco-fr` — Notes & Matière pour le Rapport Technique / Papier

*Document vivant — mis à jour à chaque jalon validé (branche `fr/sprint-0`).*
*Règle scientifique : tous les chiffres reportés ici proviennent d'évaluations mesurées et tracées (`reports/`, `docs/suivi.csv`, Drive `runs_p4/`). Le test scellé (`feats/sealed_test_fr/`) reste strictement non ouvert jusqu'au gel final Phase 5.*

---

## 1. Thèse centrale & positionnement

**Problème :** L'ASR français open-source moderne repose quasi exclusivement sur des modèles autorégressifs massifs (`Whisper-large-v3` `1,55 B`, `Voxtral`, `Cohere Transcribe 2B`, `Qwen-Audio-4-ASR` API propriétaire), incompatibles avec un déploiement **100 % offline, mono-thread CPU/WASM dans le navigateur**, à faible empreinte (`≤ 25 Mo` d'actifs actifs, `< 75 MiB` de pic RAM incrémental, `≥ 50×` temps réel) et sous licence **Apache-2.0** avec données entièrement traçables et permissives.

**Approche (`tiny-eco-fr` v2) :** Plutôt que de grossir l'encodeur acoustique par force brute, combiner :
1. **Un encodeur CTC Conformer ultra-compact (`~12,8 M` params, `14,07 Mo` INT8 per-channel)** entraîné par distillation multi-couches `MVQ-KD` (`16×` compressée) depuis `IBM Granite 5.0 470M TurboCTC` (Apache-2.0).
2. **Une pile linguistique découplée, rapide et adaptée au français** : décodeur faisceau entier en **WASM SIMD128 (`17 Ko`)** + lexique 131k + modèle de langue KenLM 3-gramme `C0` (`~9–10 Mo`) + **résolveur neuronal Bi-GRU INT8** (`~0,4–1,0 Mo`) ciblant les homophones grammaticaux français (puis, en Phase 5, ponctuation / majuscules / noms propres via les durées de pauses CTC 40 ms + hotwords).
3. **Une rigueur expérimentale complète :** évaluations multi-domaines sur **6 jeux dev** (`8 094` clips au total dont `FLEURS` *zero-shot*), comparaisons appariées par bootstrap, détection/élimination des fuites 8-grammes (`0` fuite dev/test), et documentation explicite des **résultats négatifs** (hypothèses falsifiées).

---

## 2. Protocole d'évaluation & hygiène scientifique

- **6 domaines de développement (`8 094` clips, normalisation lexicale `fr-v1` + série `fr-v1+num`) :**
  - `fleursval-dev` (*out-of-domain / zero-shot*, non présent en train) — lecture variée, noms propres, nombres.
  - `mlsdev-dev` — livres audio LibriVox (littéraire, longues phrases).
  - `cv_fr_dev-dev` — Common Voice 28.0 FR (crowdsourcé multi-accents/micros, strictement *speaker-disjoint* du train).
  - `voxpopuli_dev_00-dev` — Parlement européen (formel, acoustique propre, débit soutenu).
  - `vibravox_clean_dev_00-dev` — voix studio propre (micro casque/table).
  - `vibravox_noisy_dev_00-dev` — bruit ambiant réel calibré (robuste en conditions difficiles).
- **Banc gelé `972` clips (`clip_list_sha256_16: e14d449ad33c9542`) :** sous-ensemble stratifié sur les 6 domaines utilisé pour le bootstrap apparié (`1 000` tirages, IC95 %, `p` bilatéral) et les profils RTFx/RAM.
- **Test scellé (`feats/sealed_test_fr/`) :** strictement isolé, jamais téléversé sur Colab/Drive, jamais évalué avant le gel final Phase 5.
- **Audit anti-fuite 8-grammes (Phase 3, audit adversarial Codex) :**
  - `308` lignes d'entraînement (`59` S2 + `249` S3) présentant un chevauchement de 8-gramme avec le test scellé ont été détectées et purgées avant la Phase 4 (`0` chevauchement restant vérifié).
  - `168` fuites 8-grammes supplémentaires bloquées lors de la curation des `460 h` YODAS-Granary.

---

## 3. Résultats clés & contributions par phase

### 3.1 Baseline S2 `200 h` (`6d6d9ee`) — Diagnostic de la structure d'erreurs du français
- Encodeur `classic d=160` (`9,95 M`, 16 couches `squeeze=(4,12)`, `k=15`, `factor=4`) + tête de contexte `Head(k=2)`.
- **Macro 6 domaines :** `29,33 %` greedy → **`21,07 %`** décodé (`head2_c0`), `63–68×` RTFx 1-thread WASM (encodeur seul `103–116×` → le décodeur JS absorbait ~40 % du CPU).
- **Diagnostic d'erreurs (`reports/s22_ablations/fr_error_diag_s2_200h.json`) :**
  - **Homophones français :** **`4,83 pp` macro** de WER résiduel, représentant **`40,2 %` micro** (et jusqu'à **`68,8 %`** sur `vibravox_noisy` et **`53,2 %`** sur `vibravox_clean`) de l'écart `Oracle@8` !
  - **Résultat négatif #1 — `Head(k=2)` :** la tête de contexte autorégressive à 2 tokens (héritée de l'upstream anglais) **dégrade** de **`+1,30 pp` micro** (`p = 0,0`) sur le français malgré un fine-tuning dédié, tout en imposant un cache latent lourd.

### 3.2 Phase 1 (`655a60f`) — Décodeur faisceau complet en WASM SIMD128 & verbaliseur FR
- Portage complet (`readContext` + trie lexique 131k + table binaire KenLM `ECOCTX01` + dot-product `f32x4`) en `js/beam_decoder.wasm` (**`17 Ko`**).
- **Parité exacte :** `972 / 972` sorties top-1 bit-à-bit identiques au décodeur JS de référence.
- **Accélération :** **`3,28×`** sur le décodage → pipeline complet porté de `63–68×` à **`98–109×` RTFx** 1-thread WASM.
- Verbaliseur numérique FR (`fr-v1+num`) harmonisé données/évaluation (séries dev séparées conservées pour la continuité historique).

### 3.3 Phase 2 (`64062ae`) — Pile linguistique pure-CTC + Bi-GRU Homophones `421 Ko`
- **Suppression définitive de `Head(k=2)` et élimination de `k=4` factorisée / `C32` (résultats négatifs #2 & #3).**
- **Pile verrouillée :** `faisceau pure-CTC WASM (w=16) + lexique 131k + KenLM C0 (10 Mo) + Bi-GRU bidirectionnel Cloze INT8 (421 Ko)` avec protection explicite des termes métier / OOV.
- **Gain sur S2 `200 h` gelé :** `21,07 %` → **`19,90 %` macro** (`−1,40 pp` apparié, `p = 0,0`), **`98×` RTFx** 1-thread WASM.
- *Note licence Phase 5 :* le Bi-GRU prototype Phase 2 incluait du texte Wikipedia (`CC-BY-SA`) et sera ré-entraîné en Phase 5 sur corpus **100 % permissif** (`CC0 / PD / CC-BY`) dans sa version multifonction.

### 3.4 Phase 3 (`2f60390`) — `MVQ-KD` (compression `16×`) & curation `460 h` YODAS-Granary
- **Problème stockage KD :** les cibles cachées 80 ms de Granite 5.0 (2 couches × 256-D en `uint8` PCA) pèsent `~23 Mo/h` (`~32 Go` pour `1 400 h` rien qu'en cibles KD).
- **Solution `MVQ-KD` :** quantification vectorielle résiduelle multi-étages (`RVQ-16`, `16` octets/trame/couche → **`1,44 Mo/h`**, compression **`16×`**).
- **Validation appariée `2 × 20k` sur S2 `200 h` (`d=160`, `--ordered-batches --seed 202`, `reports/v2_phase3/p3_mvq_vs_u8_gate_final.json`) :**
  - **Vitesse d'entraînement :** **`−7,02 %` de temps wall-clock** (`121,9 min` vs `131,1 min`) grâce à la réduction drastique des défauts de cache `mmap`.
  - **Greedy `972` clips :** `PCA-u8 22,396 %` → **`MVQ-KD 22,061 %`** (`−0,335 pp`, IC95 `[−0,881 ; +0,184]`). Sur les `8 094` clips dev complets : macro `−0,137 pp`, micro `−0,024 pp` (`[−0,176 ; +0,117]`).
  - **Pile complète OOF (`972` clips, WASM pure-CTC + 131k + C0 + Bi-GRU, `102–109×` RTFx) :**
    - `PCA-u8 20k` : `15,726 %` macro / `17,445 %` micro.
    - **`MVQ-KD 20k` : `15,703 %` macro / `17,345 %` micro** (`fleurs 21.85`, `cv 19.10`, `mls 18.54`, `vox 12.92`, `vib_c 11.65`, `vib_n 10.16`) — `MVQ-KD` agit comme un léger régulariseur et **bat déjà tous les objectifs initiaux de Phase 5 sur seulement `200 h` et `9,8 M` paramètres !**
- **Curation YODAS-Granary FR (`reports/v2_phase3/yodas_460h_drive_audit.json`) :**
  - **`460,032 h`** (`23 × 20 h`, `320,02 h` `fr000/ast` + `140,01 h` `fr100/ast`, licence `CC-BY-3.0`), `218 014` clips retenus sur `470 459` vus (`46,34 %`).
  - Filtrage par **triple consensus d'enseignants** (`Whisper-large-v3 + Qwen2.5-7B + Granite 5.0 470M`, seuil `CER ≤ 5 %`) → **CER moyen accepté = `1,175 %`**, `0` doublon audio inter-shards, `14,038 Go` au total (`mel.u8 + MVQ-KD`).
  - *Astuce infra L4 :* `OMP_NUM_THREADS=3` sur Colab 12 vCPU a multiplié par **`3,1×`** le débit d'extraction (GPU `13 % → 84–95 %`).

### 3.5 Phase 4 (en cours sur NVIDIA L4 `bf16`) — Duel d'architectures `600 h` & optimisation export INT8
- **Corpus commun audité `v2_600h` :** `599,26 h` réelles (`354 772` clips, `0` fuite dev/test) : CV28 `400 h` (`×1`), YODAS `80 h` (`×2`), MLS `63 h` (`×2`), VoxPopuli `52 h` (`×2`), VibraVox clean `2,7 h` (`×10`), VibraVox noisy `1,5 h` (`×15`) → `840,3 h` effectives + `2,5 h` OpenSLR 28 bruit.
- **Hyperparamètres communs (`20k` steps, `batch_frames=80 000`, `--ordered-batches`, `Muon lr=2.5e-3`, `warmup=1500`, `dropout=0.08`, `ema=0.999`, `MVQ-KD`, aug forte `strength=0.45`) :**

#### Résultats mesurés — Vague `seed 42` (`20k` steps, greedy brut sur `8 094` clips dev)

| Architecture | Params | INT8 per-ch ONNX* | RTFx 1t WASM *(enc.)* | Durée L4 | **Macro greedy** | `fleurs` | `mls` | `cv` | `vox` | `vib_n` | `vib_c` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `U5` *(160/224/320@160ms, k=9, w=16, RMSNorm)* | `13,27 M` | `14,28 Mo` | `119–135×` | `92,3 m` | `23,24 %` | `30.41` | `27.55` | `24.49` | `21.00` | `18.72` | `17.26` | **Falsifié (`+3,29 pp` vs `d=160`)** |
| `Cisaille` *(160/256@80ms, k=9, w=16, RMSNorm)* | `13,36 M` | `14,48 Mo` | `98–118×` | `109,6 m` | `20,67 %` | `26.05` | `24.60` | `22.07` | `18.96` | `14.89` | `17.43` | Battu sur 5/6 domaines (`+0,72 pp`) |
| `classic d=160` *(40→80→40ms, k=15, ff=4.0)* | `9,79 M` | `10,65 Mo` | `91–103×` | `95,6 m` | `19,95 %` | `25.21` | `23.53` | `21.34` | `18.05` | `16.80` | `14.77` | Baseline solide |
| **`classic d=192 ff=3.5`** *(40→80→40ms, k=15)* | **`12,82 M`** | **`14,07 Mo`** | **`75–87×`** | `105,8 m` | **`18,42 %`** | **`22.62`** | **`22.25`** | **`19.98`** | **`17.08`** | **`14.07`** | **`14.52`** | **Leader 6/6 (`−1,53 pp` vs `d=160`)** |

*\*Avec conversion sans perte `Conv1d(1) → Linear` à l'export (`max_abs_diff = 2e-6` vs PyTorch FP32).*

- **Résultats négatifs #4 & #5 (matière très appréciée en papier !) :**
  - **`U5` (`+3,29 pp`) :** descendre à une résolution temporelle de **`160 ms`** (`6,25 Hz`) dans le cœur du Conformer dégrade fortement le français (débit syllabique élevé, liaisons, groupes consonantiques rapides) malgré `13,27 M` paramètres.
  - **`Cisaille v1` (`+0,72 pp` vs `d=160`) :** supprimer la compression `160 ms` récupère `−2,57 pp` d'un coup, mais l'association `k=9` + FFN étroit (`ff_mult=2.125`) + attention locale `w=16` à 40 ms reste derrière l'architecture `classic` (`k=15`, `ff_mult=4.0`, attention globale 40 ms).
- **Trouvaille ingénierie export — Conversion `Conv1d(1) → Linear` (`train/export.py`) :**
  - Dans `onnxruntime.quantization.quantize_dynamic(..., op_types_to_quantize=["MatMul", "Gemm"])`, les convolutions ponctuelles `Conv1d(..., kernel_size=1)` (`pw1`/`pw2` du Conformer) ne sont **pas quantifiées** et restent en FP32 (`+3,92 Mo` gaspillés sur `d=160`, `+5,61 Mo` sur `d=192`).
  - Leur remplacement au moment de l'export par des couches `nn.Linear` mathématiquement identiques (poids `weight.squeeze(-1)`) est vérifié à **`2e-6` max abs diff** contre PyTorch sur 12 longueurs (`1..2999` frames), supprime 32 transpositions de tenseurs, et fait passer `d=192 ff=3.5` (`12,82 M`) de `19,29 Mo` à **`14,07 Mo` INT8 per-channel** (rendant l'ensemble du bundle `≤ 25 Mo` viable !).

#### Résultats mesurés — Duel apparié 2 graines (`20k` steps, greedy brut sur `8 094` clips dev)

| Modèle (`v2_600h`, `--ordered-batches`) | Seed `42` | Seed `137` | **Moyenne 2 graines** | `fleurs` *(moy.)* | `mls` *(moy.)* | `cv` *(moy.)* | `vox` *(moy.)* | `vib_n` *(moy.)* | `vib_c` *(moy.)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `classic d=160` (`9,79 M`, `10,65 Mo` INT8) | `19,95 %` | `19,91 %` | **`19,93 % ± 0,02`** | `25,10 %` | `23,64 %` | `21,30 %` | `18,13 %` | `16,12 %` | `15,31 %` |
| **`classic d=192 ff=3.5`** (`12,82 M`, `14,07 Mo` INT8) | **`18,42 %`** | **`18,37 %`** | **`18,40 % ± 0,03`** | **`22,62 %`** | **`22,22 %`** | **`19,91 %`** | **`17,16 %`** | **`13,66 %`** | **`14,81 %`** |
| **Gain `d=192 ff=3.5` vs `d=160`** | **`−1,53 pp`** | **`−1,54 pp`** | **`−1,535 pp`** *(3,1× la porte `0,50 pp`, `12/12` cellules gagnées !)* | **`−2,48`** | **`−1,42`** | **`−1,39`** | **`−0,97`** | **`−2,46`** | **`−0,50`** |

- **Verdict Phase 4 Partie A :** **`classic d=192 ff=3.5` (`12,82 M`, `14,07 Mo` INT8 per-channel)** qualifié haut la main comme finaliste officiel (`−1,535 pp` macro, écart-type `0,025 pp`, victoire `6/6` domaines sur les 2 graines).

#### Emplacements réservés — Phase 4 Partie B (en cours sur L4)
- **Ablation CTC auxiliaire IPA `40 ms` (`10k` pas appariés sur `d=192 ff=3.5`, `seed 42`, `0 o` / `0 ms` à l'export ONNX) :**

| Bras (`v2_600h`, `10k`, `--ordered-batches`) | Durée L4 | **Micro `182 881` mots** | **Macro 6 dom.** | `fleurs` *(5 985 m.)* | `mls` *(92 163 m.)* | `cv` *(38 833 m.)* | `vox` *(43 963 m.)* | `vib_n` *(732 m.)* | `vib_c` *(1 205 m.)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ipa0` (`--ipa-weight 0.0`, témoin) | `53,3 m` | `25,81 %` | `24,09 %` | `29.49` | `28.20` | `25.07` | `21.19` | `19.54` | `21.08` |
| `ipa15` (`ipa_fr.py` règles, `w=0.15`) | `55,8 m` | `25,15 %` (`−0,66 pp`) | **`22,81 %`** (`−1,29 pp`) | **`28.59`** | `27.42` | `24.47` | **`20.85`** | **`18.17`** | **`17.34`** |
| **`ipa15_v54` (`FrenchG2P v5.4`, `w=0.15`)** | **`54,2 m`** | **`24,90 %` (`−0,91 pp` vs `ipa0`, `−0,25 pp` vs `rules`)** | `23,26 %` (`−0,83 pp`) | `28.69` | **`27.03`** | **`24.05`** | `20.91` | `19.95` | `18.92` |

- **Enseignement scientifique & méthodologique clé (3 bras IPA `40 ms` + piège de variance VibraVox) :**
  - Les **deux** supervisions IPA battent nettement le témoin sans IPA (`−0,66` à `−0,91 pp` micro sur `182 881` mots, `−0,83` à `−1,29 pp` macro) pour **`0 octet`** et **`0 ms`** à l'inférence ONNX !
  - **Pourquoi `rules` devançait `v5.4` en macro non pondérée sur VibraVox (analyse statistique + phonétique) :**
    1. **Bruit d'échantillonnage pur :** `vibravox_noisy_dev_00` (`66` clips, **`732` mots**, `0,40 %` du dev, **`IC95 ≈ ±2,84 pp`**) et `vibravox_clean_dev_00` (`106` clips, **`1 205` mots**, `0,66 %` du dev, **`IC95 ≈ ±2,22 pp`**) ne pèsent que **`1,06 %` des `182 881` mots dev**, mais **`33,3 %` de la moyenne macro** ! Un écart de `1,5 pp` sur `vib_n` correspond à seulement `~11` mots.
    2. **Supériorité statistique de `FrenchG2P v5.4` (`tiny-voca`, Apache-2.0) :** sur l'ensemble des **`182 881` mots dev (WER micro)**, `FrenchG2P v5.4` atteint **`24,90 %`** contre `25,15 %` pour `ipa_fr.py` (`−0,25 pp`, `> 2,5σ`, avec `MLS −0,39 pp` et `CV −0,42 pp`) tout en étant plus rapide via cache O(1) (`54,2 m` vs `55,8 m`).
    3. **Erreurs phonétiques sévères dans `ipa_fr.py` (vérifiées directement sur phrases VibraVox) :** ex. `l'agence → l a Z A~ k` (vs `l a ʒ ɑ̃ s`), `villages → v i l a g` (vs `v i l a ʒ`), `débuts → d e b y t` (vs `d e b y`), `domaines → d O m E~` (vs `d o m ɛ n`), `président → p R e z i d` (vs `p ʁ e z i d ɑ̃`), `cristalline → k R i s t a l E~` (vs `k ʁ i s t a l i n`).
  - **Décision retenue :** pas de faux « cumul » à espérer d'un bruit sur `732` mots — **`FrenchG2P v5.4`** est retenu à la fois pour l'entraînement long **`p4_d192_ff35_60k_s42`** (et Phase 5 `180k`) ET pour construire la table exacte des homophones 131k + simulateur de confusions du Bi-GRU multifonction Phase 5. Pour l'évaluation locale finale Phase 4/5, nous inclurons aussi la totalité des shards VibraVox dev disponibles (`vibravox_clean_dev_00..03` = `4 769` mots et `vibravox_noisy_dev_00..01` = `1 461` mots) afin de diviser par 2 la variance sur ce domaine.

- **Confirmation longue `60k` steps (`600 h`, L4 `bf16`) :**
  - `p4_d192_ff35_60k_s42` (`--ipa-weight 0.15 --ipa-cache ipa_v54_cache.pt`, `FrenchG2P v5.4`) vs `p4_d160_60k_s42` (greedy + pile complète WASM + INT8 + RAM/RTFx Node & Chrome) : *en cours sur L4*.

---

## 4. Feuille de route Phase 5 (verrouillée après brainstorming Codex × Claude Code Opus `xhigh`)

### 4.1 Montée en échelle `1 400 h` (`L4 bf16`, `~133 CU` restants après Phase 4)
- **Mix orienté oral réel (correction `VoxPopuli` ≤ 211 h totales) :**
  - `YODAS-Granary` consensus `460 h` (`~40 %` des présentations) + **tranche `YODAS` rejetée recyclée en *KD-only* (`~150 h` / `~10 %` des présentations)** : masque de perte sans CTC/IPA (distillation `MVQ-KD` seule après filtre langue/musique) pour réinjecter la parole spontanée rapide/accentuée écartée par le filtre triple-consensus (`46,34 %`), sans bruit d'étiquettes ni nouvelle licence.
  - `CV28` `300 h` (`~20 %`), `S2` `200 h` (`~12 %`), `VoxPopuli` `+140 h` nouvelles (`~10 %`), `MLS` `+150 h` (`~8 %`), **`OpenSLR 57` Afrique FR (`Apache-2.0`, split locuteur-disjoint : `~80 %` / `~18 h` / `~190` locuteurs en train sur-échantillonnés pour la couverture accents, `~20 %` / `~4 h` / `~42` locuteurs réservés en eval disjointe)**.
  - *Principe directeur :* le produit prime toujours sur la pureté *zero-shot* d'un benchmark — seule la compatibilité **Apache-2.0** et une séparation stricte **train/test locuteur- et document-disjointe** décident de l'entrée en train.
  - Décision *warm-start* depuis le gagnant Phase 4 `60k` (`120k` pas additionnels) vs *from scratch* (`180k`) tranchée après mesure du coût réel `CU/h` sur un pilote court `1 400 h`.
- **Robustesse téléphonie 8 kHz & chaîne micro navigateur (`src/tiny_eco/augment.py`) :**
  - Calibrer d'abord en espace Mel : chute franche au plancher `> 3,4–3,8 kHz` (Nyquist 8 kHz), passe-haut `~300 Hz` systématique sur la branche téléphone, bruit dépendant du signal et micro-pertes de paquets (`~12 %` des présentations).
  - Mesurer l'écart sur `200` clips dev passés en vrais codecs **G.711, AMR-NB, Opus, Bluetooth et MP3/AAC** (la vraie cible navigateur `getUserMedia` + uploads). Ne générer des shards waveform que si un écart persiste (en réutilisant les indices `MVQ-KD` propres déjà extraits, alignés à `< 10 ms`, zéro coût Granite).
- **Quantification :** INT8 per-channel (via `Conv1d(1) → Linear`, `14,07 Mo`) ; QAT en secours uniquement si perte `> 0,30 pp`.

### 4.2 Optimisations runtime `0 h` L4 / `0` octet (long-form, streaming & pile linguistique)
- **Long-form ([`js/chunk.js`](../js/chunk.js)) — Couture de logits `40 ms` :**
  - Remplacer la coupe sèche sans chevauchement (`20–30 s`) par un chevauchement de `~2 s` *uniquement lorsque la vallée n'est pas réellement silencieuse*, aligné sur la grille `40 ms` (`640` échantillons).
  - Basculer entre chunks sur une trame où les deux prédisent `blank`, puis passer **un seul faisceau continu** sur les logits cousus (conserve le contexte `C0` et les pauses à travers la coupure, zéro déduplication texte).
- **Streaming Live ([`js/live.js`](../js/live.js)) — Fin du sur-calcul `20×` :**
  - Le mode actuel (`window=8 s / hop=0,4 s`) ré-encode `20 s` d'audio par seconde réelle (`~267 ms/s` à `75×`).
  - Passer à une **fenêtre ancrée sur la dernière pause commise** (`~3 s` moy., `hop=0,6 s` → `~5×`, `~67 ms/s`), partiels *greedy* à latence minimale, puis **une seule passe `WASM beam + C0 + Bi-GRU` à l'endpoint** (détecté gratuitement par `~500 ms` de *blanks* CTC + énergie, sans Silero VAD de `2 Mo`).
- **Rééquilibrage `C0` & lexique oral :**
  - Les hésitations françaises (`euh, ben, hein, ouais, bah, bof, hum`) sont déjà dans `words.tsv.gz` (`131 637` mots ; `hmm` à ajouter si utile). Rééquilibrer les n-grammes de `C0` (`~8,8 Mo` élagué) vers les transcriptions `YODAS` et mesurer le taux OOV sur les noms propres.

### 4.3 Bi-GRU Multifonction (`≤ 1 Mo` INT8) & ITN déterministe
- Modèle unique post-décodeur léger exploitant **mots + durées de pauses CTC `40 ms` + confidences** (entraîné sur corpus **100 % permissif `CC0 / PD / CC-BY`**, remplaçant le prototype Phase 2 qui incluait Wikipédia) :
  1. Désambiguïsation des **homophones français** (classes exactes 131k + simulateur de confusions générés hors-ligne par **`FrenchG2P v5.4`**)
  2. **Ponctuation** (`.`, `,`, `?`, `!`, `:`)
  3. **Majuscules & noms propres** (chaque tête livrée uniquement si elle bat le prototype `421 Ko` sur sa métrique dédiée et contrôle le taux de réécritures nuisibles)
  4. **Hotwords métier** injectés au faisceau et protégés contre la réécriture post-décodeur.
- **ITN numérique sans hallucination :** règles déterministes + **invariant aller-retour obligatoire** (`verbalise_fr_numbers(itn(x)) == x`, avec précaution sur les séquences téléphoniques ambiguës guidées par les pauses ou laissées en lettres).
- **Budget actifs strict `≤ 25 Mo` :** `14,07` (encodeur INT8) + `~8,8` (`C0` élagué) + `0,61` (lexique) + `0,26` (`context_ids`) + `~0,9` (Bi-GRU) + `0,02` (`beam_decoder.wasm`) ≈ **`24,66 Mo`**.

### 4.4 Protocole d'évaluation final & comparabilité Open ASR Leaderboard (`v1.21.0`) / AA-WER
- **Triage des bancs d'évaluation (règle stricte anti-bris de scellé) :**
  - **Dev libre (itérations Phase 4/5) :** banc gelé `972` clips, tous les shards dev VibraVox (`clean_dev_00..03` = `4 769` mots, `noisy_dev_00..01` = `1 461` mots), **`Mozilla CV Spontaneous FR v6.0`** (`0,76 h` validées / `2,63 h` brutes, `59` locuteurs, `CC0`) + son double dégradé par codecs, et micro-benchmark **Ponctuation / Majuscules / Nombres** extrait sans enregistrement depuis `FLEURS raw_transcription` & `VoxPopuli raw_text` (~`200` items relus à la main).
  - **One-shot final scellé (uniquement après gel complet Phase 5) :**
    - `feats/sealed_test_fr/` + **piste française officielle Open ASR Leaderboard `v1.21.0`** (`5` datasets à poids `20 %` chacun : `FLEURS test`, `MCV/CoVoST2 test`, `MLS test`, `BrunoHays/eslo-telephony-fr` [`1,59 h`, `CC BY-NC-SA`], `BrunoHays/accueil-ubs-fr` [`0,74 h`, `8 kHz`]) — *harnais validé avant gel uniquement sur `Whisper-tiny` et `Granite 5.0`, jamais sur `tiny-eco-fr` avant gel afin de ne pas ouvrir `FLEURS/MCV/MLS test` !*
    - Sonde accents **`OpenSLR 57`** (split locuteur-disjoint `~20 %` / `~42` locuteurs réservés en test, les `~80 %` autres locuteurs alimentant le train accents) + **`MediaSpeech FR`** (`10 h` médias, `EVAL_ONLY`), avec IC95 % par grappes (appel/locuteur).
  - **Stress-tests complémentaires (post-v1 / annexes papier) :** `linagora/SUMM-RE` (`~24 h` réunions humaines, `EVAL_ONLY`), `espnet/floras` (long-form FR après déduplication IDs YouTube contre YODAS train), grille propre/dégradé façon `URGENT24` et latence streaming *First Partial / First Final* façon `AA-WER Streaming`.
- **Triple scoring du même flux brut :** rapporter côte à côte (1) le **normaliseur FR officiel d'Open ASR Leaderboard** (`PR #276`, rappel : `−0,40 pp` sur Whisper-large-v3 rien qu'à la normalisation), (2) `fr-v1` et (3) `fr-v1+num`, avec moyennes **lecture** et **téléphonie** séparées en plus du score 5-datasets, et **diagnostic phonétique** (part acoustique vs part orthographique/homophones) en tableau central du rapport.
- **Comparatif externe équitable :** `Granite 5.0 470M` (plafond enseignant), `Whisper-tiny/base/small`, `tinyASR`, `Moonshine`, `Parakeet`, `Voxtral`, à taille, RAM incrémentale et `RTFx` 1-thread CPU/WASM mesurés sur la même machine.

---

## 5. Traçabilité des preuves & artefacts pour les tableaux/figures du papier

- Commits signés SSH sur `fr/sprint-0` : `6d6d9ee` (S2 200h), `655a60f` (Phase 1 WASM + nombres), `64062ae` (Phase 2 pile linguistique), `2f60390` (Phase 3 MVQ-KD + YODAS 460h + audit Codex).
- Rapports JSON reproductibles :
  - `reports/s22_ablations/s2_200h_6domains_fp16.json`, `fr_error_diag_s2_200h.json`, `s2_200h_{node,browser}_qa.json`
  - `reports/v2_phase3/p3_mvq_vs_u8_gate_final.json`, `yodas_460h_drive_audit.json`
  - `docs/ACTION_PLAN_V2.md`, `docs/suivi.csv`, `docs/DISK_INVENTORY.json`
