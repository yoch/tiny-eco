# Plan d’Action `tiny-eco-fr` v2 — Synthèse & Décisions Validées

*Date : 2026-12-30 · Branche : `fr/sprint-0` · Référence S2 gelée : `runs/s2_200h_final` (`9,95 M` params, BPE-256, 131k lexique + 10 Mo C0).*
*Issu du conseil d’architecture croisé (OpenAI Codex + Gemini Carbon High + Claude Code Opus 5.6 xhigh) et verrouillé avec OpenAI Codex sur les mesures complètes S2 200 h.*

---

## 1. Base empirique S2 `200 h` (qui motive chaque décision)

Mesures complètes 6 domaines ([s2_200h_6domains_fp16.json](../reports/s22_ablations/s2_200h_6domains_fp16.json), [bootstrap_s2_200h_6domains.json](../reports/s22_ablations/bootstrap_s2_200h_6domains.json), [fr_error_diag_s2_200h.json](../reports/s22_ablations/fr_error_diag_s2_200h.json), [s2_200h_3domains_int8.json](../reports/s22_ablations/s2_200h_3domains_int8.json), QA [Node](../reports/s22_ablations/s2_200h_node_qa.json) & [Chrome 159](../reports/s22_ablations/s2_200h_browser_qa.json) 100 % OK) :

| Domaine dev | `greedy_ctc` | `head2_c0` (FP16) | CER (`head2_c0`) | `Oracle@8` | `Oracle@32` *(60 clips)* | Homophones (`head2_c0`) | Part homophones ds `O@8` | RTFx 1t WASM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `vibravox_noisy_dev_00` | `24,75 %` | **`16,17 %`** | `6,09 %` | `12,16 %` | `9,20 %` | `5,87 pp` (`36,3 %`) | **`68,8 %`** | `65,4×` |
| `vibravox_clean_dev_00` | `23,39 %` | **`16,51 %`** | `5,80 %` | `12,89 %` | `10,71 %` | `4,94 pp` (`30,0 %`) | **`53,2 %`** | `67,9×` |
| `voxpopuli_dev_00` | `23,46 %` | **`17,09 %`** | `8,12 %` | `15,09 %` | `14,28 %` | `3,49 pp` (`20,4 %`) | **`43,0 %`** | `62,8×` |
| `mlsdev-dev` | `32,32 %` | **`23,53 %`** | `10,44 %` | `22,67 %` | `24,23 %` *(vs 25,26 %)* | `3,81 pp` (`16,2 %`) | **`29,3 %`** | `66,3×` |
| `cv_fr_dev-dev` | `35,40 %` | **`25,73 %`** | `11,07 %` | `20,09 %` | `10,35 %` | `5,27 pp` (`20,5 %`) | **`31,9 %`** | `63,0×` |
| `fleursval-dev` *(unseen)* | `36,65 %` | **`27,38 %`** | `11,50 %` | `26,29 %` | `21,05 %` | `5,59 pp` (`20,4 %`) | **`43,5 %`** | `65,2×` |
| **Macro 6 domaines** | **`29,33 %`** | **`21,07 %`** | **`8,84 %`** | — | — | **`4,83 pp`** | **`40,2 %`** *(micro)* | **`63–68×`** *(enc. `103–116×`)* |

- **Gain décodeur S2 :** `−8,29 pp` micro (`[7,81 ; 8,75]`, `p = 0,0`) = `−0,73 pp` (beam) + `−4,62 pp` (lexique 131k) + `−2,93 pp` (LM C0 10 Mo).
- **Preuve sur `Head(k=2)` :** même après `1 200` pas Stage 2a + `256` pas Stage 3, `head2_greedy` dégrade de `+1,30 pp` micro (`p = 0,0`).
- **Preuve `INT8` (`14,70 Mo` ONNX / `26,1 Mo` bundle total) :** `64,5–65,3×` RTFx bout-en-bout (`106–110×` encodeur), WER à parité sur les 3 domaines vérifiés.
- **Preuve machine M5 Pro :** `torch.mps.empty_cache()` + `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.72` a divisé par ~25 le temps par 200 pas (`38 min` en swap → **`1,4 min / 200 pas`**, soit `20k` pas en ~2,3 h).

---

## 2. Synthèse des décisions prises et justifications

| Axe | Décision retenue | Écarté / Reporté | Justification factuelle |
|---|---|---|---|
| **Timing du plan** | Clôturer S2 200 h avant de figer le plan | Décider sur extrapolations 45 h | Les vrais chiffres 200 h ont prouvé le gisement homophones (`4,83 pp`, `40–69 %` de `O@8`) et la régression de `head2_greedy` (`+1,30 pp`). |
| **Décodeur & Nombres (Ph. 1)** | Portage **WASM entier (`readContext` + trie + C0 + `f32x4`)** + **verbaliseur FR** (séries dev séparées avec/sans nombres) | Optimiser l’encodeur avant le décodeur | Encodeur à `103–116×` mais pipeline à `63–68×` : le décodeur JS absorbe ~40 % du CPU ; le verbaliseur rend FLEURS comparable à TinyASR et récupère des données. |
| **Pile linguistique (Ph. 2)** | **Beam 16 + Lexique 131k + C0 (5 vs 10 Mo) + Bi-GRU bidirectionnel homophones INT8 ≤ 0,5 Mo** (protège les termes métier) ; unique challenger tête = **`k=4` factorisée sans cache** | `k=6`, `Morpho-5g` (reporté), `C32` (déjà éliminé) | `4,83 pp` macro et `40,2–68,8 %` de l’`Oracle@8` sont des homophones FR ; le texte est gratuit ; la tête factorisée supprime les 48 MiB de cache latents. |
| **KD & Corpus 600 h (Ph. 3)** | **`MVQ-KD`** (`≤ 1,6 Mo/h`, ÷16 disque) + corpus commun audité **`600 h`** (`200 h` S2 + **`320 h` CV28 déjà extraits** + **`80 h` YODAS filtrées `CER ≤ 5 %`**) | `CR-CTC` (reporté : ×2 temps/pas), KD-seule non transcrite (reportée), `MLS/VP` (réservés Ph. 5) | `37,6 %` d’erreurs acoustiques + écart CV (`25,73 %`) / FLEURS (`27,38 %`) : maximiser la diversité supervisée à disque maîtrisé (`~0,86 Go` de codes MVQ pour 600 h). |
| **Architecture v2 (Ph. 4)** | **`U5` par défaut** (`160/224/320/224/160`, 14 blocs, attention locale 40 ms, `~13,3 M`) vs unique challenger **`Cisaille`** (`160/256/160`, 16 blocs) sur `600 h` (`20k × 2` graines → `60k`) ; `pw1/pw2 → Linear`, RoPE partagé, `RMSNorm` d’office ; test **CTC IPA `0 o`** au jalon 60k | `RepDWConv` (reporté), `Self-Cond` désactivé pendant le duel U5/Cisaille | `U5` réduit les MACs (`0,75–0,85×`) tout en augmentant la capacité ; `Cisaille` justifie un bras dédié grâce au rang exact `256` face à Granite PCA. |
| **Run final & Quantif (Ph. 5)** | **`1 400 h` supervisées** (`S2 + 320 h CV28 + 450 h YODAS + 230 h MLS + 200 h VP`), **`180k` pas** (jalons `60k/120k/180k`), **INT8 par canal** en priorité (`INT4 g64` FFN / QAT `18k` pas en secours), plafond **`65 Go`** sous `~/data` (`df > 15 %`) | `250k` pas & `Model Soup` (reportés après validation v2) | Budget réaliste sur M5 Pro (`36–48 h` machine) avec cible publication **`≤ 16,5 %` macro**, **`FLEURS ≤ 22 %`**, **`CV ≤ 21 %`**, **`≤ 20–25 Mo`**, **`< 75 MiB` RAM**, **`≥ 45–50×` RTFx**. |

---

## 3. Plan d’action détaillé en 5 phases (validé avec OpenAI Codex)

### Phase 1 — Figer le banc S2 et porter le décodeur (`2–3 jours`, `≤ 1 Go`)
- **Décision :** livrer le faisceau WASM sur IDs entiers (`trie` + `C0` + `f32x4` si tête active), garder le JS comme référence de parité, ajouter le verbaliseur FR commun données/éval (conserver les 972 clips historiques + série séparée avec nombres).
- **Livrables :** manifeste S2, tests FR nombres, mesures du pic mémoire incrémental (chargement + décodage, WASM + actifs) et profils Node/Chrome 1-thread sur clips de 5 / 15 / 30 s.
- **Porte Go :** QA `100 %`, top-1 strictement identiques sur les 972 clips, accélération **`≥ 2×`** du décodage à faisceau et C0 identiques.

### Phase 2 — Sélectionner la pile linguistique sur S2 gelé (`2–3 jours`, `≤ 4 Go`)
- **Décision :** base `faisceau CTC w=16 + lexique 131k + C0 + bi-GRU bidirectionnel INT8 ≤ 0,5 Mo` (sur classes d’homophones uniquement, termes métier protégés) + reranking des 8 candidats ; tester `C0 5 Mo` vs `10 Mo` ; unique challenger tête = `k=4` factorisée sans cache (`4k` pas sur encodeur gelé).
- **Livrables :** bi-GRU entraîné sur `100 M` de mots avec confusions simulées ; comparatif CTC nu vs Head2 vs `k=4` à pile identique ; mesure séparée reranking vs substitutions homophones.
- **Porte Go :** résolveur retenu si **`≥ 30 %` du gap `Oracle@8` micro récupéré** et **`≥ 0,75 pp` macro** d’homophones retirés (IC95 % excluant 0) ; `k=4` retenue seulement si **`≥ 0,30 pp` macro** supplémentaires (IC95 % favorable) ; `C0 5 Mo` retenu si borne haute perte **`≤ 0,30 pp` macro** et aucune régression **`> 0,50 pp`** par domaine ; pile finale **`≤ 21,07 %` macro**.

### Phase 3 — Valider `MVQ-KD` et constituer le corpus commun `600 h` (`2–4 jours`, `≤ 25 Go` incrémentaux)
- **Décision :** convertir Granite en `MVQ-KD`, puis constituer **`600 h`** auditées dans l’ordre `S2 200 h → CV28 320 h → YODAS 80 h` (filtrage langue, consensus professeurs `CER ≤ 5 %`, débit, déduplication audio/texte).
- **Livrables :** comparatif `2 × 20k` pas `PCA-u8` vs `MVQ` sur `d=160` (200 h) ; manifeste `600 h` (provenance, licences, exclusions).
- **Porte Go :** codes **`≤ 1,6 Mo/h`**, surcoût d’entraînement **`≤ 10 %`**, borne haute IC95 % perte **`≤ 0,30 pp` macro** (aucun domaine **`> 0,50 pp`**) ; sinon repli KD sélective PCA.

### Phase 4 — Départager `U5` et `Cisaille` à données et budget égaux (`3–5 jours`, `≤ 15 Go` suppl.)
- **Décision :** **`U5`** par défaut (`160/224/320/224/160`, 14 blocs, attention locale 40 ms) vs **`Cisaille`** (`160/256/160`, 16 blocs), avec `pw1/pw2 → Linear`, RoPE partagé, `RMSNorm`. Bench ORT-web d’abord, puis `d=160` vs `U5` vs `Cisaille` à `20k × 2` graines sur `600 h` (`40k` frames/batch), finaliste vs `d=160` à `60k` + test `2 × 10k` pas CTC auxiliaire IPA (supprimée à l’export).
- **Porte Go :** **`≤ 25 Mo` actifs**, **`< 75 MiB`** pic incrémental, **`≥ 45×` RTFx** partout ; `Cisaille` remplace `U5` si gain **`≥ 0,50 pp` macro** (IC95 % favorable, 2 graines) ; le gagnant à `60k` doit battre `d=160` de **`≥ 0,50 pp` macro** sans régression **`> 0,50 pp`** ; IPA activée si **`≥ 0,30 pp` macro** à taille exportée identique.

### Phase 5 — Entraîner et qualifier la v2 (`1–2 semaines`, plafond `65 Go` sous `~/data`)
- **Décision :** monter à **`1 400 h` supervisées dédupliquées** (`S2 200 h + 320 h CV28 + 450 h YODAS + 230 h MLS + 200 h VP`), **`180k` pas** (évals `60k / 120k / 180k`), quantification **INT8 par canal** (`INT4 g64` FFN / QAT `18k` pas en secours).
- **Porte Go publication :** **`WER ≤ 16,5 %` macro / `≤ 18 %` micro**, **`FLEURS ≤ 22 %`**, **`CV ≤ 21 %`**, perte quantif **`≤ 0,30 pp` macro**, QA Node + Chrome **`100 %`**, **`≤ 25 Mo`** actifs (cible `20 Mo`, plus publication transparente du runtime ORT Web `14,93 Mo`), **`< 75 MiB`** RAM, **`≥ 45×`** partout et **`≥ 50×`** médiane.

---

## 4. État d'avancement & révisions validées (mise à jour 31 déc. 2026)

*Les sections 1 à 3 ci-dessus constituent le plan pré-enregistré initial (30 déc. 2026). Le tableau ci-dessous consigne les jalons clos et les ajustements factuels décidés en cours d'exécution (voir [TECHNICAL_REPORT_NOTES.md](TECHNICAL_REPORT_NOTES.md) et [DATA_SOURCES_FR.md](DATA_SOURCES_FR.md) §9 pour le détail complet des preuves).*

| Phase | Statut (31 déc. 2026) | Commit | Résultats mesurés & décisions mises à jour |
|---|---|---|---|
| **Phase 1** *(WASM + nombres)* | **CLOS — GO** | `655a60f` | `js/beam_decoder.wasm` (`17 Ko`), parité `972/972`, accélération **`3,28×`** → `98–109×` RTFx ; verbaliseur `fr-v1+num`. |
| **Phase 2** *(Pile linguistique)* | **CLOS — GO** | `64062ae` | Pure-CTC WASM (`w=16`) + lexique 131k + `C0` (`10 Mo`) + Bi-GRU homophones INT8 (`421 Ko`) → **`19,90 %` macro** (`−1,40 pp`, `p = 0,0`), `98×` RTFx. `Head(k=2)`, `k=4` et `C32` éliminés. |
| **Phase 3** *(`MVQ-KD` + YODAS)* | **CLOS — GO** | `2f60390` | `MVQ-KD` **`1,44 Mo/h`** (`16×`), `−7,0 %` temps train, **`15,703 %` macro / `17,345 %` micro** OOF (pile complète sur `200 h` seulement !). **`460,03 h`** YODAS-Granary FR auditées (`1,175 %` CER moy., `0` fuite 8-gramme). |
| **Phase 4** *(Duel archi `600 h`)* | **Partie A CLOSE · Partie B `60k` EN COURS (L4)** | *en cours* | **`U5` (`23,24 %`) et `Cisaille` (`20,67 %`) falsifiés** face à `d=160` (`19,95 %`). **Gagnant 2 graines (`20k`) : `classic d=192 ff=3.5`** (`12,82 M`, **`18,40 % ± 0,03`** vs `d=160` `19,93 %`, **`−1,535 pp`**, `12/12` cellules gagnées !). **Export sans perte `Conv1d(1) → Linear`** (`diff 2e-6`) réduit `d=192` INT8 de `19,29 → 14,07 Mo`. **Ablation IPA `40 ms` (`0 o` à l'export) :** `FrenchG2P v5.4` (Apache-2.0, `tiny-voca`) atteint **`24,90 %` micro** sur `182 881` mots (`−0,91 pp` vs sans IPA, `−0,25 pp` vs règles `ipa_fr.py`). Duel `60k` en cours sur L4 (`p4_d192_ff35_60k_s42` avec `FrenchG2P v5.4` vs `p4_d160_60k_s42`). |
| **Phase 5** *(`1 400 h` + Bi-GRU multifonction + Release)* | **PLAN RÉVISÉ (prêt après Phase 4)** | *à venir* | Mix orienté oral réel (`460 h` YODAS consensus + `~150 h` YODAS rejetés en *KD-only* + `300 h` CV28 + `200 h` S2 + `~140 h` VoxPopuli nouvelles + `150 h` MLS + **`OpenSLR 57` split locuteur-disjoint `~18 h` train accents / `~4 h` eval**) ; calibration téléphonie `8 kHz` & chaîne navigateur (`G.711/Opus/Bluetooth/MP3`) d'abord en espace Mel ; **couture de logits `40 ms`** (`js/chunk.js`) ; **streaming 2 passes fenêtre dynamique** (`js/live.js`, ÷4 sur-calcul) ; **Bi-GRU multifonction `≤ 1 Mo` INT8** (homophones via `FrenchG2P v5.4` + ponctuation + majuscules/noms propres via pauses CTC `40 ms` + hotwords + ITN déterministe à invariant aller-retour, corpus 100 % permissif) ; `C0` élagué `~8,8 Mo` (`≤ 25 Mo` total) ; éval one-shot finale scellée + piste FR officielle Open ASR Leaderboard `v1.21.0` (`FLEURS`, `MCV`, `MLS`, `ESLO`, `Accueil UBS`). |
