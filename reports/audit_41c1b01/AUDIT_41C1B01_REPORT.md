# Audit externe `41c1b01` — Rapport Avant/Après & Porte Phase 5

*Date : 2026-12-31, mis à jour le 2027-01-01 (Lots B à E, section 2 bis ; reprise Phase 4, section 1) · Référence auditée : `41c1b01` (`fr/sprint-0`) · Correctifs isolés dans la branche/worktree dédiée `fr/audit-41c1b01`.*
*Pendant l'audit du 31/12, aucun run, checkpoint, manifeste, cache ou script Colab n'a été modifié. Le 01/01, `p4_d192_ff35_60k_s42` a été repris avec le code corrigé (section 1).*

> **Correction du 2027-01-01.** Les évaluateurs JS de cet audit retrouvaient les clips par `id`. Or les ids FLEURS sont des ids de *phrase* (200 clips, 107 ids) : **129 clips FLEURS sur 200 étaient évalués sur l'enregistrement d'un autre locuteur**. Le balayage `C0`, la perte INT8 et l'étude de phase publiés le 31/12 étaient donc faux ; ils sont recalculés ci-dessous. Les évaluations Python (Phase 2/3, point 3, `MBR@8`) ne sont pas touchées.

## À l'attention de l'auditeur externe

**Objet :** les correctifs et mesures faits après l'audit de `41c1b01`. Rien n'est fusionné dans `fr/sprint-0` : la branche attend votre revue. Différences complètes : [`41c1b01...fr/audit-41c1b01`](https://github.com/yoch/tiny-eco/compare/41c1b01...fr/audit-41c1b01).

| Commit | Contenu | Où le lire ici |
|---|---|---|
| `0094792` | Reprise, garde LR, masques KD-only, collisions N-best, worker pure-CTC, logits gelés | Section 2 |
| `9ae0a05` | Lot A : empreintes de reprise, `batches_consumed`, anciens checkpoints, silence annoté | Section 2, points 2 et 5 |
| `2c97e29` | Lots B à E : identité des clips FLEURS, `C0` 8,8 Mo, Bi-GRU WASM, étude de phase | Section 2 bis |
| `b035f74` | Lexique lexical livré avec le Bi-GRU et déclaré par `export.py` | Section 2 bis, Lot B |
| `5045dba` | Scripts de reprise Colab, test du chargeur, mise à jour de ce rapport | Section 1 |
| `53006f3` | Lot G : identité stricte des clips, bootstrap stratifié, reprise et masques, lanceur Colab | Section 2 ter |
| `fc869db` | Parité et mémoire navigateur, réglage du décodage, audits des données | Sections 2 ter et 2 quater |
| suivant | Même réglage rejoué sur le d192 au pas 36 000, perte INT8 et vitesse FP16 | Section 2 quater, fin |

**Verdicts**

| Sujet | Verdict |
|---|---|
| Lot A, reprise exacte et masques | PASS, puis utilisé pour la reprise réelle du 01/01 |
| Lot B, écart Python / JS | Expliqué : `3 945` erreurs des deux côtés à lexique égal |
| Lot B, portes Phase 2 rejouées sur Phase 3 | **Non atteintes, devenues diagnostiques** : Oracle@8 `163 / 581 = 28,055 %` (cible `30 %`) ; homophones `0,598 / 3,967 = 15,07 %` éliminés (cible relative `15,53 %`) |
| Lot C, `C0` | `8,8 Mo` PASS, `7,0 Mo` FAIL |
| Lot D, Bi-GRU WASM | `×14,8`, `0 / 972` texte différent |
| Lot E, décalage initial | Aucun effet systématique **démontré** sur le WER de la chaîne complète (ce n'est pas une preuve d'équivalence) ; conclusion « modulo 40 ms » retirée |
| Lot G, corrections avant fusion | Fait, section 2 ter |
| Réglage du décodage | `−1,15 pp` macro et `−1,04 pp` micro sans octet de plus (modèle Phase 3), section 2 quater ; `−0,91` et `−0,88 pp` sur le d192 au pas 36 000, à refaire au pas 60 000 |
| Lot F, clôture Phase 4 | **En cours** (deux runs `60k`) ; Phase 5 en HOLD |

**Décisions actées depuis (01/01/2027)**
1. Les deux portes Phase 2 sont des indicateurs diagnostiques. Le gain hors pli de la pile linguistique (`−1,161 pp` macro, `−0,603 pp` micro) justifie son maintien.
2. La reprise au pas 24 000 est acceptée, sans redémarrage ; ses limites sont décrites section 1.
3. Priorité à la qualité de reconnaissance, puis à la vitesse. `25 Mo`, `75 MiB`, `50×` et `0,50 pp` sont des repères ; un modèle plus lourd est acceptable s'il est nettement meilleur.

**Rejouer les tests** (vérifié sur un clone neuf, avec des dépendances déjà installées) :
```sh
npm install
python3 -m venv .venv && .venv/bin/pip install -e ".[train,check]"
npm run check:fr
for t in tests/test_*.py; do PYTHONPATH=src:tests .venv/bin/python -m unittest tests.$(basename "$t" .py); done
```
Sans les modèles locaux, 2 tests JS sur 29 et 2 tests Python sont ignorés ; les autres passent.

**Non publié :** modèles, tables `C0`, corpus et sorties par clip (`*.jsonl`, exclus par `.gitignore`). Les évaluateurs reçoivent désormais tous leurs fichiers par options (aucun chemin en dur). Les résultats agrégés sont dans les JSON de ce dossier.

---

## 1. État immédiat des risques pour les runs Phase 4 actifs (Colab L4)

### Reprise du 2027-01-01
- La L4 s'était déconnectée vers le pas `26 800` ; le dernier checkpoint sauvegardé est celui du pas `24 000` (`17,21 %` macro greedy). Les ~`2 800` pas suivants sont recalculés.
- `p4_d192_ff35_60k_s42` a repris sur une L4 avec `train_encoder.py` de `b035f74` (SHA-256 vérifié), mêmes hyperparamètres et `--steps 60000`. Journal : `resumed at step 24000 of 60000 (skip_batches=24000, updates_applied=24000)`. `p4_d160_60k_s42` suivra automatiquement.
- Contrôles passés avant l'entraînement : `62` shards, `354 772` clips, `599,26 h`, bornes de chaque clip, SHA-256 du cache IPA, tous identiques au run d'origine.
- **Limites :** l'ancien checkpoint ne contient ni empreintes ni état aléatoire (avertissements émis). L'ordre des lots est exact, pas les tirages d'augmentation ; ce run n'est donc pas reproductible bit à bit comme un run continu. Le compteur `minutes` du journal repart de zéro à la reprise.
- `model.py` : la version Colab (`5c012b07…`) a été reconstituée à l'identique ; elle ne diffère de celle du dépôt que par une ligne de commentaire.
- Scripts exécutés : `scripts/colab/p4_prepare.py` (chargement parallèle depuis Drive, `293 s` contre `946 s`) et `scripts/colab/run_p4_part_b.py` (identique à l'ancien lanceur, sans suppression de checkpoint et avec conservation du journal). Une copie intacte du checkpoint `24 000` est gardée.

*Le relevé ci-dessous date du 31/12, avant la déconnexion.*

### Relevé exact de provenance (lecture seule sur Colab L4)
- **Code Colab vs `41c1b01` :**
  - `train/train_encoder.py` : `97ab66b3e661b90dc7e8b4175cd4e0ff77a1c713f097a5785a34ebf1fd64d923` — **identique bit-à-bit à `41c1b01`**.
  - `src/tiny_eco/ipa_fr.py` : `253501dc061a0f3eee616e59e8fdc21336146ecf30060a217134c8d951fffde9` — **identique bit-à-bit à `41c1b01`**.
  - `src/tiny_eco/model.py` : `5c012b07e961a726e73da015d4fe2f9fd47187d6bd41e0a6db671428ed102bc9` (Colab patché) vs `48ebbb65...` (`41c1b01`, une ligne de commentaire d'écart ; même tête `ipa_head`).
  - `/content/run_p4_part_b.py` : `2f75a502ae70f5d08f61893f290d21c229c4c2db6a55a61f068ced16594c9afe`.
  - Tokenizer : `bpe256-8e290e8c.model` (`8e290e8c7436bc41...`).
  - Cache IPA v5.4 : `ipa_v54_cache.pt` (`53d376a38f022f41...`, `vocab=39`, `352 849` entrées).
- **Bras #1 actif (`p4_d192_ff35_60k_s42`) :**
  - `PID=212081`, `--arch classic --d 192 --layers 16 --factor 4 --squeeze 4 12 --kernel 15 --inter 12 --ff-mult 3.5 --batch-frames 80000 --ordered-batches --muon --lr 0.0025 --warmup 1500 --steps 60000 --seed 42 --kd 1.0 --kd-format mvq --kd-layers 8 16 --kd-taps 7 11 --mask-teacher-padding --ipa-weight 0.15 --ipa-cache /content/feats/v2_600h/ipa_v54_cache.pt`.
  - **`resumes = 0`**, **`nonfinite = 0`**, `evals` enregistrés (`4k=34.23%`, `8k=25.48%`, `12k=21.96%`, `16k=19.80%`, **`20k=18.27%`** macro greedy, LR encore à `1.94e-3`).
  - **Couverture IPA réelle mesurée après `sp.decode(sp.encode(text))` + filtre trames `40 ms` (lecture seule sur tous les `354 772` clips uniques / `463 261` pondérés de `v2_600h`) :**
    - `raw_hit = 100.000%` · **`sp.decode_hit = 100.000%`** · **`frame_ok = 99.995%` uniques (`99.993%` pondérés)** · `empty_ipa = 0` (`--hard-cuts` et `--join-clips` sont désactivés en Phase 4).
- **Bras #2 en file (`p4_d160_60k_s42`) :**
  - `--arch classic --d 160 --layers 16 --factor 4 --squeeze 4 12 --kernel 15 --inter 12 --ff-mult 4.0 --steps 60000 --seed 42 --kd 1.0 --kd-format mvq --ipa-weight 0.0`.
- **Verdict risques actifs :**
  - **Risque d'intégrité immédiat = NUL** tant qu'aucune reprise (`--resume`) ne survient (`resumes=0`).
  - **Risque si déconnexion Colab + auto-reprise sur l'ancien script Colab :** le flux `--ordered-batches` repartirait au lot 0 (sans saut de LR car `--steps 60000` est inchangé). Aucun run Phase 4 terminé jusqu'ici n'a subi de reprise.
  - **Risque méthodologique :** comme le bras `d=192` utilise `--ipa-weight 0.15` (`FrenchG2P v5.4`) et le bras `d=160` utilise `--ipa-weight 0.0`, le duel `60k` doit être présenté explicitement comme une **comparaison de systèmes** (`d=192 ff=3.5 + IPA v5.4` vs `d=160 baseline`), l'ablation d'architecture pure (`ipa=0`) ayant déjà été démontrée sur `20k × 2 graines` (`−1,535 pp`, `12/12` cellules).

---

## 2. Correctifs isolés (`fr/audit-41c1b01`) — Avant / Après & Tests

### Point 2 & Point 5 — `train/train_encoder.py` (reprise exacte, garde LR, 4 masques KD-only & télémétrie IPA)
- **Avant (`41c1b01`) :**
  - `train_stream(..., order_seed=...)` était créé avant `--resume` et repartait du lot 0 sans restaurer les RNG (`random`, `numpy`, `torch`, `cuda`).
  - Étendre `--steps` de `60k` à `180k` via `--resume` multipliait silencieusement le LR par **`38,1×`** (`5.0e-5 → 1.91e-3`).
  - Les pertes CTC finale et CTC intermédiaire ne masquaient pas les clips non transcrits (`text == ""`), rendant impossible un mix KD-only propre.
- **Après (`fr/audit-41c1b01`) :**
  - `train_stream(..., skip_batches=step)` saute exactement `step` lots sur l'itérateur déterministe **avant** remplissage du `prefetch`, avec sauvegarde/restauration complète des états RNG avant `evaluate()`.
  - `--resume` refuse par défaut tout changement de `--train`, `--batch-frames`, `--ordered-batches` ou `--steps` (avec calcul explicite du ratio de saut LR et renvoi vers `--init-from` pour tout *warm-start* sur nouveau corpus/calendrier).
  - **4 masques par échantillon strictement indépendants** (`final_ctc_mask_1`, `inter_ctc_mask_1`, `ipa_mask_1`, `kd_valid`) + compteurs `loss_coverage` dans `results.json` et logs dev (`ipa_hit_pct`, `ipa_kept_pct`).
- **Preuve par test (`tests/test_audit_train_resume_and_masks.py`) :**
  - **`400` pas continus vs `173 + 227` avec `prefetch=12`, `--loader-threads 2`, `--ordered-batches`, `--muon`, `--augment`, `--edges 0.3`, `--inter 3`, `--kd 1.0`, `--ipa-weight 0.15` :** **PASS** (`max_model_diff < 1e-5`, `max_ema_diff < 1e-5`, `running`, `kd_running` et `loss_cov` identiques).
  - Refus `--resume` avec `--steps 1200` (`Refusing to stretch --steps`) et changement de `--train` : **PASS**.
  - Warm-start propre via `--init-from` sur nouveau corpus : **PASS**.
  - Lot mixte (transcrits + non transcrits KD-only) & lot 100 % non transcrit (0 CTC, 0 inter-CTC, 0 IPA, 100 % KD) : **PASS** (`nonfinite_skipped = 0`).

### Point 3 — `scripts/eval_p2_homophone_stack.py` (collisions rang ≥ 2 & CV hors pli conjoint)
- **Avant (`41c1b01`) :**
  - `final_text` inséré en premier avec `top_beam_score`, écrasant le score réel de tout candidat de rang ≥ 2 identique à `final_text`.
  - Réglage séquentiel en 2 passes (légère fuite inter-plis entre stage 1 et `tau`).
- **Mesure exacte des collisions & recalcul Avant/Après sur Phase 3 gelé (`972` clips, originaux intacts dans `reports/v2_phase3/`) :**

| Modèle (`972` clips) | Collisions rang ≥ 2 *(Δ score moy./max)* | Métrique | Avant (`v1`) | Après (`v2`, brut + OOF conjoint) | Écart |
|---|---|---|---|---|---|
| **`p3_mvq_20k`** | **`56 / 972`** (`+1,325` / `+3,971`) | `nbest8_beam_rerank_oof` macro / micro | `15,964 %` / `17,580 %` | `16,038 %` / `17,611 %` | `+0,074` / `+0,031 pp` |
| | | **`full_stack_oof` macro / micro** | `15,703 %` / `17,345 %` | **`15,735 %` / `17,310 %`** | `+0,032` / **`−0,035 pp`** |
| | | Récupération `Oracle@8` micro *(porte ≥ 30 %)* | `33,41 %` | **`32,19 %`** *(PASS)* | `−1,22 pp` |
| **`p3_u8_20k`** | **`58 / 972`** (`+1,297` / `+4,619`) | `nbest8_beam_rerank_oof` macro / micro | `15,985 %` / `17,611 %` | `16,086 %` / `17,659 %` | `+0,101` / `+0,048 pp` |
| | | **`full_stack_oof` macro / micro** | `15,726 %` / `17,445 %` | **`15,762 %` / `17,406 %`** | `+0,036` / **`−0,039 pp`** |
| | | Récupération `Oracle@8` micro *(porte ≥ 30 %)* | `34,86 %` | **`32,93 %`** *(PASS)* | `−1,93 pp` |

- **Conclusion Point 3 :** l'anomalie était bien réelle (`~5,8–6,0 %` des clips), son impact net est faible (`+0,03 pp` macro, `−0,04 pp` micro) et **toutes les portes Phase 2/3 restent validées avec ce découpage** *(ce n'est plus vrai pour Oracle@8 avec les clusters canoniques, voir Lot B)* (`MVQ-KD` bat toujours `PCA-u8` : `15,735 %` vs `15,762 %` macro et `17,310 %` vs `17,406 %` micro).

### Point 4 — Vrai produit pure-CTC INT8 (`worker.js`, `eco.js`, `live.js`, `tiny-eco.mjs`, `homophone_bigru.mjs`, `fetch_assets.sh`)
- **Bugs corrigés :**
  1. `web/public/worker.js` lisait `card.head.file` sans garde (crash immédiat sur carte pure-CTC), ignorait `int8`, conditionnait `beam_decoder.wasm` à `head_projection_*.wasm` avec `useHead: true` figé, et ne chargeait pas `HomophoneBiGRU`.
  2. `js/eco.js` (`frames()`) exigeait `!!rows`, `js/live.js` (`HeadWords`) appelait `rows.slice(...)` sur `null`, et `js/tiny-eco.mjs` (`captions()`) passait `head: hasHead` → **repli silencieux vers CTC greedy en live pure-CTC !**
  3. `web/fetch_assets.sh` omettait `beam_decoder.mjs`, `beam_decoder.wasm`, `homophone_bigru.mjs`, `int8` et `homophone_bigru.file`.
  4. Refus explicite de tout repli silencieux vers greedy sur une carte standard pure-CTC sans `beam_decoder.wasm`.
- **Qualification réelle complète sur bundle exporté `--ctc-only --int8` (`p3_mvq_20k`, `11,06 Mo` INT8 + `10,0 Mo` C0 + `0,58 Mo` lexique + `0,43 Mo` Bi-GRU = `22,06 Mo` actifs) :**
  - **Chrome 159 headless (Web Worker réel, 1-thread WASM, `0` requête externe, `0` erreur console) :** `graph="int8"`, `pureCtc=true`, `wasmBeamActive=true`, `fallbackCalls=0`, `bigruActive=true`, `loadMs=775 ms`, `usedJSHeapSize=6,97 Mo`, `RTFx = 50,8× – 79,8×` (fichier), `2/2` sessions live PASS (`p95PassMs = 81 ms`).
  - **Parité exacte Node ↔ Chrome 159 :** **4/4** sorties fichier bit-à-bit identiques + **parité exacte live** (`wasmCalls=26`, `fallbackCalls=0`), refus de repli silencieux vérifié (`refusedSilentFallback=true`).
  - **Trouvaille débit chaîne complète (`972` clips = `8 708,5 s`, 1-thread WASM) :** encodeur INT8 `81,25 s` (`107,2×`), faisceau WASM `5,76 s` (`100,1×` combiné), **Bi-GRU JS pur `38,44 s`** → ramène la chaîne complète à **`69,4×`** (`30 %` du temps total dans le Bi-GRU JS pur → piste d'accélération WASM/pruning évidente pour `d=192` en Phase 5 !).

### Point 6 — Expériences sur logits gelés (`0` GPU)
1. **`MBR@8` OOF (sur `p3_mvq_20k` & `p3_u8_20k`, `972` clips) :**
   - `p3_mvq_20k` : `beam_top1 17,288 %` → `mbr8_oof 17,311 %` (`+0,023 pp` macro, `+0,004 pp` micro).
   - `p3_u8_20k` : `beam_top1 17,171 %` → `mbr8_oof 17,166 %` (`−0,005 pp` macro, `−0,004 pp` micro).
   - **Verdict :** neutre/négatif (`~0,00 pp`), nettement dominé par le reranking + passage homophones Bi-GRU (`−1,13 pp`).
2. **Balayage `C0` sur logits INT8 gelés (972 clips, chiffres corrigés) :**

| Table `C0` | `beam + C0` macro / micro | **Chaîne complète INT8 + Bi-GRU** macro / micro | Erreurs |
|---|---:|---:|---:|
| `10,0 Mo` | `16,915 %` / `18,057 %` | `15,893 %` / `17,419 %` | `3 987` |
| **`8,8 Mo`** | `16,882 %` / `18,048 %` | **`15,877 %` / `17,445 %`** | `3 993` |
| `7,0 Mo` | `16,919 %` / `18,087 %` | `16,018 %` / `17,546 %` | `4 016` |
| `5,0 Mo` | `16,933 %` / `18,109 %` | `16,018 %` / `17,567 %` | `4 021` |

3. **Sensibilité de phase :** la conclusion du 31/12 (« sensibilité périodique modulo 40 ms » due à `augment.edges()`) est **retirée** ; voir Lot E. `frozen_phase_40_80ms.json` ne contient que des WER nuls et ne doit pas être utilisé.

---

## 2 bis. Lots B à E

### Lot B — Réconciliation des mesures (972 clips, 22 889 mots, poids gelés `0,0 / 0,5 / 0,3 / 2,5`)

| Chaîne | Lexique du Bi-GRU | Macro / micro | Erreurs |
|---|---|---:|---:|
| FP16 Python, poids calibrés hors pli (clusters canoniques) | lexical | `15,705 %` / `17,414 %` | `3 986` |
| FP16 Python, poids gelés | lexical | `15,589 %` / `17,235 %` | `3 945` |
| FP16 JS complet | lexical | `15,589 %` / `17,235 %` | `3 945` |
| FP16 JS complet | acoustique (`words.tsv.gz`, avant correction) | `15,794 %` / `17,393 %` | `3 981` |
| INT8 JS complet | acoustique (avant correction) | `15,893 %` / `17,419 %` | `3 987` |
| INT8 JS complet | lexical | `15,698 %` / `17,323 %` | `3 965` |

- **Plus aucun écart inexpliqué :** Python et JS donnent le même total d'erreurs à lexique égal. Les poids gelés ont été choisis sur ces mêmes clips : le chiffre non biaisé reste le hors pli (`15,705 %`).
- **Perte INT8 : `+0,099 pp` macro** (IC95 `−0,066 ; +0,276`) avec le lexique lexical **complet**. Avec le lexique livré (≥ 25 occurrences) : `+0,075 pp` (`−0,080 ; +0,244`), section 2 ter. L'ancien `+0,219 / +0,245 pp` est caduc : il reposait sur les mauvais enregistrements FLEURS.
- **Oracle@8 (diagnostic) :** avec les clusters canoniques, la récupération micro est de **`28,05 %`** en FP16 et `28,66 %` en INT8, sous le seuil de `30 %` (`32,19 %` avant regroupement).
- **Homophones (diagnostic, ancienne cible `≥ 0,75 pp`) :** `0,598 pp` retirés en FP16, l'acoustique MVQ-KD ayant déjà réduit les homophones de `4,83` à `3,97 pp`.

**Bug produit : le Bi-GRU lexical reçoit la liste acoustique.** `words.tsv.gz` sépare `c'` et `est` ; `c'est`, `d'un`, `qu'il`, `l'a` n'y ont aucun compte, sont notés hors vocabulaire et sortent des classes d'homophones. Corrections mesurées en INT8 (macro / micro) :

| Lexique fourni au Bi-GRU | Poids ajouté | `C0 10 Mo` | `C0 8,8 Mo` |
|---|---:|---:|---:|
| `words.tsv.gz` (avant correction) | 0 | `15,893` / `17,419` | `15,877` / `17,445` |
| Lexical complet | `1 496 Ko` | `15,698` / `17,323` | `15,704` / `17,362` |
| **Lexical, ≥ 25 occurrences (retenu)** | **`196 Ko`** | **`15,675` / `17,310`** | **`15,671` / `17,345`** |
| `words.tsv.gz` + formes élidées, ≥ 5 occurrences | `44 Ko` | `15,769` / `17,305` | `15,766` / `17,331` |

Gain du lexique lexical complet : `−0,196 pp` macro (IC95 `−0,347 ; −0,067`).

**Correction appliquée le 2027-01-01 (liste « ≥ 25 occurrences », 39 262 mots) :**
1. La carte déclare `homophone_bigru.lexicon` (fichier, taille, SHA-256, nombre de mots). `js/tiny-eco.mjs` et `web/public/worker.js` le chargent par le même utilitaire (`openCardBigru`). Un Bi-GRU déclaré **sans** ce lexique est refusé : aucun repli silencieux sur `words.tsv.gz`.
2. `train/export.py --bigru … --bigru-lexicon …` écrit le bloc complet, poids gelés compris (`0,0 / 0,5 / 0,3 / 2,5`), et refuse une liste acoustique. Auparavant il n'écrivait rien : un bundle exporté n'activait pas le Bi-GRU. `--reader-from` transporte aussi les deux fichiers.
3. **Vérifié sur un bundle entièrement exporté par `export.py`** (`p3_mvq_20k` INT8, `C0 8,8 Mo`, `21,32 Mo` d'actifs) : `3 970` erreurs sur 972 clips, soit `15,671 %` / `17,345 %` (`3 962` avec `C0 10 Mo`) ; Chrome 159 `84–89×`, `0` requête externe, 4/4 sorties identiques à Node (`browser_qa_bigru_lexicon.json`).
4. Budget estimé pour `d=192` INT8 + `C0 8,8 Mo` : environ `24,3 Mo` sur `25`.
5. **Reste à faire avant publication :** la liste vient du même corpus que le Bi-GRU prototype (Wikipédia CC-BY-SA compris) ; la régénérer avec le corpus permissif prévu en Phase 5.
6. L'annexe `context_ids` fournie avec la table `8,8 Mo` portait l'empreinte d'un autre `words.tsv.gz` ; reconstruite, son contenu est identique octet pour octet.

### Lot C — Qualification de `C0` (bootstrap groupé, 366 clusters, `B = 2000`)

| Comparé à `10,0 Mo` | Δ macro (IC95) | Δ micro (IC95) | Pire domaine | Mots perdus / gagnés | dont < 200 occurrences | Porte |
|---|---|---|---|---:|---:|---|
| **`8,8 Mo`** | `−0,016` (`−0,093 ; +0,041`) | `+0,026` (`−0,041 ; +0,082`) | FLEURS `+0,109` | `25 / 27` | `1 / 5` | **PASS** |
| `7,0 Mo` | `+0,125` (`+0,015 ; +0,248`) | `+0,127` (`+0,054 ; +0,232`) | FLEURS `+0,283` | `53 / 40` | `11 / 7` | **FAIL** |

- Porte : borne haute IC95 macro `≤ 0,20 pp` et aucun domaine `> 0,50 pp`. Bornes hautes `+0,038` et `+0,229 pp` avec `words.tsv.gz` + formes élidées ; `+0,049` et `+0,206 pp` avec le lexique livré (section 2 ter).
- Noms propres (relevés à la main, références sans majuscules) : `8,8 Mo` perd `galapagos` ; `7,0 Mo` perd `galapagos` et `dolez`. WER des mots rares : `73,8 %` (`10 Mo`), `74,2 %` (`8,8` et `7,0 Mo`), soit une erreur d'écart sur 260 mots.
- Recalibrer les poids par table n'apporte rien : hors pli `15,748 / 15,727 / 15,915 %` contre `15,698 / 15,704 / 15,813 %` en poids gelés (`10 / 8,8 / 7 Mo`, lexique lexical). **Garder les poids gelés.**
- Limite : MLS dev n'a que 3 locuteurs, son intervalle par domaine n'est pas fiable.

### Lot D — Bi-GRU (972 clips, temps de la passe Bi-GRU seule)

| Version | Temps | Gain | Textes différents |
|---|---:|---:|---:|
| Avant | `38 097 ms` | `×1` | — |
| D1 (JS, caches et matrice d'ancres) | `18 937 ms` | `×2,0` | `0` |
| D1 + D2 (tries préfixes / suffixes) | `11 575 ms` | `×3,3` | `0` |
| **D1 + D2 + D3 (WASM SIMD)** | **`2 569 ms`** | **`×14,8`** | **`0`** |
| Idem, 4 candidats au lieu de 8 | `1 643 ms` | `×23,2` | `104` |

- Chaîne complète INT8 depuis Mel : **`99,4×`** temps réel en 1 thread (`69,4×` avant). Garder 8 candidats.
- Chrome 159 réel : `bigruWasmActive = true`, `82–88×` PCM vers texte, `0` requête externe, `0` erreur console ; **4/4 sorties identiques à Node**.

### Lot E — Décalage initial `0..150 ms`
Protocole : 16 décalages, FP16 et INT8, greedy et chaîne complète, silence numérique et fond acoustique, sur 180 clips stratifiés ; puis extension à 286 **nouveaux** clips (fond acoustique) ; 63 WAV (3 réels, 60 synthétiques) pour comparer onde et Mel. Intervalles groupés, corrigés pour les 15 décalages.

- **Aucun effet systématique démontré sur le WER de la chaîne complète** (ce qui ne prouve pas une équivalence statistique). Sur les 466 clips, aucun décalage n'est significatif ; la chaîne complète INT8 varie de `−0,27` à `+0,31 pp`, moyenne `−0,02 pp`.
- **Le signal des 180 premiers clips ne s'est pas confirmé :** en greedy INT8, `30` et `110 ms` y coûtaient `+1,56` et `+1,60 pp` (significatif) ; sur les 286 nouveaux clips, `+0,32` et `+0,24 pp` (non significatif).
- **La phase change les sorties, pas leur qualité :** en chaîne complète INT8, `2,5 %` des mots changent à `80 ms` (pas interne du modèle), `7 %` à `40 ms`, `8 à 11 %` ailleurs, avec autant de mots corrigés (`3 500`) que dégradés (`3 393`).
- **Greedy :** tout décalage hors multiple de `80 ms` coûte environ `+0,5 pp` en moyenne, tendance non significative décalage par décalage ; la chaîne complète l'absorbe.
- **INT8 contre FP16 :** pas de sensibilité propre à INT8 (`−0,04 pp` en chaîne complète). **Silence contre fond :** `≤ 0,07 pp`. **Onde contre Mel :** seules les 2 trames de jonction diffèrent.
- **Bords :** aucun excès d'erreurs sur les 2 premiers ou 2 derniers mots.
- **Décision :** ne pas modifier `step=8` dans `augment.edges()` et ne pas ajouter de gigue temporelle sur la base de cette étude.
- **Erratum :** une version précédente disait `augment.edges()` inactif en Phase 4 (`--edges 0.0`). C'est faux : les deux bras tournent avec `--edges 0.3`. La décision ne change pas.
- Limite : 3 WAV réels seulement ; le bras onde valide l'équivalence Mel, pas un WER.

---

## 2 ter. Lot G — corrections avant fusion

| Point | Ce qui change | Preuve |
|---|---|---|
| **G1** Identité des clips | Identité = (partition, `row_offset`), conservée dans tous les JSONL. Offset absent pour un id partagé, dupliqué, hors limites ou contradictoire : refus. Mêmes règles en Python (`scripts/eval_common.py`) et JS (`scripts/audit_common.mjs`) | `test_eval_common.py`, `audit_common.test.mjs` |
| **G2** Reprise et masques | `--join-clips` ne colle que des clips de même nature (transcrits ou KD-only) ; empreintes étendues aux options, au cache IPA et au bruit ; arrêt propre si tous les lots sont vides ; état de `hard_cuts` et RNG sauvegardés | `test_train_guards.py`, `test_audit_train_resume_and_masks.py` |
| **G3** Vrai produit | Mesures refaites avec le lexique livré (tableau ci-dessous) ; Python = JS clip par clip, `972 / 972` sur 4 configurations | `lot_g_product_metrics.json` |
| **G4** Bootstrap | Stratifié par domaine ; VibraVox clean et noisy tirés par locuteur commun. Les anciens intervalles sont conservés à côté | `test_eval_common.py` |
| **G5** Navigateur | Parité fichier et streaming, mémoire réelle, budget en octets, Bi-GRU synthétique pour tester le WASM sans poids privés | `lot_g_parity_node_chrome.json`, `lot_g_memory_chrome.json`, `homophone_bigru_wasm.test.mjs` |
| **G6** Colab | Le lanceur sauvegarde le dernier `ckpt.pt`, vérifie les empreintes et écrit `results.json` en dernier ; reprise testée sur disque neuf | `test_colab_launcher.py` |

Le lanceur corrigé (G6) **n'est pas** celui qui tourne sur la L4 : les runs Phase 4 gardent la version de `5045dba`, et le dernier `ckpt.pt` sera copié à la main.

**G3, configuration livrée (972 clips, 22 889 mots, 10 000 tirages stratifiés)**

| Comparaison | Macro | Δ macro (IC95) | Δ micro (IC95) | Erreurs |
|---|---|---|---|---|
| FP16 → INT8 (`C0 10 Mo`) | `15,600 → 15,675` | `+0,075` (`−0,080 ; +0,244`) | `+0,044` (`−0,088 ; +0,150`) | `3 952 → 3 962` |
| `C0` 10 → 8,8 Mo (INT8) | `15,675 → 15,671` | `−0,004` (`−0,060 ; +0,049`) | `+0,035` (`−0,017 ; +0,091`) | `3 962 → 3 970` |
| `C0` 10 → 7 Mo (INT8) | `15,675 → 15,798` | `+0,123` (`+0,040 ; +0,206`) | `+0,162` (`+0,095 ; +0,236`) | `3 962 → 3 999` |

MLS n'a que 3 locuteurs dans ces 972 clips : son intervalle par domaine ne vaut rien seul.

**G5, parité Node / Chrome 159** (bundle `p3_mvq_20k` INT8, 64 enregistrements, 442 s, silence compris)

| Mode | Chaîne | Différences |
|---|---|---:|
| Fichier | encodeur + faisceau + `C0` + N-best 8 + Bi-GRU | **`0 / 64`** |
| Streaming (blocs de 100 ms, passe tous les 400 ms) | encodeur + faisceau + `C0`, **sans Bi-GRU** | **`0 / 64`** |

Aucun repli silencieux, aucune requête externe, aucune erreur console. Les 60 enregistrements synthétiques servent à la parité, pas à mesurer un WER.

**G5, mémoire réelle dans Chrome.** Les chiffres fondés sur `usedJSHeapSize` (`6,97 Mo`) ne comptaient presque rien.

| | d160 (`p3_mvq_20k`) | d192 (poids aléatoires, même format) |
|---|---:|---:|
| Mémoire WASM d'ONNX Runtime | `52 MiB` | `58 MiB` |
| Mémoire WASM du faisceau / du Bi-GRU | `34 / 2,7 MiB` | `34 / 2,7 MiB` |
| **Total alloué par le produit** (WASM + tas JS + tampons) | **`123 MiB`** | **`131 MiB`** |
| Pic supplémentaire du processus entier (empreinte macOS) | `377 MiB` | `398 MiB` |

Le repère de `75 MiB` n'est donc atteint ni par l'un ni par l'autre, et ne l'a jamais été (`421 MiB` mesurés sous Node en Phase 1). Le processus compte aussi le code compilé d'ONNX Runtime et les tampons de téléchargement.

**G5, budget exact en octets**

| | d160 | d192 |
|---|---:|---:|
| Encodeur INT8 | `11 055 657` | `14 067 514` |
| `C0 8,8 Mo` + annexe | `9 063 238` | `9 063 238` |
| Lexique du décodeur | `577 520` | `577 520` |
| Bi-GRU + son lexique | `627 540` | `627 540` |
| Carte `model.json` | `5 709` | `5 709` |
| **Actifs du modèle** | **`21 329 664`** | **`24 341 521`** |
| Code et noyaux WASM du projet | `233 305` | `233 305` |
| ONNX Runtime Web (publié à part) | `14 927 315` | `14 927 315` |

Avec `C0 10 Mo`, le d192 ferait `25,54 Mo`.

**Données d'entraînement** (520 h locales : S2 + CV28 ; `train_data_audit.json`)
- Aucun locuteur, identifiant ni enregistrement Common Voice commun avec le dev ; aucun doublon audio. 17 phrases de CV sont identiques à des phrases du dev (sur 279 146 clips).
- À vérifier : environ `1 600` clips au débit aberrant (surtout CV et MLS, moins de 4 lettres par seconde).
- **Audio contre transcription** (`scripts/audit_labels.mjs`, un clip sur dix : 31 738 clips, 52 h, `train_label_audit.json`). L'encodeur Phase 3 relit chaque clip ; un texte qu'il ne retrouve pas, ou 3 mots de trop à une extrémité, rend le clip suspect. **`0,41 %` de suspects en tout** : Common Voice `0,20 %`, MLS `1,39 %` (mots audibles absents du texte), Vox Populi `2,63 %` (mots du texte absents de l'audio, clip coupé trop tard ou trop tôt), VibraVox `0 %`. Limite : ce filtre ne voit pas les petites fautes. Les 80 h YODAS, étiquetées par une machine, ne sont pas en local et restent à passer.
- Déséquilibre : 10 locuteurs font `22,9 %` des heures CV, et la parole spontanée est quasi absente (Vox Populi, 52 h, est le seul corpus non lu).

---

## 2 quater. Réglage du décodage (modèle Phase 3, à rejouer sur le d192 `60k`)

Mesures sur **tout le dev** : 8 477 clips, 21,7 h, 176 452 mots, logits INT8 gelés de `p3_mvq_20k`. Réglages **choisis sur un clip sur quatre** (2 120), puis **confirmés sur les 6 357 autres**. Détails : `lot_g_decode.json`.

**Constat : le poids du modèle de langue était trop faible** (`0,2`, réglé sur un encodeur plus ancien). Le passer à `0,5` ne coûte aucun octet.

| Réglage (`C0 10 Mo`, lexique ≥ 25) | Macro | Micro | Δ macro (IC95) | Δ micro (IC95) | Homophones | Mots rares |
|---|---:|---:|---|---|---:|---:|
| Actuel : poids `0,2`, faisceau 16, 8 candidats | `15,710` | `17,683` | — | — | `5 238` | `7 520` |
| Poids `0,5`, faisceau 32, 16 candidats | `14,775` | `16,817` | `−0,935` (`−1,209 ; −0,680`) | `−0,866` (`−0,988 ; −0,745`) | `4 879` | `7 176` |
| **Poids `0,5`, faisceau 64, 16 candidats** | **`14,562`** | **`16,646`** | **`−1,147`** (`−1,468 ; −0,859`) | **`−1,037`** (`−1,182 ; −0,899`) | **`4 867`** | **`7 112`** |

Homophones et mots rares : nombre d'erreurs (17 029 mots rares dans ces clips).

- **Tous les domaines progressent** (meilleur réglage contre actuel) : Common Voice `17,45 → 16,06`, FLEURS `21,46 → 19,45`, MLS `19,41 → 18,39`, Vox Populi `14,59 → 13,99`, VibraVox `11,42 → 10,26` et `9,93 → 9,23`.
- **Mots très rares (moins de 5 occurrences dans le corpus) : ni gain ni perte** (`2 120` erreurs puis `2 117` sur 2 991). Un poids plus fort n'écrase donc pas davantage les termes rares.
- **Le Bi-GRU reste utile** avec ce réglage : sans lui, `15,661 %` au lieu de `14,562 %`.
- **Taille de `C0`** au nouveau réglage (faisceau 32, macro / micro) : 8,8 Mo `14,806 / 16,796`, 10 Mo `14,775 / 16,817`, 12 Mo `14,757 / 16,751`. Écarts trop faibles pour décider ; à trancher sur le d192. Le corpus actuel plafonne à 12,8 Mo.
- **Texte quatre fois plus abondant pour `C0`** (essai local, non livrable car il contient du CC-BY-SA) : aucun gain démontré, même à 20 Mo. Grossir `C0` n'est pas le bon levier.
- **Lexique complet contre ≥ 25 occurrences** : équivalents. Garder ≥ 25.
- **Recalibrer les poids du Bi-GRU** (hors pli) donne entre `−0,22` et `+0,13 pp` selon le réglage, sans tendance nette : poids gelés conservés ici, à revoir sur le d192.

**Sous-titres en direct** (424 clips, 66 min, sans Bi-GRU ; `scripts/eval_stream.mjs`, intervalles non calculés) : `17,78 / 19,05 %` au réglage actuel, `17,27 / 18,74 %` au poids `0,5`. Élargir le faisceau n'y change presque rien.

**Vitesse par étage** (format d192, 1 thread, Node, 42 clips, 319 s ; `scripts/bench_chain.mjs`)

| Faisceau / candidats | Mel | Encodeur | Faisceau | Bi-GRU | Chaîne PCM → texte |
|---|---:|---:|---:|---:|---:|
| 16 / 8 (actuel) | `4 %` | `89 %` | `5 %` | `2 %` | `78×` |
| 32 / 16 | `4 %` | `83 %` | `10 %` | `3 %` | `73×` |
| **64 / 16** | `4 %` | `75 %` | `18 %` | `3 %` | **`66×`** |

Machine de bureau non isolée : lire les écarts entre lignes, pas les valeurs absolues.

### Même étude sur le d192, pas 36 000 sur 60 000 (point intermédiaire)
Poids moyennés copiés en lecture seule, exportés par `export.py`. Même protocole : choix sur 2 120 clips, confirmation sur les 6 357 autres. Détails : `lot_f_d192_step36000_decode.json`.

| Réglage (INT8, `C0 10 Mo`) | Macro | Micro | Δ macro (IC95) | Δ micro (IC95) |
|---|---:|---:|---|---|
| Ancien : poids `0,2`, faisceau 16, 8 candidats | `11,981` | `14,297` | — | — |
| Poids `0,5`, coût par mot `−1`, faisceau 64, 16 candidats | `11,297` | `13,734` | `−0,685` (`−0,870 ; −0,492`) | `−0,563` (`−0,698 ; −0,431`) |
| **Idem, poids du Bi-GRU recalibrés hors pli** | **`11,067`** | **`13,419`** | **`−0,914`** (`−1,084 ; −0,723`) | **`−0,878`** (`−0,997 ; −0,759`) |

- **Perte INT8 négligeable :** `+0,051 pp` macro (`−0,046 ; +0,168`), `+0,026 pp` micro (`−0,014 ; +0,067`) contre FP16. Rien ne justifie une quantification mixte ni un réentraînement pour l'INT8 à ce stade.
- **Recalibrer le Bi-GRU devient utile** pour cet encodeur : environ `−0,23 pp` macro de plus. Le calage se fait hors pli, par locuteur.
- **`C0` 8,8 Mo contre 10 Mo :** `11,142` contre `11,067` macro, `13,471` contre `13,419` micro.
- Tous les domaines progressent ; mots très rares stables (`1 968` puis `1 977` erreurs sur 2 991).
- **Vitesse :** en Node sur ce Mac, l'encodeur FP16 va aussi vite que l'INT8 (`90×` et `86×` ; chaîne complète `67×` et `65×`). L'INT8 y apporte surtout 12 Mo de moins. À vérifier sur d'autres processeurs et dans Chrome.

`train/export.py` accepte désormais `--lm-weight`, `--lm-word-cost` et `--beam-width` ; les valeurs par défaut restent les anciennes tant que le d192 n'a pas été mesuré.

---

## 3. Suite de tests & données manquantes

- **Tests exécutés sur `fr/audit-41c1b01` (2027-01-01) :**
  - Python : **`95` tests, `0` échec, `1` ignoré** · JS FR : **`39 / 39`, aucun ignoré** (dont la parité WASM du Bi-GRU et l'identité des clips, `audit_common.test.mjs`) · `npm run check` : **`ALL SAME`**.
  - QA Chrome 159 sur bundle pure-CTC INT8 + Bi-GRU WASM : **PASS**. Rejouée sur un bundle entièrement produit par `export.py`.
  - `scripts/verify_node_fr.mjs` (S1.3) ne s'applique pas aux cartes pure-CTC : il ouvre le modèle sans contexte, ce que le produit refuse volontairement.
- **Données encore manquantes avant le Go Phase 5 :**
  1. Fin des deux runs Phase 4 `60k` sur L4 (`p4_d192_ff35_60k_s42` repris au pas 24 000 et en cours, puis `p4_d160_60k_s42`).
  2. Export INT8 (`14,07 Mo`) + qualification complète Node/Chrome (`RTFx`, mémoire réelle, perte INT8) + réglage du décodage rejoué (section 2 quater) sur les logits gelés du **`d=192 ff=3.5` `60k`**.
  3. Recalcul `eval_p2_homophone_stack.py` v2 sur le N-best historique S2 (`p2_nbest8_972.jsonl`, déjà purgé localement après Phase 2 — non bloquant car Phase 3 `p3_mvq_20k` et `p3_u8_20k` ont été recalculés intégralement).
  4. Audit de licence/déduplication avant ingestion Phase 5 (remplacement du Bi-GRU prototype Phase 2 contenant Wikipédia CC-BY-SA par le Bi-GRU multifonction 100 % permissif).

---

## 4. Décision de passage en Phase 5

- **STATUT : `HOLD (EN ATTENTE DE CLÔTURE PHASE 4)` — Aucun lancement long supplémentaire.**
- **Conditions exactes pour basculer en `GO Phase 5` :**
  1. Laisser terminer proprement `p4_d192_ff35_60k_s42` et `p4_d160_60k_s42` sur la L4 (puis libérer immédiatement la L4).
  2. Fusionner les correctifs vérifiés de `fr/audit-41c1b01` dans `fr/sprint-0` avant toute exécution Phase 5 (garantissant reprise exacte, garde LR, 4 masques KD-only, évaluation OOF sans fuite et worker pure-CTC INT8 complet).
  3. Choisir la configuration de décodage sur les logits gelés du d192 `60k` et faire valider la recommandation Phase 5.
  4. Qualifier le vrai produit `d=192 ff=3.5` `60k` INT8 (`14,07 Mo`) + `C0` + `WasmBeam` + `Bi-GRU` en Node & Chrome, avec la configuration retenue. Taille, mémoire et vitesse sont des repères, pas des portes.
