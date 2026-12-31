# Audit externe `41c1b01` — Rapport Avant/Après & Porte Phase 5

*Date : 2026-12-31 · Référence auditée : `41c1b01` (`fr/sprint-0`) · Correctifs isolés dans la branche/worktree dédiée `fr/audit-41c1b01` (`/Users/yoch/dev/tiny-eco-audit-fix`).*
*Continuité Phase 4 respectée à 100 % : aucun run actif, checkpoint, manifeste, cache ou script Colab n'a été arrêté, redémarré ni modifié.*

---

## 1. État immédiat des risques pour les runs Phase 4 actifs (Colab L4)

### Relevé exact de provenance (lecture seule sur Colab L4)
- **Code Colab vs `41c1b01` :**
  - `train/train_encoder.py` : `97ab66b3e661b90dc7e8b4175cd4e0ff77a1c713f097a5785a34ebf1fd64d923` — **identique bit-à-bit à `41c1b01`**.
  - `src/tiny_eco/ipa_fr.py` : `253501dc061a0f3eee616e59e8fdc21336146ecf30060a217134c8d951fffde9` — **identique bit-à-bit à `41c1b01`**.
  - `src/tiny_eco/model.py` : `5c012b07e961a726e73da015d4fe2f9fd47187d6bd41e0a6db671428ed102bc9` (Colab patché) vs `48ebbb65...` (`41c1b01`, diff mineur d'espacement ; même tête `ipa_head`).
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

- **Conclusion Point 3 :** l'anomalie était bien réelle (`~5,8–6,0 %` des clips), son impact net est faible (`+0,03 pp` macro, `−0,04 pp` micro) et **toutes les portes Phase 2/3 restent validées** (`MVQ-KD` bat toujours `PCA-u8` : `15,735 %` vs `15,762 %` macro et `17,310 %` vs `17,406 %` micro).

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
2. **Balayage `C0` (`10 / 8,8 / 7 / 5 Mo`) sur logits INT8 gelés (`p3_mvq_20k`, `972` clips, même chaîne complète) :**

| Table `C0` | Taille exacte | `beam + C0` macro / micro | **Chaîne complète INT8 + Bi-GRU** macro / micro | `RTFx` 1t WASM complet |
|---|---:|---:|---:|---:|
| **`10,0 Mo`** | `10 000 Ko` | `17,085 %` / `18,262 %` | `16,064 %` / `17,624 %` | `69,2×` |
| **`8,8 Mo`** *(optimal)* | **`8 800 Ko`** | **`17,056 %` / `18,258 %`** | **`16,033 %` / `17,633 %`** | **`69,4×`** |
| `7,0 Mo` | `7 000 Ko` | `17,089 %` / `18,293 %` | `16,200 %` / `17,764 %` | `69,1×` |
| `5,0 Mo` | `5 000 Ko` | `17,104 %` / `18,314 %` | `16,217 %` / `17,808 %` | `69,2×` |

   - **Verdict :** **`C0 8,8 Mo`** gagne `1,20 Mo` avec **0 perte (`−0,031 pp` macro, `+0,009 pp` micro)**, libérant exactement la marge nécessaire pour `d=192 ff=3.5` (`14,07 Mo`) + Bi-GRU multifonction (`≤ 1 Mo`) sous le plafond `25,0 Mo`. La perte INT8 mesurée vs FP16 est de **`+0,219 pp` macro / `+0,245 pp` micro** (dans la porte `≤ 0,30 pp`).
3. **Sensibilité de phase `40/80 ms` (`0..70 ms` sur `180` clips stratifiés 6 domaines, logits INT8) :**
   - `0 ms` (`p40=0`): `17,030 %` (`0 %` churn) · `40 ms` (`p40=0`): `17,035 %` (`+0,005 pp`, `6,98 %` churn)
   - `20 ms` (`p40=2`): **`16,854 %` (`−0,176 pp` macro / `−0,343 pp` micro)** · `60 ms` (`p40=2`): `16,989 %` (`−0,041 pp`)
   - `10 ms` (`p40=1`): `17,424 %` (`+0,394 pp`) · **`50 ms` (`p40=1`): `17,779 %` (`+0,749 pp` macro / `+0,872 pp` micro, `10,08 %` churn)**
   - **Explication structurelle :** `augment.edges()` coupe/padde le début par multiples stricts de `8` trames (`80 ms`) pour garder l'alignement enseignant, créant une sensibilité périodique modulo `40 ms` (`p40=1` pire, `p40=2` meilleur).

---

## 3. Suite de tests & données manquantes

- **Tests exécutés sur `fr/audit-41c1b01` :**
  - Python : **`64 / 64 OK`** (incluant `test_audit_train_resume_and_masks.py` et `test_audit_eval_and_worker.py`).
  - JS FR : **`24 / 24 PASS`** (incluant `pure_ctc_product.test.mjs`).
  - Parité upstream : `npm run check` → **`ALL SAME`**.
  - QA Chrome 159 headless & Node sur bundle pure-CTC INT8 + Bi-GRU : **100 % PASS, parité exacte fichier + live**.
- **Données encore manquantes avant le Go Phase 5 :**
  1. Fin des deux runs Phase 4 `60k` sur L4 (`p4_d192_ff35_60k_s42` actuellement à ~22k/60k, puis `p4_d160_60k_s42`).
  2. Export INT8 (`14,07 Mo`) + qualification complète Node/Chrome (`RTFx`, pic RAM `< 75 MiB`, perte INT8 `≤ 0,30 pp`) + ré-exécution `C0 10 / 8,8 / 7 / 5 Mo` et `MBR@8` directement sur les logits gelés du **`d=192 ff=3.5` `60k`** (ce qui mesurera aussi si le Bi-GRU JS doit passer en WASM pour garder `≥ 50×` sur `d=192`).
  3. Recalcul `eval_p2_homophone_stack.py` v2 sur le N-best historique S2 (`p2_nbest8_972.jsonl`, déjà purgé localement après Phase 2 — non bloquant car Phase 3 `p3_mvq_20k` et `p3_u8_20k` ont été recalculés intégralement).
  4. Audit de licence/déduplication avant ingestion Phase 5 (remplacement du Bi-GRU prototype Phase 2 contenant Wikipédia CC-BY-SA par le Bi-GRU multifonction 100 % permissif).

---

## 4. Décision de passage en Phase 5

- **STATUT : `HOLD (EN ATTENTE DE CLÔTURE PHASE 4)` — Aucun lancement long supplémentaire.**
- **Conditions exactes pour basculer en `GO Phase 5` :**
  1. Laisser terminer proprement `p4_d192_ff35_60k_s42` et `p4_d160_60k_s42` sur la L4 (puis libérer immédiatement la L4).
  2. Fusionner les correctifs vérifiés de `fr/audit-41c1b01` dans `fr/sprint-0` avant toute exécution Phase 5 (garantissant reprise exacte, garde LR, 4 masques KD-only, évaluation OOF sans fuite et worker pure-CTC INT8 complet).
  3. Qualifier le vrai produit `d=192 ff=3.5` `60k` INT8 (`14,07 Mo`) + `C0 8,8 Mo` + `WasmBeam` + `Bi-GRU` en Node & Chrome (`≤ 25 Mo`, `< 75 MiB` RAM, perte INT8 `≤ 0,30 pp`, `≥ 45–50×` RTFx sur la chaîne complète — en portant le scoring Bi-GRU en WASM si besoin de récupérer les ~38 s de JS pur).
