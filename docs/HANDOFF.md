# État de reprise · tiny-eco-fr (`docs/HANDOFF.md`)

## 1. Horodatage, branche, SHA, état local et backlog

- **Horodatage** : 2026-12-30T01:30+02:00
- **Branche locale** : `fr/sprint-0` (issue de la référence amont figée `9d499f0dcae6baa8b4cc1daad56de899dbe7735f`)
- **Étude des sources FR** : [DATA_SOURCES_FR.md](DATA_SOURCES_FR.md) et registre structuré [configs/data_sources_fr.json](../configs/data_sources_fr.json)
- **État du backlog (`docs/suivi.csv`)** :
  - **FAIT** : `S00`, `S01`, `S02`, `S03`, `S04`, `S05`, `S11` (audit réel `tiny-eco/tiny-eco.pt`), **`S13` (cycle pilote 9 h complet end-to-end : surapprentissage + reprise, encodeur, tête, attention, export FR autonome FP32+FP16, vérification Node & Chrome 159 hors ligne mono-thread, vecteur FR déterministe)**.
  - **FAIT sur pilote réel 9 h** : `S06` (étude tokenizer BPE/Unigram 256/384 réelle sur `MLS 9h → MLS dev + FLEURS val`), `S07` (lexique FR réel + table `C0` KenLM vérifiée), `S08` (tables `C32` + `C0-reduced` KenLM vérifiées + câblage lecteur exporté `c32-fr-v2`).
  - **PARTIEL** : `S12` (contrat PCA/KD Granite validé avec contrôle contiguïté/saturation ; poids Granite 5.0 non encore téléchargés).
  - **PROCHAINE ÉTAPE (`S2.1`)** : préparation 200 h multi-domaines (`MLS FR` filtré accents + `Common Voice FR` via MDC + `VoxPopuli FR` + `FLEURS/Audiopub` autorisés) + extraction KD Granite 5.0 (`ibm-granite/granite-speech-5.0-470m-turboctc`, Apache-2.0) + runs appariés `E0 → E3`.

## 2. Versions, matériel, outils compilés et actifs locaux

- **Machine** : Apple M5 Pro, 15 cœurs CPU, 24 Go RAM, `macOS-27.3.1-arm64`, accélération PyTorch **MPS** opérationnelle (`7,3×` vs CPU avec repli CPU de `F.ctc_loss`)
- **Python (`.venv`)** : CPython `3.12.16`, `torch==2.16.0`, `numpy==2.6.0`, `onnx==1.24.0`, `onnxruntime==1.32.0`, `sentencepiece==0.2.3`, `pyarrow==27.0.0`, `soundfile==0.14.0`, `scipy==1.18.1`, `rapidfuzz==4.0.1`, **`kenlm==0.2.0`** (`kpu/kenlm@38cf69598038`)
- **Node.js / Navigateur** : Node `v26.15.0`, npm `11.21.3`, `onnxruntime-web@1.31.1`, Google Chrome `159.0.8154.113` (headless CDP hors ligne)
- **Outils natifs compilés localement** :
  - WASM SIMD128 : Clang `23.1.7` + LLD `23.1.5` (`js/head_projection_256.wasm` & `js/head_projection_384.wasm`, 1 446 B chacun, ABI v2)
  - KenLM CLI (arm64) : `.venv/bin/{lmplz,build_binary,query}`
- **Actifs externes locaux (hors Git)** :
  - `tiny-eco/` : `n4ze3m/tiny-eco` SHA `51fef7058fb6cc909d982913dcd0e019d2594eab` (`tiny-eco.pt` sha256 `3193ebdf48b6...`)
  - `data/pilot_raw/` : `MLS French 9_hours`, `MLS French dev`, `FLEURS fr_fr validation` — **aucun split `test` téléchargé ni monté**
  - `data/pilot_qa/` : 3 extraits réels autorisés (`MLS dev` accents/élisions, `MLS dev` `soeur`/liaison, `FLEURS val`), 1 silence pur 3 s (`16 kHz mono`), 1 WAV invalide `44,1 kHz`
  - `runs/s13_pilot_{enc,head,joint,final,core,c32}/` : checkpoints et paquets ONNX exportés du pilote S1.3 (hors Git)
- **Outils encore absents** : `espeak-ng` (PER optionnel), `ffmpeg`, poids enseignant Granite 5.0, compte Mozilla Data Collective (Common Voice FR).

## 3. Preuves et constats scientifiques (S0 → S1.3)

### 3.1 Non-régression anglaise (`npm run check`) et audit S1.1 (`tiny-eco.pt`)
- **`npm run check`** : **100 % VERT (`ALL SAME`)** — 274 lookups table, 331 frames log-mel bit-identiques, 26/26 vecteurs `.ecv`.
- **Audit réel `tiny-eco/tiny-eco.pt`** : architecture R0 confirmée (`d=160, layers=16, factor=4, kernel=15, squeeze=[4,12], inter=[12], selfcond=false`). Transfert acoustique : **536/536 clés** (`9 751 536` params = **99,58 %** pour `V=256`, **99,37 %** pour `V=384`), `head.*` réinitialisé, 0 omission / 0 écart de forme.

### 3.2 Préparation pilote FR, fuite 8-grammes et audit qualité MLS
- `mls9h_clean` : **2 153 énoncés (8,95 h)** après retrait des **14 clips en recouvrement 8-grammes** détectés entre `mls9h` et `mlsdev-dev` (`reports/s03_pilot/leakage_report.json`).
- **Constat qualité MLS French (à traiter avant S2.1 200 h)** : dans les parquets MLS French amont, **8,9 % (`193/2 167`)** des lignes train 9 h et **1,8 % (`44/2 416`)** des lignes dev contiennent des textes LibriVox corrompus sans accents (`cribl`, `rsist`, `glaons`, `prononcs`). Prévoir un filtre d’intégrité diacritique avant le passage à 200 h.
- **Tokenizer S0.3 (`bpe256-36bc2a85.model`)** : `required_chars = FR_CORE_LETTERS + "'"` + `--merge-apostrophe` (`split_by_unicode_script=False`) → **`0 <unk>`**, **`0` infaisable T40**, `7/13` élisions en une pièce (`tok/w = 2,4288`, `P99(U+R)/T40 = 0,3686`).
- **Lexique & Tables KenLM** : `words.tsv.gz` (`12 879` mots, couverture dev `90,21 %` occ.), `context_c0.bin` (`902 KB`, 109 763 pas vérifiés, `0` écart > 1 u, `0` mismatch JS), `context_c32.bin` (`c32-fr-v2` reconstruit, 10 000 marches vérifiées, `0` écart > 1 u, `0` mismatch JS), annexes `context_c0_ids.u16le` et `context_c32_ids.u16le` (`4 000` explicites + `8 879` mappés `c32-fr-v2`, `0` absent).

### 3.3 Pilote complet S1.3 (`mls9h_clean`, M5 Pro MPS)
1. **Surapprentissage sanitaire + reprise (`runs/s13_overfit24`, 24 clips FR)** :
   - Transfert `tiny-eco` (`99,58 %`), pas `1..150` (`0,5 min`) : perte `11,152 → 5,96 → 2,351`, WER `mls24` **`100,0 % → 69,78 % → 0,0 %`**.
   - Reprise `--resume ckpt.pt`, pas `151..300` (`0,6 min`) : reprise exacte au pas 150, perte `0,862 → 0,316 → 0,117`, WER **`0,0 %`**, taux de blank sain **`0,553`** (`3 345 / 6 049`), **`24/24`** prédictions françaises non vides.
2. **Constat transfert acoustique — LR uniforme vs différencié (Cahier §6.1)** :
   - Avec `--lr 2e-3` uniforme sur Conformer pré-entraîné (`800` pas), effondrement CTC en blank (`99,9 %` blank, `100,0 %` WER dev).
   - Avec **`--lr-mode differentiated --lr 1e-3`** (tête `3,0×`, haut `1,0×`, milieu `0,5×`, bas `0,2×`, front-end `0,1×`), convergence immédiate sur `mls9h_clean` (`900` pas en **`5,9 min`** MPS) :
     - Pas 150 : `mlsdev-dev 75,13 %` | `fleursval-dev 82,54 %`
     - Pas 300 : `mlsdev-dev 63,97 %` | `fleursval-dev 75,67 %`
     - Pas 600 : `mlsdev-dev 54,58 %` | `fleursval-dev 70,28 %`
     - **Pas 900 (final Stage 1)** : **`mlsdev-dev 52,28 %`**, **`fleursval-dev 68,37 %`** (CTC glouton pur, 8,95 h).
3. **Stages 2a → 2b → 3 (`1 min 16 s` total sur MPS)** :
   - **Stage 2a (tête 2 pièces gelée, 200 pas)** : `start-check` exact (`loss_ours = 624,841 = loss_ordinary_ctc`, `padding = 3,34e-5`), `9,927 M` params, check WER `44,19 % → 43,12 %`.
   - **Stage 2b (conjoint tête + encodeur, `--cuts 0.3`, 100 pas)** : `start-check` exact (`216,079 = 216,079`, `padding = 5,86e-5`).
   - **Stage 3 (attention locale, 64 pas)** : **`9 947 502` params** (≤ 11 M), perte/pièce check `1,0372 → 0,9987`, WER plain `45,26 % → 44,65 %`.

### 3.4 Export FR autonome (`FP32` + `FP16`) et vérification Node / Chrome 159
- **Export autonome sans `--reader-from tiny-eco`** validé pour `standard` (C0), `core` et `C32` :
  - `tiny-eco.onnx` (FP32) : `39 591 732 B` (`39,59 Mo`), écart max vs PyTorch **`2,6e-5`** (≤ `0,002`) sur 12 longueurs (`1..2999` frames).
  - `tiny-eco.fp16.onnx` (stockage poids FP16 + nœuds `Cast→FP32`, calcul FP32 compatible ORT Web) : **`20 019 381 B` (`20,02 Mo`)**, écart max vs FP32 **`0,0579`** (`mean = 0,0116`, soit 2,6× plus serré que `tiny-eco/tiny-eco.fp16.onnx` amont à `0,150`).
  - **Dérive FP16 vs FP32 sur 40 clips réels `mlsdev-dev` (`reports/s13_pilot/fp16_drift.json`)** : **`+0,051 pt` WER** (`60,485 % → 60,536 %`), **`0,000 pt` CER** (`26,083 % → 26,083 %`), `36/40` sorties textuelles strictement identiques.
  - **Poids du paquet Standard FP16 (`reports/s13_pilot/node_qa.json`)** : **`21 559 742 B` (`21,56 Mo` ≤ `35 000 000 B`)** pour les actifs du modèle (`20,58 Mo` en profil `core`) ; **`36 487 057 B` (`36,49 Mo`)** moteur `onnxruntime-web` (`14,93 Mo`) inclus.
- **Node hors ligne mono-thread (`reports/s13_pilot/node_qa.json`)** : `ok: true`, chargement à froid FP16 `635 ms` / FP32 `466 ms`, **RTFx fichier `38,8× – 52,2×`**, RSS `732 Mo`, **`SIMD === scalaire`** sur 100 % des clips (compteurs `wasm-simd` ABI v2 + repli scalaire sans troncature sur `shortlist_overflow`), silence → `""`, WAV `44,1 kHz` rejeté proprement, `--nbest 8`, `--no-context`, `--profile core`, `--live` (2 sessions indépendantes + flush sans répétition) et paquet `C32` validés.
- **Chrome 159 réel hors ligne mono-thread (`reports/s13_pilot/browser_qa.json`)** : `ok: true`, `Chrome/159.0.8154.113`, `numThreads = 1`, `--host-resolver-rules="MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"`, `waitForDebuggerOnStart: true`, **`externalRequests = []`** (**`34/34`** requêtes locales `127.0.0.1` exactement rapprochées du serveur), **`consoleErrors = []`**, vérification SHA-256 navigateur des annexes et du module WASM SIMD via `crypto.subtle.digest`, chargement `~0,7 s`, **RTFx fichier `49–63×`**, silence → `""`, 2 sessions live indépendantes (`p95PassMs = 94–110 ms`), JS heap `7,0 Mo`.
- **Vecteur FR déterministe hors encodeur** : enregistré dans `tests/fixtures/fr_decode_vector.json` et rejoué à l’identique dans `tests/js/fr_decode_vector.test.mjs` (`SIMD === scalaire`).

### 3.5 Relectures externes (Codex & Claude Code Opus xhigh) et corrections appliquées
- **Relecture Codex #1 (branche `fr/sprint-0` vs `main`, 15 constats : 4 P1, 10 P2, 1 P3)** : **15/15 corrigés et testés** (ordre groupes optimiseur legacy, rejet `--init-from` + tokenizer incompatible, préservation index train lors de `--force-split dev/test`, isolation provenance test scellé, tokenizer checkpoint & modes décodeur `greedy-ctc`/`head-greedy` dans `eval_sealed.py`, repli CTC MPS pour `--short-turns`, Muon avec LR différenciés, validation provenance annexe `context_ids`, câblage C32 Python+JS, `--lang fr` dans `screen_sources.py`, `held_out_eval` requis pour validité tokenizer, contiguïté stricte KD, séparation `fileTop1`/`diagnosticTop1`, validation entiers positifs N-best).
- **Relecture Codex #2 (working tree S1.3, 10 constats : 1 P1, 9 P2)** : **10/10 corrigés et testés** (`load_optimizer_state_compat` bidirectionnel, `CliticDisplayStream` par caractère pour les deltas partiels Core, vérification SHA-256 navigateur des annexes, deltas stables pour `LiveWriter` en FR, staging `fetch_assets.sh` piloté par `model.json`, clitiques canoniques dans `screen_sources.py`, verdict Chrome strict après spread, rejet collision chemin provenance, détection `--eval-index == --train-index`, tests JS autonomes sans `.venv`, priorité `-tions` avant `-ons` en C32).
- **Relecture Claude Code (`opus`, `xhigh`, 0 P0, 0 P1, 4 P2 + P3)** : **4/4 P2 + P3 clés corrigés et testés** :
  - **C32 `c32-fr-v2`** : maintien de `chanté`/`monté` en `__c32_verb_pp_m__` tout en classant `nations`/`préoccupations` en `__c32_noun_f_pl__`, version montée en `c32-fr-v2`, corpus/LM/table/annexe/export C32 reconstruits de bout en bout.
  - **`eval_sealed.py`** : lecture automatique de `blank_penalty` depuis `model.json` et journalisation complète de `decoding_settings` (`blank_penalty`, `blank_penalty_source`, `device`, `batch_frames`).
  - **Chrome QA hors ligne (`verify_browser_chrome.mjs`)** : `--host-resolver-rules="MAP * ~NOTFOUND, EXCLUDE 127.0.0.1"`, `waitForDebuggerOnStart: true` + `Runtime.runIfWaitingForDebugger` avant toute requête worker, rapprochement `localRequestsCount >= serverHitsCount`, et nettoyage `try/finally` dès le lancement.
  - **Navigateur FR (`worker.js`)** : désactivation du ponctuateur anglais `tittle` quand `card.lang === "fr"`, vérification SHA-256 du module WASM SIMD dans le worker, suppression de l’import inutilisé.
  - **P3 appliqués** : `card.profile === "core"` honoré dans `js/tiny-eco.mjs`, rejet de `--reader-from` combiné aux drapeaux autonomes dans `train/export.py`, `--test-out` obligatoire dès présence de lignes `test` dans `train/prepare.py`, conservation des 2 groupes optimiseur même à `weight_decay=0`, parité SIMD live & assertions renforcées dans `scripts/verify_node_fr.mjs`.

## 4. Commandes de recette exactes

| Commande | Code sortie | Résultat |
|---|---:|---|
| `.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v` | `0` | **41/41 tests réussis** |
| `npm run check:fr` | `0` | **16/16 tests réussis** (dont vecteur FR déterministe + parité C32 + `CliticDisplayStream`) |
| `npm run check` | `0` | **`ALL SAME`** (274 lookups, 331 log-mel, 26/26 `.ecv`) |
| `node scripts/verify_node_fr.mjs --model runs/s13_pilot_final --core-model runs/s13_pilot_core --qa-dir data/pilot_qa --out reports/s13_pilot/node_qa.json` | `0` | `ok: true` (`21,56 Mo` FP16 standard, `SIMD === scalaire`, `39–52×` RTFx) |
| `node scripts/verify_browser_chrome.mjs --model runs/s13_pilot_final --qa-dir data/pilot_qa --out reports/s13_pilot/browser_qa.json` | `0` | `ok: true` (`0` requête externe, `0` erreur console, `49–63×` RTFx, live `p95 94–109 ms`) |

## 5. Coûts, test scellé et prochaine action

- **Coût réel engagé** : `0 €` (100 % local Apple M5 Pro).
- **Test scellé** : toujours strictement isolé (aucun split `test` téléchargé ni monté).
- **Prochaine étape (S2.1)** :
  1. Provisionner le corpus 200 h multi-domaines (MLS FR avec filtre diacritique + VoxPopuli FR + Common Voice FR via MDC) + télécharger `ibm-granite/granite-speech-5.0-470m-turboctc` (Apache-2.0) pour la PCA 256-D française et l’extraction KD `t8/t16`.
  2. Lancer la matrice appariée `E0 → E3` (à froid vs transfert vs transfert + KD Granite vs BPE-384/Unigram-384) sur budgets comparables et choisir l’encodeur S2 sur WER lexical/orthographique dev.
