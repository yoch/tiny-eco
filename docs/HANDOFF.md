# État de reprise · tiny-eco-fr (`docs/HANDOFF.md`)

## 1. Horodatage, branche, SHA, état local et backlog

- **Horodatage** : 2026-12-30T00:50+02:00
- **Branche locale** : `fr/sprint-0` (issue de la référence amont figée `9d499f0dcae6baa8b4cc1daad56de899dbe7735f`)
- **Étude des sources FR** : [DATA_SOURCES_FR.md](DATA_SOURCES_FR.md) et registre structuré [configs/data_sources_fr.json](../configs/data_sources_fr.json)
- **État du backlog (`docs/suivi.csv`)** :
  - **FAIT** : `S00`, `S01`, `S02`, `S03`, `S04`, `S05`, `S11` (audit réel `tiny-eco/tiny-eco.pt`).
  - **FAIT sur pilote réel 9 h** : `S06` (étude tokenizer BPE/Unigram 256/384 réelle sur `MLS 9h → MLS dev + FLEURS val`), `S07` (lexique FR réel + table `C0` KenLM vérifiée), `S08` (tables `C32` + `C0-reduced` KenLM vérifiées).
  - **PARTIEL** : `S12` (contrat PCA/KD Granite validé sur synthétique ; poids Granite 5.0 non encore téléchargés).
  - **PRÊT À LANCER** : `S13` (cycle complet pilote 9 h : surapprentissage 16–32 ex. → encodeur → tête → attention → export FR → Node & navigateur).

## 2. Versions, matériel, outils compilés et espace libre

- **Machine** : Apple M5 Pro, 15 cœurs CPU, 24 Go RAM, `macOS-27.3.1-arm64`
- **Python (`.venv`)** : CPython `3.12.16`, `torch==2.16.0`, `numpy==2.6.0`, `onnx==1.24.0`, `onnxruntime==1.32.0`, `sentencepiece==0.2.3`, `pyarrow==27.0.0`, `soundfile==0.14.0`, `scipy==1.18.1`, `rapidfuzz==4.0.1`, **`kenlm==0.2.0`** (compilé depuis `kpu/kenlm@38cf69598038`)
- **Node.js / npm** : Node `v26.15.0`, npm `11.21.3`, **`onnxruntime-web@1.31.1`** installé dans `node_modules/`
- **Outils natifs compilés localement** :
  - WASM SIMD128 : Homebrew Clang `23.1.7` + LLD `23.1.5` (`js/head_projection_256.wasm` & `js/head_projection_384.wasm`, 1 446 B chacun, ABI v2)
  - **KenLM CLI** (compilé nativement arm64 via Homebrew `boost 1.92.0_1` + `eigen 5.0.1` + `cmake`/`ninja`) : `.venv/bin/lmplz`, `.venv/bin/build_binary`, `.venv/bin/query`
- **Actifs externes locaux (hors Git)** :
  - `tiny-eco/` : `n4ze3m/tiny-eco` SHA `51fef7058fb6cc909d982913dcd0e019d2594eab` (`tiny-eco.pt` sha256 `3193ebdf48b6...`, `tiny-eco.fp16.onnx` `b384fcc9bd38...`, `context.bin` `0e7bd67eea6a...`)
  - `data/pilot_raw/` : `MLS French 9_hours` (`142,23 Mo`, `ea9e7673f939`), `MLS French dev` (`157,24 Mo`, `0cce80b54f45`), `FLEURS fr_fr validation` (`181,98 Mo`, `7ff856a08abc`) — **aucun split `test` téléchargé ni monté**
- **Outils encore absents** : `espeak-ng` (PER optionnel), `ffmpeg`, enseignant Granite 5.0 (`ibm-granite/granite-speech-5.0-470m-turboctc`), compte Mozilla Data Collective (Common Voice FR pour S2).

## 3. Preuves et constats scientifiques de cette session

### 3.1 Non-régression anglaise (`npm run check`) et audit S1.1 (`tiny-eco.pt`)
- **`npm run check`** : **100 % VERT (`ALL SAME`)** — 274 lookups table (0 diff), 331 frames log-mel bit-identiques, 26/26 vecteurs `.ecv` (file, live, noisy, avec et sans table) strictement identiques à l’amont.
- **Audit réel `tiny-eco/tiny-eco.pt`** : architecture confirmée identique à R0 (`d=160, layers=16, factor=4, kernel=15, squeeze=[4,12], inter=[12], streaming=false, ff_mult=4.0, selfcond=false`).
  - Transfert vers FR R0 (`V=256`) : **536/536 clés acoustiques transférées** (`9 751 536 / 9 792 752` params = **99,58 %**), `head.weight`/`head.bias` réinitialisés, 0 clé manquante, 0 écart de forme.
  - Transfert vers FR R0 (`V=384`) : **536/536 clés acoustiques transférées** (`9 751 536 / 9 813 360` params = **99,37 %**), `head.*` réinitialisés.

### 3.2 Préparation pilote FR (`MLS 9h` + `MLS dev` + `FLEURS val`) et étanchéité
- `mls9h` (train) : **2 167 énoncés, 9,01 h**, `0` rejet `fr-v1`.
- `mlsdev-dev` (dev) : **2 416 énoncés, 10,08 h**, `0` rejet `fr-v1`.
- `fleursval-dev` (dev, sur `raw_transcription`) : **250 énoncés, 0,68 h**, **39 rejets tracés** (`digits: 34`, `unknown_letter: 3` [`Cañitas`, `Klöcker`], `spoken_symbol: 2` [`et/ou`], **`rejected_without_reason: 0`**).
- **Contrôle anti-fuite (`reports/s03_pilot/leakage_report.json`)** : 0 collision SHA-256 audio, 0 collision locuteur (`250` locuteurs inconnus FLEURS suivis à part sans regroupement), **14 collisions 8-grammes détectées** entre `mls9h` train et `mlsdev` dev (mêmes œuvres domaine public lues par des lecteurs LibriVox différents, ex. Baudelaire / Jules Verne) → à exclure du train avant S1.3.

### 3.3 Étude S0.3 réelle : tokenizers (`reports/s03_pilot/tok_core_*`)
- **Constat 1 (caractères rares)** : sans `required_chars`, `ü` et `ÿ` manquaient dans `mls9h`, causant `2` `<unk>` sur dev. Avec `required_chars = FR_CORE_LETTERS + "'"`, **`0 <unk>` et `0` écart aller-retour** sur les 2 666 énoncés dev.
- **Constat 2 (élisions françaises & tête `k=2`)** : par défaut, SentencePiece (`split_by_unicode_script=True`) interdit toute fusion entre lettre latine et apostrophe (`0/13` élisions en 1 pièce ; chaque `l'` consomme 2 pièces et sature l’historique `k=2` de la tête). Avec `--merge-apostrophe` (`split_by_unicode_script=False`) :
  - **BPE-256** (`bpe256-36bc2a85.model`) : `7/13` élisions en 1 pièce, `2,4288` tok/mot, `P99(U+R)/T40 = 0,3686`, **`0` infaisable à 40 ms** (0 > T80).
  - **BPE-384** (`bpe384-6841e2a1.model`) : `8/13` élisions en 1 pièce, `2,1860` tok/mot, `P99(U+R)/T40 = 0,3315`, **`0` infaisable à 40 ms** (0 > T80).
  - **Unigram-256** : `2,5003` (défaut) / `2,5516` (merged) tok/mot ; **Unigram-384** : `2,2828` (défaut) / `2,3120` (merged) tok/mot.
  - Décision provisoire à ablater en S2 : conserver BPE-256 (`--merge-apostrophe` vs défaut en ablation dédiée) comme référence R0.

### 3.4 Lexique FR réel et tables KenLM `C0`, `C0-reduced`, `C32`
- **Lexique FR pilote (`words.tsv.gz`, 47 218 B)** : 12 879 formes observées sur `mls9h` (strictement 2 colonnes, non rempli artificiellement), couverture dev `90,21 %` occurrences / `48,72 %` types.
- **Table `C0` (`context_c0.bin`, 902 224 B · 12 880 mots, 50 877 paires, 1 328 feuilles, 74 925 triples)** + annexe `context_c0_ids.u16le` (25 758 B, 12 879/12 879 mappés) :
  - `check_table.py` vs KenLM (20 000 marches, 109 763 pas) : `worst_gap = 0,9956 u`, **`steps_over_one_unit = 0`**.
  - Parité JS `js/word_context.mjs` (20 000 marches, **109 763 pas**, **18 406 mots non-ASCII**) : **`mismatches = 0`**.
- **Table `C32` (`context_c32.bin`, 608 764 B · 4 000 mots explicites + 26 classes + `<s>`)** vs témoin **`C0-reduced`** (`480 908 B`, 4 000 mots explicites) :
  - `check_table.py` vs KenLM (10 000 marches, 55 746 pas) : `worst_gap = 0,9849 u`, **`steps_over_one_unit = 0`**.
  - Parité JS `js/word_context.mjs` (10 000 marches, **55 746 pas**, **6 558 mots non-ASCII**) : **`mismatches = 0`**.

## 4. Commandes de recette exactes

| Commande | Code sortie | Résultat |
|---|---:|---|
| `.venv/bin/python -m unittest discover -s tests -p 'test_*.py'` | `0` | **33/33 tests réussis** |
| `npm run check:fr` | `0` | **11/11 tests réussis** |
| `npm run check` | `0` | **`ALL SAME`** (274 lookups, 331 log-mel, 26/26 `.ecv`) |
| `.venv/bin/python context/check_table.py reports/s03_pilot/context_c0.bin reports/s03_pilot/context_c0_pruned.klm ... 20000` | `0` | `109 763` pas, `0` écart > 1 u, `0` mismatch JS |
| `.venv/bin/python context/check_table.py reports/s03_pilot/context_c32.bin reports/s03_pilot/context_c32_pruned.klm ... 10000` | `0` | `55 746` pas, `0` écart > 1 u, `0` mismatch JS |

## 5. Coûts, test scellé et prochaine action

- **Coût réel engagé** : `0 €`.
- **Test scellé** : toujours isolé (aucun split `test` téléchargé ni monté).
- **Prochaine étape prête (S1.3)** : retirer les 14 lignes d’overlap 8-grammes de `mls9h.index.json`, lancer le surapprentissage sanitaire sur 16–32 exemples FR (MPS/CPU M5 Pro), puis enchaîner un cycle pilote complet court (`train_encoder.py --transfer-from tiny-eco` → `train_head.py` → `train_attention.py` → `export.py --lang fr` FP32 + FP16 → `node read.mjs` fichier/`--live`/`--nbest 8` + navigateur local hors ligne).
