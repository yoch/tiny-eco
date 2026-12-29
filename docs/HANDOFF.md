# État de reprise · tiny-eco-fr (`docs/HANDOFF.md`)

## 1. Horodatage, branche, SHA, état local et backlog

- **Horodatage** : 2026-12-29T18:45+02:00
- **Branche locale** : `fr/sprint-0` (créée depuis la référence amont figée)
- **Révision amont figée** : `9d499f0dcae6baa8b4cc1daad56de899dbe7735f` (`tiny-eco 1.0`)
- **Étude des sources FR (livrée)** : [DATA_SOURCES_FR.md](DATA_SOURCES_FR.md) et registre structuré [configs/data_sources_fr.json](../configs/data_sources_fr.json) (audit primaire daté 2026-12-29 couvrant audio supervisé, audio massif/pseudo-labeling, bruit/RIR, textes LM, lexiques et enseignants KD/pseudo-labelers sous cible Apache-2.0).
- **Origine du kit vérifiée (SHA-256 8/8 OK)** :
  - `00-DEMARRAGE.md` : `770ac875f899...`
  - `Cahier-des-charges-tiny-eco-fr.md` : `8bfecd103e9e...`
  - `REPRISE.md` : `9fbb6a327888...`
  - `cas-fr.jsonl` : `d931a335b41a...` (importé dans `tests/fixtures/cas-fr.jsonl`)
  - `experiences.json` : `6b78ab426539...` (importé dans `configs/experiences.json`)
  - `manifest.example.jsonl` : `d6e87517274a...` (importé dans `tests/fixtures/manifest.example.jsonl`)
  - `preflight.py` : `b3872804ffe9...` (copié dans `scripts/preflight.py`)
  - `suivi.csv` : `5ea16bb1e330...` (suivi à jour dans `docs/suivi.csv`)
- **État du backlog (`docs/suivi.csv`)** :
  - **FAIT** : `S00` (inventaire/branche), `S01` (normalisation `fr-v1` + scorer), `S02` (partitions/provenance/isolation), `S03` (Reader Unicode + trie + annexe `context_ids.u16le`), `S04` (SIMD WASM 256 & 384 + compteurs de repli), `S05` (diagnostic N-best + oracle monotone).
  - **PARTIEL (outillage + tests synthétiques validés, données/poids externes manquants)** : `S06` (étude tokenizer), `S07` (lexique FR & C0), `S08` (C32), `S11` (chargeur transfert acoustique), `S12` (extracteur PCA/KD Granite).
  - **À FAIRE** : `S13` (pilote 5–10 h) à `S34`.

## 2. Versions, matériel, dépendances et espace libre

- **Machine détectée** : Apple M5 Pro, 15 cœurs CPU, 24 Go RAM (`25769803776` octets), `macOS-27.3.1-arm64` (Darwin 27.3.0)
- **Espace disque libre** : `278.7 Go`
- **Environnement Python (`.venv`)** : CPython `3.12.16` (créé via `uv`), `torch==2.16.0`, `numpy==2.6.0`, `onnx==1.24.0`, `onnxruntime==1.32.0`, `sentencepiece==0.2.3`, `pyarrow==27.0.0`, `soundfile==0.14.0`, `scipy==1.18.1`, `rapidfuzz==4.0.1`
- **Node.js / npm** : Node `v26.15.0`, npm `11.21.3` (`node_modules/` non installé : tests unitaires FR hors ligne sans dépendance externe)
- **Chaîne WASM SIMD128 utilisée** :
  - Compilateur : `Homebrew clang version 23.1.7` (`/opt/homebrew/opt/llvm/bin/clang`)
  - Éditeur de liens : `LLD 23.1.5` (`wasm-ld` issu de la toolchain rustup locale)
  - Drapeaux : `--target=wasm32 -msimd128 -O3 -ffp-contract=off -fno-fast-math`
- **Outils et actifs absents (notés honnêtement, non téléchargés)** :
  - `lmplz`, `build_binary` (KenLM CLI) : absents
  - `espeak-ng` (phonétiseur PER optionnel) : absent
  - `ffmpeg` : absent
  - `tiny-eco/` (poids anglais amont pour `npm run check` et transfert réel S1.1) : absent
  - Corpus audio FR autorisés (MLS / Common Voice / VoxPopuli) et enseignant Granite : absents

## 3. Modifications, décisions et preuves

### S0.1 · Normalisation `fr-v1`, scorer et étanchéité des partitions
- **Contrat `fr-v1`** : implémenté en parité exacte Python (`src/tiny_eco/text_fr.py`) et JavaScript (`js/text_fr.mjs`), sans modifier `src/tiny_eco/text.py` (voie anglaise préservée).
  - Preuve TDD **rouge → verte** : 1re exécution en échec (`PY_EXIT=1`, `JS_EXIT=1`), puis 28/28 cas `cas-fr.jsonl` verts en Python et JS, parité croisée Python↔JS exacte, idempotence canonique, NFD/NFC, clitiques successifs, refus explicite sans suppression silencieuse des lettres inconnues (`REVIEW`), compteurs de rejet par motif/corpus/partition (`rejected_without_reason = 0`).
- **Scorer FR** (`src/tiny_eco/scoring_fr.py`) : distances S/D/I vérifiées à la main, WER micro + par corpus + macro non pondéré, CER NFC avec convention d’espaces déclarée, fausses détections par heure de silence, WER orthographique vs lexical sans injection de tirets + coût des tirets, sous-scores par étiquette, diagnostic multi-références, `oracle_wer`, et PER honnête en cas d’absence d’`espeak-ng`.
- **Partitions et provenance** (`src/tiny_eco/partitions.py`, `train/prepare.py`, `train/train_encoder.py`, `train/eval_sealed.py`) :
  - Routage strict avant lecture du texte : `train` → train, `dev`/`validation`/`valid` → dev (`NAME-dev`), `test` → isolé (`--test-out` ou `NAME-test`), splits absents/inconnus rejetés par `ValueError` sauf `--default-split train` explicite.
  - Détection de fuites (SHA-256 audio, chevauchement d’enregistrement `[start_ms, end_ms]`, collision locuteur sans jamais regrouper `speaker_id=None`, empreintes 8-grammes SHA-256).
  - `train/train_encoder.py` refuse désormais `--test` (redirige vers `train/eval_sealed.py`) et ne journalise plus les références dev par défaut (`--show-dev-examples 0`).
  - `train/eval_sealed.py` crée un rapport immuable avec empreintes SHA-256 (poids, tokenizer, scorer, manifeste, splits) et refuse tout écrasement sur un même chemin de ronde.

### S0.2 · Reader Unicode, SIMD 256/384 et N-best
- **Contexte et trie** (`js/word_context.mjs`, `js/listhead.mjs`, `js/live_prefix.mjs`, `context/table.py`, `context/build_table.py`, `context/build_context_ids.py`) :
  - Correction de la recherche binaire en octets UTF-8 NFC dans `js/word_context.mjs` (parité 8/8 NFC + NFD + préfixes stricts + dernier ID `V-1` + BOS dynamique sur mini-table réelle `ECOCTX01` construite par Python).
  - **Bugs amont corrigés dans `context/build_table.py`** : (1) incompatibilité `multiprocessing.Pool` (`spawn` sur macOS) sur les variables globales `IDS/BKEY/TKEY` de `count()` ; (2) `choose()` comptait `len(w)` (caractères) au lieu de `len(w.encode("utf-8"))` (octets), ce qui aurait sous-estimé la taille disque en français ; (3) support NFC + clés ARPA majuscules/minuscules + `--cap`.
  - Annexe optionnelle `context_ids.u16le` (`words.tsv.gz` strictement conservé à 2 colonnes, doublons interdits, `65535` = absent, un mot connu du trie mais absent de la table reste lexicalement connu `off=0` et applique le backoff C0 `(-1, -1)`).
  - **Benchmark synthétique (20 000 mots lexique, 12 000 mots table, 100 000 requêtes, `scripts/bench_context_lookup.mjs`)** :
    - Mémoire trie sans annexe : `1 703 936` octets ; avec annexe : `1 835 008` octets (`+131 072` octets RAM, `40 000` octets fichier).
    - Initialisation : `5.00 ms` (direct) vs `4.21 ms` (annexe).
    - Temps de recherche par mot : `166.3 ns` (UTF-8 froid), `69.5 ns` (UTF-8 + cache `Map`), `5.9 ns` (annexe `u16le`).
- **SIMD 256 et 384** (`js/head_projection.c`, `js/head_projection.mjs`, `scripts/build_wasm.sh`, `js/head_projection_256.wasm`, `js/head_projection_384.wasm`, `js/head_projection.manifest.json`, `js/tiny-eco.mjs`, `web/public/worker.js`, `web/fetch_assets.sh`) :
  - ABI v2 exportant `abi_version`, `row_size`, `hidden_size`, `vocab_size`, `shortlist_cap`, vérifiés **avant la première copie de poids**.
  - Empreintes SHA-256 :
    - `js/head_projection_256.wasm` (1 446 octets) : `baf41b76eadbf9a8c4e23a091a271d9c82b7ae83d3e8a97b79dec21f43c64128`
    - `js/head_projection_384.wasm` (1 446 octets) : `413bd56d579013ae855489be1ae3ce7ce0a5aee3177b01f029cd3c54fbc7ff13`
  - Parité numérique `<= 1e-13` (ordre d’accumulation binary64 conservé) sur `V=256` et `V=384`, ID `V-1`, longueurs `1, 4, 12, 13, 16` (chemin SIMD vérifié) et `17` (repli scalaire explicite `shortlist_overflow` sans troncature), refus de couple module/vocabulaire incohérent avant copie, et rejet `RangeError` des IDs hors `[0, V)`.
- **Diagnostic N-best** (`js/live_prefix.mjs`, `js/file_prefix.mjs`, `js/tiny-eco.mjs`, `read.mjs`) :
  - Option `--nbest K` (plus `--beam`, `--shortlist`, `--profile core|standard`, `--no-simd`) en sortie JSON dédiée.
  - Top-1 strictement identique au mode normal, déduplication post-restitution, scores + composantes + compteurs de pruning, monotonicité `oracle@32 <= oracle@8 <= top1` vérifiée sur liste fixe ordonnée.

### S0.3 & préparation S1 hors GPU
- **Audit et suppression des hypothèses `V=256` / `bpe256.model` / ASCII** : `src/tiny_eco/head.py` (dimensions inférées depuis `ctc`), `train/common.py`, `train/train_head.py`, `train/train_encoder.py` (`--tokenizer`), `train/export.py` (export autonome FR `--profile core|standard` + métadonnées SIMD + SHA-256), `context/screen_sources.py` (`--lang fr`).
- **Tokenizers S0.3** (`train/study_tokenizers.py`) : entraîne BPE/Unigram `256/384` avec `normalization_rule_name="identity"`, `pad_id=0`, `unk_id=1`, `bos/eos=-1`, contrôle `▁`, élisions, aller-retour, faisabilité `T40 = ceil(n/4)` (T80 purement descriptif), nommage `{algo}{vocab}-{sha8}.model`. Validé sur données synthétiques (`synthetic_smoke_only=true`, aucun choix scientifique déduit).
- **Lexique FR & C0/C0-reduced/C32** (`context/build_fr_lexicon.py`, `context/c32_classes.py`) : lexique 2 colonnes non rempli artificiellement, table versionnée `c32-fr-v1` (28 classes `<= 32`), contrôle C0-reduced (`cap=65502`), survie des pseudo-symboles dans `build_table.py`, interdiction d’émission textuelle, vérification manuelle des cas « les ornithorynques nagent », forme ambiguë « porte », deux mots rares successifs, et absence de double comptage unigramme dans le Reader.
- **Préparation S1.1 & S1.2** (`src/tiny_eco/transfer.py`, `train/extract_granite_kd.py`) : `--transfer-from` mutuellement exclusif avec `--init-from`/`--resume`, liste autorisée acoustique, réinitialisation systématique de `self.head`, vérification `selfcond` à contribution initiale nulle, LR uniforme ou différencié conservant les ratios, PCA 256-D française + quantification uint8 (`128 -> 0.0`) + contrôle saturation `< 0.5%` + vérification contrat disque `.t8.u8`/`.t16.u8`/`.index.json`.

## 4. Commandes exactes, codes de sortie et résultats

| Commande | Code sortie | Résultat |
|---|---:|---|
| `python3 scripts/preflight.py .` | `0` | Inventaire conforme, 0 fichier manquant, `english_card: false` |
| `.venv/bin/python -m unittest discover -s tests -p 'test_*.py'` (avant implémentation S0.1) | `1` | **ROUGE attendu** (3 erreurs d’import) |
| `npm run check:fr` (avant implémentation S0.1) | `1` | **ROUGE attendu** (1 échec d’import) |
| `bash scripts/build_wasm.sh` | `0` | `head_projection_256.wasm` (1 446 B) et `head_projection_384.wasm` (1 446 B) compilés |
| `.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v` | `0` | **33/33 tests réussis** (0 échec, 0 ignoré) |
| `npm run check:fr` | `0` | **11/11 tests réussis** (0 échec, 0 ignoré) |
| `node scripts/bench_context_lookup.mjs` | `0` | Benchmark synthétique exécuté (5,9 ns annexe vs 69,5 ns UTF-8 caché) |
| `npm run check` | `1` | **NON EXÉCUTÉ (prérequis absent)** : `ENOENT: tiny-eco/model.json` (modèle anglais amont non téléchargé) |

## 5. Résultats dev, coûts et test scellé

- **Résultats dev FR** : aucun (aucun modèle acoustique FR entraîné, aucun corpus audio FR monté ; aucun résultat inventé).
- **Coût réel engagé** : `0 €` (aucune ressource payante provisionnée ; `execution_enabled: false`, `budget_paid_approved: null` dans `configs/experiences.json`).
- **Test scellé** : toujours isolé. Aucune ronde réelle exécutée.

## 6. Blocages, prochaine action et critère de sortie

- **Prérequis externes manquants pour la suite** :
  1. Modèle anglais amont dans `tiny-eco/` (débloque `npm run check` et l’inspection des clés réelles `tiny-eco.pt` pour S1.1).
  2. Corpus audio/texte français autorisés avec preuves de licence (MLS FR / Common Voice FR / VoxPopuli FR) pour exécuter l’étude S0.3 sur données réelles puis le pilote S1.3 (5–10 h).
  3. Binaires KenLM (`lmplz`, `build_binary`) pour construire les tables C0/C0-reduced/C32 réelles sur corpus FR.
  4. `npm install` (installation locale d’`onnxruntime-web`) pour exécuter `read.mjs` et la démo web hors ligne.
- **Prochaine commande vérifiable** :
  ```bash
  .venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v && npm run check:fr
  ```
- **Critère de sortie de la prochaine étape** : dès montage des actifs anglais (`tiny-eco/`) et d’un premier lot FR autorisé (5–10 h avec manifeste vérifié), obtenir `npm run check` vert, exécuter `train/study_tokenizers.py` sur le lot train FR réel, inspecter les clés réelles de `tiny-eco/tiny-eco.pt` via `src/tiny_eco/transfer.py`, puis lancer le surapprentissage contrôlé 16–32 exemples (S1.3 étape 1).
