# État de reprise · tiny-eco-fr (`docs/HANDOFF.md`)

## 1. Horodatage, branche, état local et backlog

- **Horodatage** : 2026-12-30T03:45+02:00
- **Branche locale** : `fr/sprint-0` (issue de la référence amont figée `9d499f0dcae6baa8b4cc1daad56de899dbe7735f`)
- **Étude des sources FR** : [DATA_SOURCES_FR.md](DATA_SOURCES_FR.md) et registre [configs/data_sources_fr.json](../configs/data_sources_fr.json)
- **État du backlog (`docs/suivi.csv`)** :
  - **FAIT** : `S00`, `S01`, `S02`, `S03`, `S04`, `S05`, `S11`, **`S12` (Granite 5.0 470M TurboCTC réel : hooks vérifiés, PCA 256-D FR streaming sans `.npy`, extraction KD `t8/t16` sur 9 h et 44,5 h multi-domaines, saturation `0,069 % / 0,075 %` ≤ `0,5 %`)**, **`S13` (cycle pilote complet 9 h + export FP32/FP16 + QA Node/Chrome 159)**.
  - **FAIT sur pilote réel 9 h** : `S06`, `S07`, `S08` (`c32-fr-v2` reconstruit et vérifié).
  - **EN COURS (`S21` — 44,5 h multi-domaines validés)** : pipeline streaming disque-sûr opérationnel (`--compact` `.mel.u8` + KD Granite à la volée + suppression immédiate des Parquets bruts + filtres chapitres corrompus & fuites 8-grammes), matrice 9 h `E0–E3` et matrice 44,5 h `E1` vs `E3` exécutées sur 3 domaines dev indépendants, paquet 44,5 h `E3` exporté (`23,52 Mo` FP16) et validé Node + Chrome 159.

## 2. Versions, matériel et discipline disque

- **Machine** : Apple M5 Pro, 15 cœurs CPU, 24 Go RAM, `macOS-27.3.1-arm64`, PyTorch `2.16.0` MPS (`transformers==5.27.1`, `torchaudio==2.11.1`, `kenlm==0.2.0`, `onnxruntime==1.32.0`, `onnxruntime-web@1.31.1`, Chrome `159.0.8154.113`).
- **Empreinte disque (impératif strict respecté)** :
  - **Espace libre conservé** : **`~247 GiB` libres** sur `460 GiB` (aucune saturation ; garde-fous durs `--min-free-gb 150` et `--max-feats-gb` avec réservation préalable avant chaque fragment).
  - **Codec `.mel.u8` vérifié (`reports/s13_pilot/mel_u8_parity.json`, 50 clips `mlsdev-dev`)** : `MAE = 0,0357`, `max_err = 0,0781`, dérive WER **`-0,040 pt`** (`60,356 % → 60,316 %`) pour **50 % d’économie disque** (`28,8 Mo/h`).
  - **Streaming shard-par-shard (`scripts/stream_prepare_s2.py`)** : `4,54 Go` de Parquets bruts (`MLS` + `VoxPopuli`) téléchargés un par un dans un dossier temporaire sur le même volume et **supprimés immédiatement** (`0 o` d’audio brut conservé). `feats/s2_fr/` occupe seulement **`2,28 GiB`** pour `44,5 h` train + `4,28 h` dev + KD Granite complet.
  - **Actifs locaux (hors Git)** : `data/teachers/granite5/` (`904 Mo`, Apache-2.0, `b8e0718e5b6d`, SHA-256 `5b569c37...` vérifié, `4 Ko` dans `~/.cache/huggingface`), `feats/pilot/` (`1,3 Go`), `feats/s2_fr/` (`2,3 Go`), `runs/s13_pilot_final/` & `runs/s21_45h_final/` (`~200 Mo`).

## 3. Preuves scientifiques S1.2 et S2.1 (44,5 h multi-domaines)

### 3.1 Audit réel Granite 5.0 470M TurboCTC (`S1.2`)
- **Révision figée & vérifiée** : `ibm-granite/granite-speech-5.0-470m-turboctc@b8e0718e5b6d70b2e079add8a07c7689c95b89f1` (Apache-2.0, `model.safetensors` SHA-256 `5b569c3744c42a9172ac976881539926b66176d03fbaaa3c51b5d2960067f6fc`, rejet automatique si empreinte différente).
- **Indexation des couches vérifiée par forward hooks** : `encoder.layers[7]` === `hidden_states[8]` (`diff = 0.0`) et `encoder.layers[15]` === `hidden_states[16]` (`diff = 0.0`), alignement exact `T_teacher = floor(n_mel / 8)` (`125 = 1001 // 8`).
- **Zéro padding** : extraction à `batch_size = 1` en `float16` sur MPS (`min_cos >= 0,999990` vs `float32`, vitesse réelle **`322×` à `560×` RTFx**).
- **PCA 256-D FR streaming (`OnlinePCA`, zéro dump `.npy`, `reports/s12_granite/pca_fit.json`)** : ajustée sur `4,50 h` (`202 139` frames, `56 s`) → variance expliquée **`78,48 %`** (couche 8) et **`82,34 %`** (couche 16).
- **Extraction KD `mls9h_clean` (`reports/s12_granite/kd_extract_mls9h.json`)** : `100 s`, `2 153/2 153` clips (`100 %` couverture, `401 743` lignes contiguës), saturation **`0,0689 %`** (couche 8) et **`0,0748 %`** (couche 16) — **~7× sous le plafond `0,5 %`**.

### 3.2 Matrice appariée 9 h (`E0–E3`) et constat `kd_opt`
- Sur `mls9h_clean` (`600` pas/bras, `seed=101`, `reports/s12_granite/pilot_e0_e3_s101.json`) :
  - `E0` (à froid) : `100,0 %` MLS / `100,0 %` FLEURS (`600` pas insuffisants à froid)
  - `E1` (transfert EN) : **`58,52 %`** MLS / **`73,33 %`** FLEURS (`-41,48` / `-26,67 pts`)
  - `E2` (à froid + KD) : `99,93 %` MLS / `100,0 %` FLEURS (perte KD `1,387 → 1,302`)
  - `E3` (transfert EN + KD avant réglage `kd_opt 3×`) : `59,06 %` MLS / `73,43 %` FLEURS (`+0,54` / `+0,10 pt` car les têtes `kd_heads` aléatoires tournaient à `1×` LR).
- **Correctif appliqué (`train/train_encoder.py`)** : sous `--lr-mode differentiated`, `kd_opt` reçoit le multiplicateur `3,0×` (comme la tête CTC fraîche), préservé à la reprise.

### 3.3 Expérience multi-domaines `44,5 h` (`MLS` + `VoxPopuli`, `E1` vs `E3`, 3 domaines dev)
- **Corpus streamé (`feats/s2_fr/`, `2,28 GiB` total)** : `mls_fr_s00` (`31,37 h`, `7 545` clips, `50` fuites 8-grammes retirées) + `voxpopuli_fr_s00` (`13,13 h`, `4 927` clips, `57` fuites 8-grammes retirées, poids `2×` au training) + `voxpopuli_dev_00-dev` (`4,28 h`, `1 548` clips Parlement européen).
- **Résultats appariés `1 500` pas (`seed=101`, `reports/s21_multidomain/e1_vs_e3_45h_s101.json`, CTC glouton pur)** :

| Domaine dev indépendant | E1 (Transfert EN seul, `11,9 min`) | **E3 (Transfert EN + KD Granite, `11,6 min`)** | **Gain KD (`E3 − E1`)** |
|---|---:|---:|---:|
| `mlsdev-dev` (audiobooks) | `48,55 %` | **`47,05 %`** | **`−1,50 pt`** |
| `fleursval-dev` (domaine inconnu) | `61,29 %` | **`59,52 %`** | **`−1,77 pt`** |
| `voxpopuli_dev_00-dev` (Parlement UE) | `39,52 %` | **`38,01 %`** | **`−1,51 pt`** |
| **Macro 3 domaines** | **`49,79 %`** | **`48,19 %`** | **`−1,59 pt`** |

- **Packaging complet `E3` 44,5 h (`runs/s21_45h_final/`)** :
  - Lexique multi-domaines (`22 546` formes, couverture dev 3 domaines `93,91 %` occ. / `64,89 %` types) + table `C0` (`2,81 Mo`, `100 %` des paires/triples conservés) + annexe `context_c0_ids.u16le` (`22 546/22 546`).
  - Tête 2 pièces (`300` pas, check WER `26,08 % → 25,84 %` MLS / `32,41 % → 31,48 %` VoxPopuli) + attention locale (`64` pas, perte/pièce `0,639 → 0,618`).
  - Export FR autonome FP32 (`39,59 Mo`, diff PyTorch `1,05e-4`) + **FP16 (`20,02 Mo`, diff FP32 `0,0464`)** → paquet complet **`23,52 Mo` (≤ `35 Mo`)**.
  - **QA Node (`reports/s21_multidomain/node_qa_45h.json`)** : `ok: true`, `48–58×` RTFx, `SIMD === scalaire` fichier et live.
  - **QA Chrome 159 (`reports/s21_multidomain/browser_qa_45h.json`)** : `ok: true`, **`34/34`** requêtes locales, **`externalRequests = []`**, `consoleErrors = []`.

### 3.4 Relectures externes (Codex #1, #2, #3 + Claude Code Opus xhigh)
- **Codex #1 (15 constats)**, **Codex #2 (10 constats)**, **Claude Code Opus xhigh (4 P2 + P3)**, et **Codex #3 sur S1.2/S2.1 (15 constats : 3 P1, 11 P2, 1 P3)** : **100 % des constats P1/P2 corrigés et couverts par tests** (notamment : vérification SHA-256 du teacher Granite Apache-2.0, garde-fous `--overwrite` et couverture KD stricte dans `run_paired_e0_e3.py`, réservation disque préalable + staging même volume + empreintes dev fraîchement extraites + copie/validation `teacher_pca.npz` dans `stream_prepare_s2.py`, refus format `.mel.u8`/`.mel.f16` ambigu, NFC dans le scan chapitres corrompus, `lr_mult` KD restauré à la reprise).

## 4. Commandes de recette exactes

| Commande | Code sortie | Résultat |
|---|---:|---|
| `.venv/bin/python -m unittest discover -s tests -p 'test_*.py' -v` | `0` | **46/46 tests réussis** |
| `npm run check:fr` | `0` | **16/16 tests réussis** |
| `npm run check` | `0` | **`ALL SAME`** (274 lookups, 331 log-mel, 26/26 `.ecv`) |
| `node scripts/verify_node_fr.mjs --model runs/s21_45h_final --qa-dir data/pilot_qa --out reports/s21_multidomain/node_qa_45h.json` | `0` | `ok: true` (`23,52 Mo` FP16 standard, `48–58×` RTFx) |
| `node scripts/verify_browser_chrome.mjs --model runs/s21_45h_final --qa-dir data/pilot_qa --out reports/s21_multidomain/browser_qa_45h.json` | `0` | `ok: true` (`34/34` locales, `0` externe, `0` erreur console) |

## 5. Coûts, test scellé et prochaine action

- **Coût réel engagé** : `0 €`.
- **Test scellé** : strictement isolé (aucun split `test` téléchargé ni monté).
- **Prochaine étape (`S2.1` → `200 h` & `S2.2` ablations)** :
  1. Étendre `feats/s2_fr/` en streaming de `44,5 h` à `~180–200 h` (`MLS` + `VoxPopuli` + éventuellement `Common Voice FR` via MDC si compte fourni), coût disque total **`~10,4 GiB`** (`> 235 GiB` libres), puis réajuster `teacher_pca.npz` multi-domaines sur 20 h stratifiées.
  2. Lancer la matrice `S2.1` complète (`E1` / `E3` + `E0` / `E2` sur budget complet) et les ablations **`S2.2`** (`BPE-256` vs `BPE-384` vs `Unigram-384`, `C0` vs `C0-reduced` vs `C32`, `Oracle@8/@32`).
