# État de reprise · tiny-eco-fr (`docs/HANDOFF.md`)

## 1. Horodatage, branche, état local et backlog

- **Horodatage** : 2026-12-30T21:45+02:00
- **Branche locale** : `fr/sprint-0` (issue de la référence amont figée `9d499f0dcae6baa8b4cc1daad56de899dbe7735f`)
- **Étude des sources FR** : [DATA_SOURCES_FR.md](DATA_SOURCES_FR.md) et registre [configs/data_sources_fr.json](../configs/data_sources_fr.json)
- **Plan d’action v2 validé (Codex + Carbon + Claude Code Opus xhigh)** : [ACTION_PLAN_V2.md](ACTION_PLAN_V2.md)
- **État du backlog (`docs/suivi.csv`)** :
  - **FAIT** : `S00`→`S22`, `V2P1` (`655a60f`), `V2P2` (`64062ae`), **`V2P3` (validation `GO_MVQ_KD` `1,44 Mo/h` / `−7,0 %` temps / **`15,70 %` macro full-stack dès 200 h**, `11,9 Go` anciens `.u8` purgés, `460,03 h` YODAS-Granary FR `CER ≤ 5 %` auditées et stockées sur Drive `esther`, audit Codex P0/P1/P2 intégralement corrigé, `59/59` tests Py + `22/22` tests JS + `npm run check` verts)**.
  - **EN COURS (`V2P4`)** : `U5` (`13,27 M`, INT8 `14,28 Mo`, **`118,6–134,8×` RTFx**) et `Cisaille` (`13,36 M`, INT8 `14,48 Mo`, `88,7–102,8×`) qualifiés bout-en-bout (`export.py --ctc-only --fp16 --int8`, diff `2e-6`, `0` fuite `ipa_head`). Archives Phase 4 pré-filtrées `0` fuite prêtes (`runs/s2_fr_clean_mvq.tar` `7,21 Go` + `runs/s3_cv_fr_clean_mvq.tar` `9,81 Go`) pour entraînement `600 h` sur Colab L4 `bf16`.

## 2. Versions, matériel et discipline disque

- **Machine** : Apple M5 Pro, 15 cœurs CPU, 24 Go RAM unifiée, `macOS-27.3.1-arm64`, PyTorch `2.16.0` MPS (`transformers==5.27.1`, `torchaudio==2.11.1`, `kenlm==0.2.0`, `onnxruntime==1.32.0`, `onnxruntime-web@1.31.1`, Chrome `159.0.8154.113`).
- **Stabilité MPS** : `torch.mps.empty_cache()` périodique dans `train/{train_encoder,train_head,train_attention}.py` + `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.72` / `LOW=0.55` → **`1,4 min / 200 pas`** (`batch_frames=40000`), zéro dérive swap.
- **Empreinte disque (impératif strict respecté)** :
  - **Espace libre conservé** : **`224 GiB` libres** sur `460 GiB` (`52 %` libres).
  - **Traçabilité de nettoyage en fin de projet** : [DISK_INVENTORY.json](DISK_INVENTORY.json), [DISK_CLEANUP_LOG.jsonl](DISK_CLEANUP_LOG.jsonl), outil [cleanup_project_data.py](../scripts/cleanup_project_data.py). Archive brute Common Voice 28.0 (`29,34 GiB`) et zip OpenSLR 28 (`1,31 Go`) supprimés immédiatement après extraction vérifiée.
  - **Actifs locaux (hors Git)** : `feats/s2_fr/` (`10,1 GiB`, `199,74 h` train 4 domaines + `21,73 h` 6 dev + bruit OpenSLR 28 `2,5 h`), `feats/s3_cv_fr/` (`15,5 GiB`, `320 h` réserve CV28 déjà KD-extraite), `feats/pilot/` (`1,3 GiB`), `feats/sealed_test_fr/` (`0,16 GiB`, **strictement isolé et jamais évalué**), `data/teachers/granite5/` (`904 Mo`), `runs/` (`512 Mo`).

## 3. Preuves scientifiques S2 (`200 h` 4 domaines) & S2.2 (ablations)

### 3.1 Corpus S2 `199,74 h` & Réserve S3 `320 h`
- **Common Voice 28.0 FR Option 2 (`400,00 h` extraites en streaming O(1)-RAM, `0` MP3 sur disque, `0` erreur)** : `80,00 h` (`cv_fr_s00..s03`, `--accent-boost`) dans `feats/s2_fr/` + `320,00 h` (`cv_fr_s04..s19`) dans `feats/s3_cv_fr/` + `6,00 h` dev + `6,00 h` test scellé + `612 627` phrases CC0 (`data/text_fr/cv28_train_text.txt.gz`).
- **Mix S2 total (`42/42` fragments vérifiés `verify_kd_shard ok`, saturation max `0,103 % ≪ 0,5 %`)** : `80,00 h` CV28 + `63,14 h` MLS + `52,42 h` VoxPopuli + `4,18 h` VibraVox (`headset_microphone`, `clean` + `noisy`) + `2,5 h` banque bruit OpenSLR 28 (ELDA).

### 3.2 Ablations S2.2 décidées (avec bootstrap apparié par grappes)
1. **Tokenizer 200 h (`reports/s22_ablations/tokenizer_ablation_200h_s202.json`, 93 739 clips train, 6 dev = 8 054 clips / 171 967 mots)** : **`BPE-256` retenu** (`41,56 %` macro / `42,38 %` micro, `P99 (U+R)/T40 = 0,4167`, `0` unk) contre `BPE-384` (`+0,62 pp` pire, `p = 0,0`) et `Unigram-384` (`+0,62 pp` pire sur CV, `p = 0,009`).
2. **`C0` vs `C0-reduced` vs `C32` (`reports/s22_ablations/c0_vs_c32_130k_5domains.json`, `bootstrap_c0_vs_c32_130k.json`)** : `C32` vs `C0` = `+0,030 pp` (`p = 0,769` NS), aucun gain mots rares → **`C0` retenu**.
3. **Suite LM 200 h (`runs/s2_200h_lm/`)** : `131 637` formes (`98,77 %` couverture dev 6 domaines), `context_c0.bin` `9 999 960 o` (`64 965` mots, `443 796` paires, `1 350 039` triples, `0` tronqué), `context_c0_ids.u16le` vérifié.

### 3.3 Référence gelée S2 `200 h` (`runs/s2_200h_final`, `9,95 M` params)
- **Entraînement** : encodeur `E3` (`8 000` pas, KD Granite couches 8/16, transfert EN `tiny-eco`) + Stage 2a Head (`1 200` pas, `--cuts 0.5`) + Stage 3 Local Attention (`256` pas, `loss/piece 0,5537 → 0,5228`).
- **Export autonome FR** : `FP32` `39,59 Mo` (`diff PyTorch 1,51e-4`), **`FP16` `20,02 Mo`** (`diff FP32 0,0586`, bundle `31,43 Mo`), **`INT8` `14,70 Mo`** (`diff moy 0,0795`, bundle `26,1 Mo`).
- **Benchmark 6 domaines (`reports/s22_ablations/s2_200h_6domains_fp16.json`, `bootstrap_s2_200h_6domains.json`, `fr_error_diag_s2_200h.json`, `972` clips / `22 889` mots, 1-thread ORT Web WASM)** :
  - **Macro WER `head2_c0` : `21,07 %`** (micro `22,39 %`, macro CER `8,84 %`, `−8,29 pp` micro `[7,81 ; 8,75]` vs `greedy_ctc` `29,33 %`, **`63–68×` RTFx** bout-en-bout, **`103–116×`** encodeur seul).
  - Par domaine (`head2_c0` | `O@8` | `O@32` 60 clips) : `vibravox_noisy` **`16,17 %`** (`12,16 %` / `9,20 %`), `vibravox_clean` **`16,51 %`** (`12,89 %` / `10,71 %`), `voxpopuli` **`17,09 %`** (`15,09 %` / `14,28 %`), `mlsdev` **`23,53 %`** (`22,67 %` / `24,23 %`), `cv_fr` **`25,73 %`** (`20,09 %` / `10,35 %`), `fleursval` unseen **`27,38 %`** (`26,29 %` / `21,05 %`).
  - **Diagnostic phonétique FR** : même après C0 10 Mo, **homophones grammaticaux = `4,83 pp` macro** (`19,3–36,3 %` des erreurs) et **`40,2 %`** (`31,9–68,8 %`) des erreurs récupérées dans `Oracle@8` ; OOV = `2,20 pp` macro ; `head2_greedy` régresse de `+1,30 pp` micro (`p = 0,0`).
  - **Vérification `INT8` 3 domaines (`s2_200h_3domains_int8.json`)** : **`64,5–65,3×` RTFx** (`106–110×` encodeur), parité WER.
  - **QA hors ligne** : Node (`s2_200h_node_qa.json`) & Chrome 159 (`s2_200h_browser_qa.json`) **`ok: true`**, `34/34` requêtes locales, `0` requête externe, `0` erreur console, `FP16 == FP32`, `SIMD == scalaire`.

## 4. Relectures & Conseil d’architecture
- **Codex #1–#4** (56 constats P1/P2/P3) + **Claude Code Opus xhigh** : 100 % corrigés et couverts par tests.
- **Conseil v2 (Codex + Carbon + Claude Code Opus xhigh)** : consolidé en plan concret 5 phases avec portes Go/No-Go chiffrées dans [ACTION_PLAN_V2.md](ACTION_PLAN_V2.md).

## 5. Coûts, test scellé et prochaine action
- **Coût réel engagé** : `0 €`.
- **Test scellé** : `feats/sealed_test_fr/cv_fr_test-test` strictement isolé et jamais monté/évalué.
- **Prochaine action immédiate (`v2 Phase 4` sur Colab L4 `esther`)** :
  1. Finaliser l’upload sur `Mon Drive/tiny-eco-fr/` (`esther`) des 2 archives pré-filtrées `0` fuite (`runs/s2_fr_clean_mvq.tar` `7,21 Go` + `runs/s3_cv_fr_clean_mvq.tar` `9,81 Go`) puis supprimer ces 2 `.tar` locaux (`→ 203 GiB` libres sur Mac).
  2. Réserver une session L4 `esther`, déballer sur `/content/feats/v2_600h` (avec `yodas_fr_s00..s03` déjà sur Drive), passer le stress test `bf16` 20 steps sur `U5` & `Cisaille`, et lancer le duel Phase 4 (`d=160` vs `U5` vs `Cisaille`, `20k × 2` graines → `60k` + ablation IPA `40 ms`).
  3. Signer le commit Phase 3 (`git commit -S`) une fois la clé SSH disponible.
  4. **Engagement Drive `esther`** : tout est confiné dans `Mon Drive/tiny-eco-fr/` (actuellement `~14,05 Go` : `460 h` YODAS + bundle code) et inscrit dans [DISK_INVENTORY.json](DISK_INVENTORY.json) (`REMOTE_DRIVE_DELETE_AT_PROJECT_END`) pour suppression intégrale en fin de projet.
