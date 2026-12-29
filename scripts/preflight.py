"""Inventaire local sans réseau, dépendances Python standard uniquement."""
import json, pathlib, platform, shutil, subprocess, sys
root = pathlib.Path(sys.argv[1] if len(sys.argv)>1 else ".").resolve()
base = "9d499f0dcae6baa8b4cc1daad56de899dbe7735f"
files = "src/tiny_eco/model.py src/tiny_eco/text.py train/prepare.py train/train_encoder.py train/train_head.py train/train_attention.py train/export.py js/word_context.mjs js/listhead.mjs js/head_projection.c js/head_projection.mjs js/live_prefix.mjs context/build_table.py context/FORMAT.md spec/READER.md package.json".split()
def git(*args):
    if not root.is_dir() or not shutil.which("git"):
        return None
    r = subprocess.run(["git", "-C", str(root), *args],capture_output=True,text=True)
    return r.stdout.strip() if r.returncode == 0 else None
head = git("rev-parse","HEAD")
missing = [p for p in files if not (root/p).is_file()]
info = dict(root=str(root), platform=platform.platform(),python=platform.python_version(),
    upstream=base,head=head,at_reference=base==head,missing=missing,
    tools={k:shutil.which(k) for k in "git node npm clang wasm-ld lmplz build_binary espeak-ng".split()},
    free_GB=round(shutil.disk_usage(root).free/1e9,2) if root.is_dir() else None,
    english_card=(root/"tiny-eco/model.json").is_file(),
    tracked_changes=git("status","--short","--untracked-files=no"))
print(json.dumps(info,ensure_ascii=False,indent=2))
sys.exit(2 if missing or not head or sys.version_info<(3,10) else 0)
