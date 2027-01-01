import hashlib
import os
import sys
import tarfile
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts" / "colab"))
import p4_prepare as prep


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestColabPrepare(unittest.TestCase):
    """The parallel Drive loader must restore an archive exactly, or fail."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.out = self.tmp / "out"
        self.out.mkdir()
        for name, value in (("CHUNK", 1 << 16), ("FEATS", self.out), ("say", lambda *a: None)):
            patcher = mock.patch.object(prep, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.src = self.tmp / "src" / "s2_fr"
        self.src.mkdir(parents=True)
        sizes = {"empty.bin": 0, "one.bin": 1, "chunk.bin": 1 << 16, "over.bin": (1 << 16) + 1,
                 "big.bin": 9 * (1 << 16) - 7, "n" * 120 + ".bin": 4321, "x.provenance.jsonl": 50}
        for name, size in sizes.items():
            (self.src / name).write_bytes(os.urandom(size))
        os.symlink("one.bin", self.src / "link.model")
        os.link(self.src / "over.bin", self.src / "zz_hard.bin")
        self.tar = self.tmp / "a.tar"
        with tarfile.open(self.tar, "w") as tf:
            tf.add(self.src, "s2_fr")

    def load(self, path):
        with ThreadPoolExecutor(8) as pool:
            prep.load_tar(pool, path)

    def test_archive_is_restored_byte_for_byte(self):
        self.load(self.tar)
        got = {p.name: digest(p) for p in (self.out / "s2_fr").iterdir()}
        want = {p.name: digest(p) for p in self.src.iterdir() if not p.name.endswith(".provenance.jsonl")}
        self.assertEqual(got, want)

    def test_truncated_archive_is_refused(self):
        cut = self.tmp / "cut.tar"
        cut.write_bytes(self.tar.read_bytes()[: 5 * (1 << 16)])
        with self.assertRaises((OSError, tarfile.TarError)):
            self.load(cut)

    def test_launcher_never_deletes_a_checkpoint(self):
        source = (ROOT / "scripts" / "colab" / "run_p4_part_b.py").read_text(encoding="utf-8")
        for call in ("unlink", "rmtree", "os.remove"):
            self.assertNotIn(call, source)


if __name__ == "__main__":
    unittest.main()
