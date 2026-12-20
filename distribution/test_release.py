"""Offline consistency, reproduction and damaged-download checks for the combined release."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import build_kit
import check_public
import check_runtimes
from verify_release import digest, verify, verify_index


HERE = Path(__file__).resolve().parent
ZIP = HERE / build_kit.KIT


def record(name):
    return json.loads((HERE / "evidence" / (name + ".json")).read_bytes())


class ReleaseTests(unittest.TestCase):
    def test_cross_repository_inventories(self):
        raw = (HERE / "release-index.json").read_bytes()
        files = verify_index(raw, check_public.PIN, "release")
        index = json.loads(raw)
        self.assertEqual(index["repository"], check_public.REPO)
        self.assertEqual(index["git_commit"], build_kit.SOURCE)
        self.assertEqual(files[ZIP.name], digest(ZIP.read_bytes()))
        self.assertEqual(files["kit-index.json"]["sha256"], check_runtimes.PIN)
        downloaded = record("public-downloads")
        self.assertEqual(downloaded["index"], digest(raw))
        self.assertEqual(downloaded["revision"], check_public.REV)
        self.assertEqual(downloaded["git_commit"], build_kit.SOURCE)
        self.assertEqual(downloaded["files"], len(files) + 1)
        self.assertEqual(downloaded["bytes"], sum(f["bytes"] for f in files.values()) + len(raw))
        self.assertEqual(downloaded["kit"], verify(ZIP, check_runtimes.PIN))
        self.assertEqual(downloaded["source"]["members"], index["source_files"])
        runtime = record("public-runtimes")
        self.assertEqual(runtime["kit"], files[ZIP.name])
        self.assertEqual(runtime["index"], downloaded["kit"])
        self.assertEqual(len(runtime["jobs"]), 10)
        self.assertTrue(all(job["exit"] == 0 for job in runtime["jobs"]))
        views = record("public-viewers")
        self.assertEqual(views["revision"], check_public.REV)
        self.assertEqual(views["files"], {k[8:]: v["sha256"] for k, v in files.items()
                                         if k.startswith("viewers/")})
        for name in ("ancestry", "clean-ui", "navigation"):
            p = "evidence/" + name + ".json"
            self.assertEqual(files[p], digest((HERE / p).read_bytes()))

    def test_reproduction_from_exported_assets(self):
        raw = (HERE / "kit-index.json").read_bytes()
        data = json.loads(raw)
        self.assertEqual(sha256(raw).hexdigest(), check_runtimes.PIN)
        hub = json.loads((HERE / "release-index.json").read_bytes())
        with TemporaryDirectory() as tmp:
            result = build_kit.assemble(Path(tmp))
            # A different zlib may produce a different compressed representation.
            self.assertEqual(result["contents"], verify(ZIP, check_runtimes.PIN))
        self.assertEqual(data["model_inference_bytes"], hub["model_inference_bytes"])
        self.assertEqual(len(data["model_inference_bytes"]), 15)
        self.assertEqual(sum(key.endswith(".zip") for key in data["files"]), 8)
        for key, item in data["files"].items():
            self.assertEqual(item, hub["files"][key], key)

    def test_reject_changed_files_and_missing_files(self):
        with TemporaryDirectory() as tmp, ZipFile(ZIP) as source:
            root = Path(tmp)
            verify(ZIP, check_runtimes.PIN)
            source.extractall(root)
            self.assertEqual(verify(root, check_runtimes.PIN), verify(ZIP, check_runtimes.PIN))
            path = root / "models" / "AXIOM-GATE-6789" / "rank.exg"
            raw = path.read_bytes()
            path.write_bytes(bytes([raw[0] ^ 1]) + raw[1:])
            with self.assertRaises(ValueError):
                verify(root, check_runtimes.PIN)
            path.unlink()
            with self.assertRaises(FileNotFoundError):
                verify(root, check_runtimes.PIN)

    def test_reject_wrong_digest_and_extra_members(self):
        with self.assertRaises(ValueError):
            verify(ZIP, "0" * 64)
        with TemporaryDirectory() as tmp:
            copy = Path(tmp) / "extra.zip"
            copy.write_bytes(ZIP.read_bytes())
            with ZipFile(copy, "a") as z:
                z.writestr("unexpected.txt", b"test")
            with self.assertRaises(ValueError):
                verify(copy, check_runtimes.PIN)

    def test_reject_ambiguous_or_traversing_paths(self):
        for names in (["../unexpected"], ["C:/outside"], ["a\\b"], ["a/b", "a/B"]):
            with self.subTest(names=names):
                raw = json.dumps({"format": "axiom-kit-v1",
                                  "files": {k: digest(b"a") for k in names}}).encode()
                with self.assertRaises(ValueError):
                    verify_index(raw, None, "kit")


if __name__ == "__main__":
    unittest.main()
