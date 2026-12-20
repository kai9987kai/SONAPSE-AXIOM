import io
import json
from zipfile import ZipFile
from unittest.mock import Mock

import pytest

from axiom.runtime import ROOT
from axiom.server import Handler
from scripts.package_lab import MANIFEST, NAME, MODELS, contents, fingerprint
from scripts.verify_lab_folder import verify


def test_archive_all_assets_and_sample_expectations():
    folder = ROOT/"exports"
    metadata = json.loads((folder/MANIFEST).read_bytes())
    raw = (folder/NAME).read_bytes()
    assert fingerprint(raw) == {key: metadata[key] for key in ("bytes", "sha256")}
    files = contents()
    assert all(metadata["models"][m] < 5000 for m in MODELS)
    with ZipFile(io.BytesIO(raw)) as archive:
        assert archive.namelist() == sorted(files)
        for key, data in files.items():
            assert archive.read(key) == data


def test_folder_changed_file_rejected(tmp_path):
    target = tmp_path/"example.txt"
    target.write_bytes(b"test")
    manifest = {"format": "axiom-lab-windows-v1", "files": {"example.txt": fingerprint(b"test")}}
    (tmp_path/"manifest.json").write_text(json.dumps(manifest), encoding="ascii")
    assert verify(tmp_path) == 1
    target.write_bytes(b"edit")
    with pytest.raises(ValueError):
        verify(tmp_path)
    target.write_bytes(b"test")
    (tmp_path/"extra.txt").write_text("example", encoding="ascii")
    with pytest.raises(ValueError):
        verify(tmp_path)


def test_abandoned_browser_request_closes_only_its_connection():
    for channel in ("headers", "body"):
        handler = Mock(spec=Handler)
        handler.wfile = Mock()
        if channel == "headers":
            handler.end_headers.side_effect = ConnectionResetError()
        else:
            handler.wfile.write.side_effect = ConnectionAbortedError()
        Handler._send(handler, b"{}")
        assert handler.close_connection is True
        handler.send_response.assert_called_once_with(200)
        assert handler.wfile.write.call_count == int(channel == "body")
