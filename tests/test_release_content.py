import json

import pytest

from scripts import check_research as replay


def test_only_explicit_historical_bytes_are_accepted(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "ROOT", tmp_path)
    path = tmp_path/"reports/topology.json"
    path.parent.mkdir()
    index = tmp_path/"index.json"
    content = b'{"example": true}\n'
    lf, crlf = replay.legacy_choices(content)

    def record():
        name = path.relative_to(tmp_path).as_posix()
        index.write_text(json.dumps({"format": replay.ALGORITHM, "files": {name: lf},
                         "original_crlf_copies": {name: crlf}, "historical_source_differences": []}))

    record()
    path.write_bytes(content)
    replay.validate(index)
    path.write_bytes(content.replace(b"\n", b"\r\n"))
    replay.validate(index)
    path.write_bytes(b'{"example":false}\r\n')
    with pytest.raises(ValueError):
        replay.validate(index)
    path = tmp_path/"reports/other.json"
    record()
    path.write_bytes(content.replace(b"\n", b"\r\n"))
    with pytest.raises(ValueError):
        replay.validate(index)
    with pytest.raises(ValueError):
        replay.legacy_choices(path.read_bytes())
