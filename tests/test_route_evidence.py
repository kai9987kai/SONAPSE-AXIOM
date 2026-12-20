"""The paired local replay must never score a wrong order as a delivery."""
from hashlib import sha256
import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import check_navigation as nav
from scripts import deployment_report as view
from scripts import route_report as report
from scripts import route_stream as stream


def test_command_plan_is_offline_and_native_opt_in():
    options = SimpleNamespace(git=False, tests=False, full=False, cc=None, arch=None, js=False)
    commands = dict(nav.commands(options))
    assert commands["bundle"] == ["scripts.package_motion", "--check"]
    assert "native commands" not in commands and not any(k.endswith("solver") for k in commands)
    options.full, options.arch, options.js, options.cc = True, "x64", True, "gcc"
    extra = dict(nav.commands(options))
    assert extra["native commands"] == ["experiments.route_parity", "--arch", "x64", "--check"]
    assert extra["assigned solver"][-1] == "assigned"
    assert extra["neural solver"][-1] == "neural"
    assert "--cc" in extra["random phases"]


def test_recount_input_cannot_silently_change(tmp_path, monkeypatch):
    monkeypatch.setattr(nav, "ROOT", tmp_path)
    name = "original.routes"
    path = tmp_path/name
    path.write_bytes(b"123")
    inventory = {"format": "axiom-navigation-index-v1", "base": nav.BASE, "through": nav.WINDOWS,
                 "files": {name: {"bytes": 3, "sha256": sha256(b"123").hexdigest()}}, "bytes": 3}
    nav.check_files(inventory)
    path.write_bytes(b"321")
    with pytest.raises(ValueError, match=name):
        nav.check_files(inventory)


def test_missing_stream_or_overwrite_rejected(tmp_path):
    for group, number, local in [("0123", 0, 1), ("0123", 1, 0), ("6789", 161, 1),
                                 ("1234", 1, 1), ("6789", 1, 129), ("0123", True, 1)]:
        with pytest.raises(ValueError):
            stream.produce(group, number, local)
    with pytest.raises(FileExistsError):
        stream.export("0123", 1, 1, tmp_path)


def test_paired_wiring_stream_from_model():
    files, meta = stream.produce("0123", 1, 49)
    assert meta["initial_state"] == 154 and meta["open_trip"] == 49
    assert 0 < meta["different_predictions"] < 128
    assert files["drift.txt"] != files["independent.txt"]
    assert files["replay.html"].count((nav.ROOT/"dashboard/offline/check.js").read_bytes()) == 1
    assert len(files["boards.axn"].splitlines()) == 128
    for wiring in ("drift", "independent"):
        decisions = files[wiring+".predictions"].splitlines()
        lines = files[wiring+".routes"].splitlines()
        assert len(decisions) == 128 and len(lines) == 1024
        for i, arm in enumerate(report.LABELS):
            paths = [line.split() for line in lines[i::8]]
            counts = meta["scores"][wiring][arm]
            assert sum(counts.values()) == 128
            assert all(p[0].decode() == arm and p[1] == decision.split()[0]
                       for p, decision in zip(paths, decisions, strict=True))
            assert counts["delivered"] == sum(p[2] == b"1" and int(p[1]) == y
                                              for p, y in zip(paths, meta["reference_orders"], strict=True))
    # Both cases are on the same original stream, with no teacher forcing.
    assert files["drift.routes"].splitlines()[48*8+7].startswith(b"bank 73 1 58 ")
    assert files["drift.routes"].splitlines()[48*8].startswith(b"local 73 0 108 ")
    assert int(files["drift.predictions"].splitlines()[22].split()[0]) != meta["reference_orders"][22]


def test_stream_interval_is_paired_and_scaled():
    result = report.difference(np.arange(-80, 80))
    assert result["mean"] == -0.5/128
    assert result["negative"] == 80 and result["ties"] == 1 and result["positive"] == 79
    assert report.difference(np.zeros(160))["dz"] is None
    with pytest.raises(ValueError):
        report.difference(np.zeros(159))


def test_offline_report_contains_exact_data_and_streams():
    contents = view.build()
    for name, payload in contents.items():
        assert payload == (view.EXPORT/name).read_bytes()
    tag = b'<script id="records" type="application/json">'
    raw = contents[view.HTML].split(tag)[1].split(b"</script>")[0]
    assert b"<" not in raw
    data = json.loads(raw)
    assert data["csv"].encode("ascii") == (view.OUT/"streams.csv").read_bytes()
    assert len(data["csv"].splitlines()) == 5121
    assert set(data["cases"]) == {"49", "15598", "18142"}
    for case in data["cases"].values():
        assert case["content"].encode("utf-8") == (view.EXPORT/case["file"]).read_bytes()


def test_return_disagreements_explain_the_delivery_difference():
    manifest = nav.read(view.EXPORT/"route-streams.json")
    misses = manifest["bank_or_wait_timeout"]
    assert len(misses) == 9
    differing = {r["trip"]: (r["wait"][0], r["bank"][0], r["right"])
                 for r in misses if r["wait"][0] != r["bank"][0]}
    assert differing == {18142: (1, 0, True), 15598: (0, 1, False)}
    assert sum(r["wait"][0]-r["bank"][0] for r in misses) == 0
    assert sum(r["wait"][0]-r["bank"][0] for r in misses if r["right"]) == 1


def test_published_exg1_assets_without_network(monkeypatch):
    from docs.verification import published_models

    def no_connection(*args, **kwargs):
        raise AssertionError("an offline check attempted a network request")

    monkeypatch.setattr(published_models, "urlopen", no_connection)
    result = published_models.verify()
    assert len(result["shared_models"]) == 6
    assert len(result["shared_binaries"]) == 2
    assert result["bytes"] == 340368


def test_printed_results_round_once_from_full_precision():
    lines = (nav.ROOT/"research/ROUTE_RESULTS.md").read_text(encoding="utf-8").splitlines()
    records = nav.read(report.OUT/"receipt.json")["groups"]
    groups = [records[key] for key in ("0123-drift", "0123-independent", "6789-drift", "6789-independent")]
    start = next(i for i, s in enumerate(lines) if s.startswith("| Policy |"))+2
    for j, key in enumerate(report.LABELS):
        arms = [g["arms"][key] for g in groups]
        expected = [a["delivered"] for a in arms]
        expected += [sum(a[k] for a in arms) for k in ("returned", "wrong_order_returns", "delivered", "actions")]
        cells = lines[start+j].replace("**", "").split("|")[2:-1]
        assert [x.strip() for x in cells] == [f"{x:,}" for x in expected]
    start = next(i for i, s in enumerate(lines) if s.startswith("| Digits | Wiring |"))+2
    for j, group in enumerate(groups):
        arm = group["arms"]["bank"]
        paired = arm["versus_local"]
        lo, hi = (value*100 for value in paired["ci95"])
        assert [x.strip() for x in lines[start+j].split("|")[3:-1]] == [
            f'{100*arm["delivered"]/group["n"]:.3f}%',
            f'{arm["gained"]} / {arm["lost"]}',
            f'{100*paired["mean"]:+.3f} [{lo:.3f}, {hi:.3f}]',
            f'{100*paired["sd"]:.3f}', f'{paired["dz"]:.3f}']
