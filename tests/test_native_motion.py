"""Parsing, packaging, simulator separation and source compatibility for the Windows addendum."""
from hashlib import sha256
from io import BytesIO
import json
import shutil
from zipfile import ZipFile

import pytest

from axiom.runtime.motion import encode, simulate, word
from environments.courier import Courier
from experiments.route_build import compile_cli, fixtures
from scripts import package_motion, verify_motion


def test_format_covers_every_gate_rotation():
    for n in range(5,21):
        b=Courier(2201+n,n)
        cycle=b.track
        for phase in range(len(cycle)):
            b.track=cycle[phase:]+cycle[:phase]
            row=encode(b).decode("ascii").split()
            assert len(row)==14 and row[0]=="AXN1" and int(row[1])==n and int(row[2])==12
            assert int(row[12])==phase and len(row[13])==n*n
            assert 2*(int(row[11])-int(row[10]))==len(cycle)
            assert int(row[13][::-1],2)==b.walls


def test_motion_one_order_is_not_a_score():
    b=Courier(675294592,9)
    b.track=b.track[3:]+b.track[:3]
    saved=encode(b)
    expected,stats=simulate(b,21)
    assert word(21)==(0,1,1,1) and word(255)==(3,3,3,3)
    assert stats[1][0]==0 and stats[3][1]==50 and stats[3][5]==33
    for j,k in enumerate(verify_motion.NAMES):
        one,measurements=simulate(b,21,k)
        assert one==expected.splitlines(keepends=True)[j] and measurements==[stats[j]]
    assert simulate(b,0)!=simulate(b,21)
    assert encode(b)==saved


def test_invalid_layouts_and_orders():
    for value in [True,1.0,-1,256,"21",None]:
        with pytest.raises(ValueError):
            word(value)
    with pytest.raises(TypeError):
        encode(None)
    env=Courier(1,9)
    env.track=(env.track[0],)*2
    with pytest.raises(ValueError):
        encode(env)
    env=Courier(4,9)
    env.track=env.track+(env.track[-1],)
    with pytest.raises(ValueError):
        encode(env)
    env=Courier(9,9)
    env.limit+=1
    with pytest.raises(ValueError):
        encode(env)


def test_inventory_and_unsigned_payloads(tmp_path):
    root=package_motion.DEST
    manifest=json.loads((root/package_motion.INDEX).read_bytes())
    raw=(root/manifest["archive"]).read_bytes()
    assert len(raw)==manifest["bytes"] and sha256(raw).hexdigest()==manifest["sha256"]
    with ZipFile(BytesIO(raw)) as z:
        for name in z.namelist():
            path=tmp_path/name
            assert tmp_path.resolve() in path.resolve().parents
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open("xb") as f:
                f.write(z.read(name))
    assert (tmp_path/"route.html").read_bytes()==(root/package_motion.OFFLINE).read_bytes()
    assert len(verify_motion.verify(tmp_path,manifest["manifest_sha256"]))+1==manifest["files"]
    with pytest.raises(ValueError,match="manifest digest"):
        verify_motion.verify(tmp_path,"0"*64)
    with (tmp_path/"samples/focus.axn").open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError,match="file inventory"):
        verify_motion.verify(tmp_path,manifest["manifest_sha256"])


@pytest.mark.skipif(not shutil.which("gcc"),reason="optional C99 compiler")
def test_command_from_source(tmp_path):
    exe=tmp_path/"route-check.exe"
    compile_cli(exe)
    result=fixtures(exe)
    assert result["invalid_rejected"]==45 and result["word_cases"]==256
    assert result["edge_sha256"]=="f2edba9b29cdea501933936dd79d2ffb6d8c06481bc31ecace9f7e132fc9dbad"
