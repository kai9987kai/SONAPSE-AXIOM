import numpy as np
import pytest
from axiom.learning.geometry import Adapter, calibrate, SQUARE, CENTRE, VIEWS, views, unlabeled
from datasets.external import rasterize, partition
from experiments.evidence import read
from axiom.runtime import ROOT


def test_view_roundtrip_and_scalar_count():
    pixels = np.random.default_rng(98).integers(2,size=(5,32,32),dtype=np.uint8)
    tensor = views(pixels)
    assert tensor.shape == (126, 5, 64)
    assert tensor.max() <= 16
    for i in range(126):
        adapter = Adapter.decode(Adapter(i).encode())
        assert adapter.code == i
        assert np.array_equal(adapter.transform(pixels), tensor[i])
    assert np.array_equal(pixels.reshape(5,8,4,8,4).sum((2,4)).reshape(5,64), tensor[SQUARE])
    for raw in (b"", b"AXT1\x01\xff", b"AXT1\x02\x00", b"AXT2\x01\x00"):
        with pytest.raises(ValueError):
            Adapter.decode(raw)
    blank = np.zeros((1,32,32), dtype=np.uint8)
    assert not views(blank).any()


def test_geometry_support_and_neutral_control():
    n = len(VIEWS)
    p = np.full((n,8,4), .25)
    p[CENTRE] = [.97,.01,.01,.01]
    mask = np.zeros((4,4,4), dtype=bool)
    mask[:,0,0] = True
    assert calibrate(p, mask)[0].code == CENTRE
    np.testing.assert_allclose(calibrate(p, np.ones_like(mask))[1], 1/n)
    assert isinstance(unlabeled(p), Adapter)
    with pytest.raises(ValueError):
        calibrate(p, np.zeros_like(mask))


def test_pen_axis_and_exact_raster_boundaries():
    points = np.zeros((2,8,2), dtype=np.int64)
    points[1,:,0] = 100
    points[1,4:,1] = 100
    pixels = rasterize(points)
    assert pixels[0,29,2] and pixels[0,27,2] and pixels[0].sum() == 13
    assert np.all(pixels[1,:,29]) and not np.any(pixels[1,:,26])
    with pytest.raises(ValueError):
        rasterize(points-1)


def test_source_contracts_and_overlap():
    cfg = read(ROOT/"configs/external.json")
    for name in cfg["sources"]:
        for abc in ([0,1,2,3],[6,7,8,9]):
            images, labels, report = partition(name,abc,cfg)
            assert len(images) == len(labels) == report["scoring"] + report["support"]
            assert report["support"] == 128 and min(report["labels"]) > 50
            assert report["opt_training_count_matches"] == 0
