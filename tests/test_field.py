import io
import tarfile

import numpy as np
import pytest
from PIL import Image

from regrip.data import digest
from regrip.field import images, metrics, study, ur5, ur10
from regrip.field.audit import conflict_counts, ranking
from regrip.field.sources import verify
from regrip.field.verify import check_metrics


def test_cutoff_is_causal_and_has_a_future():
    state = np.arange(40 * 8, dtype=float).reshape(40, 8)
    target = np.arange(40, dtype=float)
    grip = np.zeros(40)
    grip[5:] = 1.0
    x, k = ur10.prefix(state, target, grip)
    assert k == 5 and x.shape == (25, 5)
    np.testing.assert_array_equal(x[0, 2:], 0.0)
    state[30:] = np.nan
    target[30:] = np.inf
    grip[30:] = -1
    np.testing.assert_array_equal(ur10.prefix(state, target, grip)[0], x)
    assert ur10.prefix(state[:30], target[:30], grip[:30])[1] == "short_prefix"
    assert ur10.prefix(state, target, grip * 0)[1] == "no_close"
    state[28, 7] = np.nan
    assert ur10.prefix(state, target, grip)[1] == "invalid_sensor"


def test_cutpoint_is_balanced_accuracy_with_conservative_ties():
    y = np.array([0, 0, 0, 1])
    s = np.array([1.0, 1.0, 1.0, 1.0])
    threshold = metrics.cutpoint(y, s)
    assert threshold > 1 and metrics.metrics(y, s, threshold)["auroc"] == 0.5
    for labels in [np.ones(4), np.zeros(4), np.array([2, 0, 0, 1])]:
        with pytest.raises(ValueError):
            metrics.cutpoint(labels, s)
    row = metrics.metrics(y, [0, 0, 1, 1], 0.5)
    check_metrics(row)
    with pytest.raises(ValueError):
        check_metrics(dict(row, fp=9))


def test_cluster_pairing_abstains_on_single_class_draws():
    y = np.array([0, 0, 1, 1])
    result = metrics.paired(y, 1 - y, y, np.array([0, 0, 1, 1]), draws=256)
    assert result["groups"] == 2 and 0 < result["valid_draws"] < 256
    assert result["corrected"] == 4 and result["delta"] == result["low"] == result["high"] == 1
    # Perfect between-block separation can hide no within-block information.
    z = ranking(y, np.array([0.0, 1.0, 0.0, 1.0]), np.array([0, 1, 0, 1]))
    assert z["within"]["auroc"] == 0.5 and z["within"]["pairs"] == 2


def test_duplicate_sensitivity_ignores_outcomes_for_membership():
    x = np.array([[1, 2], [3, 4], [3, 4], [4, 3]])
    y = np.array([0, 0, 1, 1])
    m, a = study.audit_bundles(x, y, {2})
    assert m.tolist() == [False, True, False, True]
    assert a["conflicting_bundles"] == 1 and a["rows_with_prior_frame"] == 1
    assert conflict_counts(x, y)["minimum_errors"] == 1
    np.testing.assert_array_equal(m, study.audit_bundles(x, 1 - y, {2})[0])


@pytest.mark.parametrize(
    "fit,apply", [(ur5.ridge, ur5.apply_ridge), (metrics.logistic, metrics.apply_logistic)]
)
def test_linear_heads_do_not_need_test_normalization(fit, apply):
    x = np.array([[-2.0, 3], [-1, 3], [1, 3], [2, 3]])
    m = fit(x, [0, 0, 1, 1])
    assert (apply(m, x) > 0).tolist() == [False, False, True, True]
    assert apply(m, x[:1])[0] == pytest.approx(apply(m, x)[0])


def test_tar_is_read_in_memory_and_digest_rejects_changes(tmp_path):
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color="blue").save(buf, format="PNG")
    path = tmp_path / "test.tar.gz"
    with tarfile.open(path, "w:gz") as f:
        for name in ("success.png", "failure.png"):
            info = tarfile.TarInfo(name)
            info.size = buf.tell()
            f.addfile(info, io.BytesIO(buf.getvalue()))
        alias = tarfile.TarInfo("bad")
        alias.type = tarfile.SYMTYPE
        alias.linkname = "success.png"
        f.addfile(alias)
    data = {"sha256": digest(path), "bytes": path.stat().st_size}
    verify(path, data)
    bank, index = images.image_bank(path, ["success.png", "failure.png"])
    assert len(bank) == 1 and len(set(index.values())) == 1
    with pytest.raises(ValueError):
        images.image_bank(path, ["bad"])
    assert list(tmp_path.iterdir()) == [path]
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError):
        verify(path, data)


def test_feature_cache_requires_valid_manifest(tmp_path):
    with pytest.raises(ValueError, match="manifest"):
        images.cached(tmp_path, "val")
    folder = tmp_path / "features"
    folder.mkdir()
    (folder / "val.json").write_text("{}")
    with pytest.raises(ValueError, match="Damaged"):
        images.cached(tmp_path, "val")
