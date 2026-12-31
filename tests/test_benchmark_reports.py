import hashlib
import importlib.util
import io
from types import SimpleNamespace
from urllib.error import HTTPError, URLError

import numpy as np
import pytest
from pathlib import Path

BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, BENCHMARKS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _metrics(cv, rms, n=50):
    def bins(**extra):
        return [{"bin": b, "label": label, "n": n, "n_failed": 0, "median": 0.0, "nmad": 0.1, "rms": rms,
                 "outlier_fraction": 0.1, "coverage": 0.5, **extra}
                for b, label in enumerate(cv.LUMINOSITY_BIN_LABELS)]

    metrics = {name: bins() for name in cv.QUANTITIES}
    for kind in cv.LINE_PLOTS:
        metrics[f"line_{kind}"] = [m for _, base, _, _ in cv.LINES
                                   for m in bins(line=base, line_label=cv.LINE_NAMES[base])]
    return {**metrics, "elapsed_s": 600.0, "sha": "abc"}


def test_spectral_report_gates_bins_with_enough_objects():
    cv = _load("chimera_spectra_validation")
    limits = {str(b): {"max_outlier_fraction": 0.2, "max_rms": 0.5} for b in range(4)}
    rows = cv._report_rows(_metrics(cv, 0.3))
    thresholds = {key: limits for key, _, _ in rows}

    text, failures = cv.render_report(_metrics(cv, 0.4), thresholds, sha="abc", baseline=_metrics(cv, 0.3))
    assert failures == []
    assert "✅ passed" in text and "0.40 (+0.10) · 10%" in text

    _, failures = cv.render_report(_metrics(cv, 0.6), thresholds, sha="abc")
    assert len(failures) == len(rows) * 4

    # Too few objects in every bin: reported, not gated.
    text, failures = cv.render_report(_metrics(cv, 0.6, n=5), thresholds, sha="abc")
    assert failures == [] and "(N=5)" in text


def test_perf_report_fails_only_slowdowns_beyond_the_noise():
    bench = _load("sdss_pr_benchmark")

    def records(ms, compile_s=2.0):
        return [{"sha": "abcdef0", "ms_per_eval": m, "compile_s": compile_s, "final_loss": 1.0} for m in ms]

    base = records([1.00, 1.01, 0.99, 1.00, 1.02])
    _, failures = bench.render_report(base, records([1.30, 1.31, 1.29, 1.30, 1.32]))
    assert any("value + gradient" in f for f in failures)
    _, failures = bench.render_report(records([1.0, 0.6, 1.4, 1.0, 0.7]), records([1.2, 0.7, 1.7, 1.2, 0.8]))
    assert failures == []
    _, failures = bench.render_report(base, records([1.0] * 5, compile_s=3.0))
    assert any("compile" in f for f in failures)


def _synthetic_fixture(monkeypatch, bench):
    raw = (np.array([3.5, 3.6, 3.7]), np.array([1.0, 2.0, 3.0]), np.array([4.0, 0.0, 1.0]), 0.1)
    digest = hashlib.sha256()
    for column in raw:
        digest.update(np.asarray(column, dtype="<f8").tobytes())
    monkeypatch.setattr(bench, "FIXTURE_SHA256", digest.hexdigest())
    return raw


def test_sdss_fetch_validates_and_reuses_cache(monkeypatch, tmp_path):
    bench = _load("sdss_pr_benchmark")
    raw = _synthetic_fixture(monkeypatch, bench)
    payload = bench._fixture_payload(*raw)
    output = tmp_path / "spectrum.npz"
    args = SimpleNamespace(output=output)
    calls = []
    monkeypatch.setattr(bench, "_bundled_fixture", lambda: calls.append("bundle") or payload)
    assert bench.fetch(args) == 0
    assert bench.fetch(args) == 0
    assert calls == ["bundle"]
    with np.load(output, allow_pickle=False) as cache:
        np.testing.assert_array_equal(cache["wave"], 10.0 ** raw[0][[0, 2]])
        np.testing.assert_array_equal(cache["flux"], raw[1][[0, 2]])
        np.testing.assert_array_equal(cache["err"], [0.5, 1.0])
        assert cache["z"] == raw[3]
    np.savez(output, **{**payload, "wave": payload["wave"] + 1})
    assert bench.fetch(args) == 0
    assert calls == ["bundle", "bundle"]
    np.testing.assert_array_equal(bench._cached_fixture(output)["wave"], payload["wave"])


def test_sdss_fetch_falls_back_for_invalid_bundle(monkeypatch, tmp_path):
    bench = _load("sdss_pr_benchmark")
    raw = _synthetic_fixture(monkeypatch, bench)
    monkeypatch.setattr(bench, "FIXTURE_DATA", tmp_path / "missing")
    payload = bench._fixture_payload(*raw)
    monkeypatch.setattr(bench, "_download_fixture", lambda: payload)
    output = tmp_path / "spectrum.npz"
    assert bench.fetch(SimpleNamespace(output=output)) == 0
    assert bench._cached_fixture(output) is not None
    with pytest.raises(ValueError, match="content differs"):
        bench._fixture_payload(raw[0], raw[1] + 1, raw[2], raw[3])


def test_sdss_download_retries_then_validates_fits(monkeypatch):
    from astropy.io import fits

    bench = _load("sdss_pr_benchmark")
    raw = _synthetic_fixture(monkeypatch, bench)
    primary = fits.PrimaryHDU()
    for key, value in zip(("PLATEID", "MJD", "FIBERID"), bench.FIXTURE_PLATE_MJD_FIBER):
        primary.header[key] = value
    spec = fits.BinTableHDU.from_columns(
        [fits.Column(name=name, format="D", array=column) for name, column in zip(("loglam", "flux", "ivar"), raw[:3])]
    )
    redshift = fits.BinTableHDU.from_columns([fits.Column(name="Z", format="D", array=[raw[3]])])
    contents = io.BytesIO()
    fits.HDUList([primary, spec, redshift]).writeto(contents)
    requests = []
    delays = []

    def urlopen(url, timeout):
        requests.append((url, timeout))
        if len(requests) < 3:
            raise URLError("unavailable")
        return io.BytesIO(contents.getvalue())

    monkeypatch.setattr(bench, "urlopen", urlopen)
    monkeypatch.setattr(bench.time, "sleep", delays.append)
    payload = bench._download_fixture()
    assert requests == [(bench.FIXTURE_URL, 60)] * 3
    assert delays == [2, 4]
    np.testing.assert_array_equal(payload["wave"], 10.0 ** raw[0][[0, 2]])


def test_sdss_download_propagates_final_network_error(monkeypatch):
    bench = _load("sdss_pr_benchmark")
    errors = [URLError(str(i)) for i in range(4)]
    calls = []
    delays = []

    def urlopen(url, timeout):
        calls.append(url)
        raise errors[len(calls) - 1]

    monkeypatch.setattr(bench, "urlopen", urlopen)
    monkeypatch.setattr(bench.time, "sleep", delays.append)
    with pytest.raises(URLError) as caught:
        bench._download_fixture()
    assert caught.value is errors[-1]
    assert len(calls) == 4
    assert delays == [2, 4, 8]


def test_sdss_download_does_not_retry_permanent_http_error(monkeypatch):
    bench = _load("sdss_pr_benchmark")
    error = HTTPError(bench.FIXTURE_URL, 404, "not found", None, None)
    calls = []

    def urlopen(url, timeout):
        calls.append(url)
        raise error

    monkeypatch.setattr(bench, "urlopen", urlopen)
    with pytest.raises(HTTPError) as caught:
        bench._download_fixture()
    assert caught.value is error
    assert len(calls) == 1
