"""Phase 2 tests: download checks, cleaning and validation. All inputs are synthetic."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from data_engineering import download, heart_disease, ptbxl
from data_engineering.quality import DataQualityError
from data_engineering.sources import DatasetSource, RemoteFile
from tests.synthetic import write_heart_disease, write_ptbxl


# --- download ---------------------------------------------------------------


class FakeResponse:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self.body, self.status = body, status

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise requests.HTTPError(f"status {self.status}")

    def iter_content(self, size: int):
        for start in range(0, len(self.body), size):
            yield self.body[start : start + size]


def fake_web(monkeypatch: pytest.MonkeyPatch, pages: dict[str, FakeResponse]) -> list[str]:
    calls: list[str] = []

    def get(url: str, **_: object) -> FakeResponse:
        calls.append(url)
        return pages[url]

    monkeypatch.setattr(download.requests, "get", get)
    return calls


def make_source(checksum: str) -> tuple[DatasetSource, dict[str, FakeResponse]]:
    source = DatasetSource(
        "demo", "Demo", "1", "none", "http://x",
        (RemoteFile("http://x/sums", "sums.txt", 1000), RemoteFile("http://x/a", "a.csv", 1000)),
        checksum_file="sums.txt",
    )
    pages = {
        "http://x/sums": FakeResponse(f"{checksum} a.csv\n".encode()),
        "http://x/a": FakeResponse(b"hello"),
    }
    return source, pages


def test_download_verifies_checksum_and_skips_existing(tmp_path, monkeypatch) -> None:
    source, pages = make_source(hashlib.sha256(b"hello").hexdigest())
    calls = fake_web(monkeypatch, pages)
    folder = download.download_dataset(source, tmp_path)
    assert (folder / "a.csv").read_bytes() == b"hello"
    download.download_dataset(source, tmp_path)
    assert len(calls) == 2


def test_download_rejects_wrong_checksum(tmp_path, monkeypatch) -> None:
    source, pages = make_source("0" * 64)
    fake_web(monkeypatch, pages)
    with pytest.raises(download.DownloadError, match="checksum mismatch"):
        download.download_dataset(source, tmp_path)


@pytest.mark.parametrize(
    "response", [FakeResponse(b"x" * 50), FakeResponse(b""), FakeResponse(b"no", status=404)]
)
def test_failed_download_keeps_the_old_file(tmp_path, monkeypatch, response) -> None:
    (tmp_path / "a.csv").write_bytes(b"old")
    fake_web(monkeypatch, {"http://x/a": response})
    with pytest.raises(download.DownloadError):
        download.download_file(RemoteFile("http://x/a", "a.csv", 10), tmp_path)
    assert (tmp_path / "a.csv").read_bytes() == b"old"
    assert not list(tmp_path.glob("*.part"))


class FakeSession:
    """Serves small files; each url fails as often as `failures` says before it works."""

    def __init__(self, pages: dict[str, bytes], failures: dict[str, int]) -> None:
        self.pages, self.failures, self.calls = pages, failures, []

    def get(self, url: str, **_: object):
        self.calls.append(url)
        if self.failures.get(url, 0) > 0:
            self.failures[url] -= 1
            raise requests.ConnectionError("interrupted")
        response = requests.Response()
        response.status_code, response._content = 200, self.pages[url]
        return response


def many_files(monkeypatch, failures: dict[str, int]) -> tuple[FakeSession, dict[str, str]]:
    bodies = {f"r/{i}.dat": f"ecg {i}".encode() for i in range(6)}
    session = FakeSession({f"http://x/{n}": body for n, body in bodies.items()}, failures)
    monkeypatch.setattr(download.requests, "Session", lambda: session)
    monkeypatch.setattr(download.time, "sleep", lambda _: None)
    return session, {name: hashlib.sha256(body).hexdigest() for name, body in bodies.items()}


def test_download_many_retries_repairs_and_skips(tmp_path, monkeypatch) -> None:
    session, checksums = many_files(monkeypatch, {"http://x/r/3.dat": 2})
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "0.dat").write_bytes(b"ecg 0")  # correct, must be skipped
    (tmp_path / "r" / "1.dat").write_bytes(b"damaged")  # must be replaced
    counts = download.download_many("http://x", checksums, tmp_path, workers=2)
    assert (counts["already_present"], counts["downloaded"]) == (1, 5)
    assert (tmp_path / "r" / "1.dat").read_bytes() == b"ecg 1"
    session.calls.clear()
    assert download.download_many("http://x", checksums, tmp_path)["already_present"] == 6
    assert session.calls == []


def test_download_many_reports_files_that_keep_failing(tmp_path, monkeypatch) -> None:
    _, checksums = many_files(monkeypatch, {"http://x/r/3.dat": 99})
    checksums["r/4.dat"] = "0" * 64
    with pytest.raises(download.DownloadError, match="2 files failed"):
        download.download_many("http://x", checksums, tmp_path, workers=2)
    saved = sorted(path.name for path in (tmp_path / "r").iterdir())
    assert saved == ["0.dat", "1.dat", "2.dat", "5.dat"]


# --- UCI Heart Disease ------------------------------------------------------


@pytest.fixture
def heart(tmp_path: Path):
    return heart_disease.build(write_heart_disease(tmp_path))


def test_heart_disease_reads_all_sites(heart) -> None:
    data, report = heart
    assert report.details["rows_per_site"] == {
        "cleveland": 3, "hungary": 1, "switzerland": 1, "va_long_beach": 1
    }
    assert data["external_id"].tolist()[:2] == ["cleveland-0001", "cleveland-0002"]


def test_heart_disease_missing_codes_become_missing(heart) -> None:
    data, report = heart
    by_site = data.set_index("external_id")
    assert pd.isna(by_site.loc["cleveland-0003", "ca"])
    assert pd.isna(by_site.loc["hungary-0001", "chol"])
    assert pd.isna(by_site.loc["switzerland-0001", "chol"])
    assert pd.isna(by_site.loc["va_long_beach-0001", "trestbps"])
    assert report.details["zeros_set_to_missing"] == {"trestbps": 1, "chol": 1}
    # A real 0 or a negative ST value must survive.
    assert by_site.loc["cleveland-0001", "ca"] == 0
    assert by_site.loc["switzerland-0001", "oldpeak"] == -0.5


def test_heart_disease_target_and_duplicates(heart) -> None:
    data, report = heart
    assert data["has_disease"].tolist() == [False, False, True, False, True, True]
    assert data["is_duplicate"].tolist() == [False, True, False, False, False, False]
    report.raise_on_errors()


@pytest.mark.parametrize(("column", "value"), [("cp", 9), ("age", 400), ("trestbps", 999)])
def test_heart_disease_bad_values_are_errors(heart, column, value) -> None:
    data, _ = heart
    data.loc[0, column] = value
    with pytest.raises(DataQualityError, match=column):
        heart_disease.validate(data).raise_on_errors()


# --- PTB-XL -----------------------------------------------------------------


@pytest.fixture
def ecg(tmp_path: Path):
    return ptbxl.build(write_ptbxl(tmp_path))


def test_ptbxl_cleaning(ecg) -> None:
    data, report = ecg
    assert data["sex"].tolist() == ["female", "female", "male"]
    assert data["age"].tolist() == [56, 57, 90]
    assert data["age_over_89"].tolist() == [False, False, True]
    assert data["superclasses"].tolist() == [["NORM"], [], ["MI", "HYP"]]
    assert data["scp_codes"].iloc[0] == {"NORM": 100.0, "SR": 0.0}
    assert report.details["patients"] == 2
    report.raise_on_errors()


def test_ptbxl_detects_patient_leakage_between_folds(ecg) -> None:
    data, _ = ecg
    data = data.copy()
    data.loc[1, "strat_fold"] = 4
    with pytest.raises(DataQualityError, match="leakage"):
        ptbxl.validate(data).raise_on_errors()


def test_read_waveform(tmp_path: Path) -> None:
    import wfdb

    signal = np.column_stack([np.sin(np.linspace(0, 6, 1000)), np.zeros(1000)])
    wfdb.wrsamp(
        "demo", fs=100, units=["mV", "mV"], sig_name=["I", "II"], p_signal=signal,
        fmt=["16", "16"], adc_gain=[1000, 1000], baseline=[0, 0], write_dir=str(tmp_path),
    )
    read, rate, leads = ptbxl.read_waveform(tmp_path / "demo")
    assert (rate, leads, read.shape) == (100, ["I", "II"], (1000, 2))
    np.testing.assert_allclose(read, signal, atol=0.001)
