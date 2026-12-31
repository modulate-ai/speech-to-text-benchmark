import sys
from pathlib import Path

import pytest

import download_datasets


@pytest.mark.parametrize(
    "dataset, offline, expected_code",
    [("librispeech", False, 0), ("librispeech", True, 1), ("all", True, 1)],
)
def test_download_exit_status(monkeypatch, capsys, dataset, offline, expected_code):
    def download(name, num_files):
        if offline and name == "librispeech":
            raise RuntimeError("offline")
        return Path(f"{name}.json")

    codes = []
    monkeypatch.setattr(sys, "argv", ["download_datasets.py", "--dataset", dataset])
    monkeypatch.setattr(download_datasets, "download", download)
    monkeypatch.setattr(download_datasets.os, "_exit", codes.append)

    download_datasets.main()

    assert codes == [expected_code]
    out, err = capsys.readouterr()
    if offline:
        assert "[skipped] librispeech: RuntimeError: offline" in err
    else:
        assert "[ok] librispeech: manifest librispeech.json" in out
        assert not err
    if dataset == "all":
        assert "[ok] voxpopuli" in out
        assert "Skipped: ['librispeech']" in err
