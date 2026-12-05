"""Команда сравнения и входы: `--check` ничего не пишет; отказ — код 2 и ни одного файла; sha256 HAR-J, пара из POPYTKI.csv, версия из VYBOR.csv; воспроизведение чисел README по файлам."""
from __future__ import annotations

import pytest

from models_v2.gl3v.xgbtik import sravn_core as C, sravn_data as D, sravn_md as T, sravn_proverka as P, sravn_run as R

FILES = {"A.csv": "a;b\n1;2\n", "B.md": "# b\n"}


@pytest.fixture
def out(tmp_path, monkeypatch):
    o = tmp_path / "sravn_harj"
    monkeypatch.setattr(R, "OUT", o)
    monkeypatch.setattr(R, "build", lambda log=print: (dict(FILES), []))
    return o


def test_check_writes_nothing(out):
    assert R.main(["--check"]) == 1  # файлов нет — расхождение
    assert not out.exists()


def test_write_then_check_then_tamper(out):
    assert R.main(["--write"]) == 0 and {p.name for p in out.iterdir()} == set(FILES)
    assert R.main(["--check"]) == 0
    (out / "A.csv").write_text("a;b\n9;9\n", encoding="utf-8")
    assert R.main(["--check"]) == 1 and (out / "A.csv").read_text(encoding="utf-8") == "a;b\n9;9\n"  # --check не исправил файл


def test_refusal_writes_nothing(out, monkeypatch):
    def boom(log=print):
        raise C.Refusal("rv: расхождение")
    monkeypatch.setattr(R, "build", boom)
    assert R.main(["--write"]) == 2 and not out.exists()


def test_harj_sha_mismatch_refused(tmp_path, monkeypatch):
    (tmp_path / "HARJ_K11.Jl15_h1.parquet").write_bytes(b"not the series")
    monkeypatch.setattr(D, "HARJ_DIR", tmp_path)
    with pytest.raises(C.Refusal):
        D.load_harj(1)


def test_pair_must_be_opened(tmp_path, monkeypatch):
    p = tmp_path / "POPYTKI.csv"
    p.write_text('popytka;krug;stupen;forma;data_vremya;okna_otkryty\n1;1;A1;F1;d;"full 2017-2025; 2019"\n2;1;A1;F2;d;dev\n3;1;A1;F3;d;full 2017-2025\n', encoding="utf-8")
    monkeypatch.setattr(D, "POPYTKI", p)
    D.check_opened("A1", "F1")
    for forma in ("F2", "F3", "F9"):  # не открыта / только full / нет в таблице
        with pytest.raises(C.Refusal):
            D.check_opened("A1", forma)


def test_version_from_vybor(tmp_path, monkeypatch):
    p = tmp_path / "VYBOR.csv"
    p.write_text("kartina;h;stupen;forma\nA;1;S1;F1\nA;5;S2;F2\nB;5;S3;F3\n", encoding="utf-8")
    monkeypatch.setattr(D, "VYBOR", p)
    k7 = tmp_path / "VYBOR7.csv"  # круг 7 (Л10): h5 и h22 — из krug_7/VYBOR.csv; h1 — картина А
    k7.write_text("h;status;stupen;forma\n5;vybrana;S2;F2\n", encoding="utf-8")
    monkeypatch.setattr(D, "VYBOR7", k7)
    assert D.version(1) == ("S1", "F1") and D.version(5) == ("S2", "F2")
    with pytest.raises(C.Refusal):
        D.version(22)


def test_number_format():
    assert T.f(0.5, 4) == "0,5000" and T.f(float("nan")) == "" and T.f(None) == "" and T.fp(1.5e-7) == "1,5e-07"
    assert T.csv_text(["a", "b"], [[1, "x"]]) == "a;b\n1;x\n"


@pytest.mark.skipif(not D.HARJ_DIR.exists() or not all((D.HARJ_DIR / f"HARJ_K11.Jl15_h{h}.parquet").exists() for h in (1, 5, 22)), reason="ряды HAR-J не скачаны")
@pytest.mark.parametrize("h", (1, 5, 22))
def test_harj_series_reproduce_readme_numbers(h):
    hj = D.load_harj(h)
    assert abs(P.m17_project(hj, C.YEARS) - P.HARJ_FULL[h]) < 5e-7
    assert abs(P.m17_project(hj, (2019,)) - P.HARJ_2019_OBSHCHIJ[h]) < 5e-7
    assert int(hj["repl"].sum()) == {1: 141, 5: 50, 22: 32}[h] and int((hj["tp"] > C.CUT_FULL).sum()) == {1: 17, 5: 85, 22: 374}[h]
