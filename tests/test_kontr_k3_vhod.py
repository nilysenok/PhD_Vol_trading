"""K3 / G3, G4: отказ входа до счёта не оставляет следов (ни `--out`, ни каталога кэша); манифест полон."""
import hashlib
import json
import re
import subprocess
from argparse import Namespace

import pandas as pd
import pytest

from moex_volatility.kontr import dannye, pereschet, pereschet_vyvod as V, pozicii_a, prognozy, sverka


class _Schet(Exception):
    pass


@pytest.fixture(scope="module")
def mir():
    """Файл-основа: σ ≈ 0,02 на всех сессиях периода оценки у 17 бумаг кода, по реальным датам цен."""
    syrye = pd.read_parquet(dannye.CENY)
    syrye["date"] = pd.to_datetime(syrye["date"])
    ceny = dannye.obrezat_granitsu(syrye)
    ceny = ceny[(ceny["date"] >= dannye.OCENKA_START) & (ceny["date"] <= dannye.OCENKA_KONEC)]
    bumagi = pozicii_a.spisok_bumag()
    prog = ceny[ceny["ticker"].isin(bumagi)][["date", "ticker"]].assign(sigma_h1=0.02, sigma_h5=0.021, sigma_h22=0.022)
    return prog[prognozy.KOLONKI].reset_index(drop=True), bumagi


def _fajl(tmp_path, prog, n_dyr, c="sigma_h5"):
    """n_dyr подряд сессий первой бумаги без строки прогноза."""
    t = prog["ticker"].iloc[0]
    daty = sorted(prog.loc[prog["ticker"] == t, "date"])[100:100 + n_dyr]
    p = tmp_path / "p.parquet"
    prog[~((prog["ticker"] == t) & prog["date"].isin(daty))].to_parquet(p, index=False)
    return p


@pytest.fixture
def izolyaciya(tmp_path, monkeypatch):
    """Каталог по умолчанию — во временном месте; чтение списка бумаг создаёт там кэш, как в боевом коде;
    счёт — заглушка, считающая вызовы."""
    papka = tmp_path / "kontr_out"
    monkeypatch.setattr(pozicii_a, "OUT_PO_UMOLCHANIYU", papka)
    spisok = pozicii_a.spisok_bumag()

    def spisok_s_kehshem():
        (papka / "numba_cache").mkdir(parents=True, exist_ok=True)
        return spisok
    monkeypatch.setattr(pozicii_a, "spisok_bumag", spisok_s_kehshem)
    vyzovy = []

    def schet(*a, **k):
        vyzovy.append(1)
        raise _Schet
    monkeypatch.setattr(pereschet, "schitat", schet)
    return papka, vyzovy


def _otkaz_chisto(tmp_path, fajl, papka, vyzovy, capsys):
    out = tmp_path / "res"
    rc = pereschet.main(["--prognozy", str(fajl), "--out", str(out)])
    return rc == 2 and not out.exists() and not papka.exists() and not vyzovy and "ОТКАЗ" in capsys.readouterr().out


def test_sledy_otkaz_na_dyrah_ne_sozdayot_out_i_kesh_schet_ne_zapushchen(mir, tmp_path, izolyaciya, capsys):
    papka, vyzovy = izolyaciya
    assert _otkaz_chisto(tmp_path, _fajl(tmp_path, mir[0], 6), papka, vyzovy, capsys)


def test_sledy_pyat_dyr_prinyato_schet_dostignut(mir, tmp_path, izolyaciya):
    papka, vyzovy = izolyaciya
    with pytest.raises(_Schet):
        pereschet.main(["--prognozy", str(_fajl(tmp_path, mir[0], 5)), "--out", str(tmp_path / "res")])
    assert vyzovy == [1]


def test_sledy_ne_trogaet_uzhe_sushchestvuyushchij_kesh(mir, tmp_path, izolyaciya, capsys):
    papka, vyzovy = izolyaciya
    (papka / "numba_cache").mkdir(parents=True)
    (papka / "numba_cache" / "x.nbi").write_text("кэш")
    assert pereschet.main(["--prognozy", str(_fajl(tmp_path, mir[0], 6)), "--out", str(tmp_path / "res")]) == 2
    assert (papka / "numba_cache" / "x.nbi").read_text() == "кэш"


def test_mutaciya_proverka_posle_sozdaniya_out_lovitsya(mir, tmp_path, izolyaciya, monkeypatch, capsys):
    papka, vyzovy = izolyaciya
    nastoyashchij = pereschet.vhod

    def pozdno(f):
        (tmp_path / "res").mkdir()
        return nastoyashchij(f)
    monkeypatch.setattr(pereschet, "vhod", pozdno)
    assert not _otkaz_chisto(tmp_path, _fajl(tmp_path, mir[0], 6), papka, vyzovy, capsys)


def test_mutaciya_kesh_ne_ubran_lovitsya(mir, tmp_path, izolyaciya, monkeypatch, capsys):
    papka, vyzovy = izolyaciya
    monkeypatch.setattr(pereschet, "ubrat_sledy", lambda *a: None)
    assert not _otkaz_chisto(tmp_path, _fajl(tmp_path, mir[0], 6), papka, vyzovy, capsys)


# --- манифест ---

def _manifest(tmp_path):
    p = tmp_path / "p.parquet"
    pd.DataFrame({"date": [pd.Timestamp("2022-01-03")]}).to_parquet(p)
    a = Namespace(prognozy=str(p), out=str(tmp_path / "o"), processy=1, docs=None)
    return V.manifest(a, {}, pd.DataFrame({"bez_stroki_prognoza": [0]}), {}, "x", {})


def _sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_manifest_novye_polya(tmp_path):
    m = _manifest(tmp_path)
    kor = dannye.KOREN
    et = m["etalony_sha256"]
    nuzhnye = ([f"walkforward/wf_positions_{x}.parquet" for x in ("A", "B", "B_006", "C", "D")]
               + ["descriptive/per_ticker_stats.csv", "msp/perstrat_results.csv", "walkforward_v4/tables/v4_horizon_selections.csv"]
               + [f"msp/perstrat_daily_returns/{s}_{ap}_W1_EW_inst.csv" for s in ("S1", "S2") for ap in "ABCD"])
    assert len(et) == len(nuzhnye) == 16
    for ok, n in zip(sorted(et), sorted(nuzhnye)):
        assert ok.endswith(n)
    for k, v in et.items():
        assert v == _sha(kor / k) and re.fullmatch("[0-9a-f]{64}", v)
    assert m["kommit_kopii"] == subprocess.run(["git", "rev-parse", "HEAD"], cwd=kor, capture_output=True, text=True).stdout.strip()
    assert m["derevo_chistoe_po_kontr"] in ("да", "нет") and m["porog_dyr_sessij"] == 5
    json.dumps(m, default=str)


def test_manifest_porog_ravan_konstante(tmp_path, monkeypatch):
    monkeypatch.setattr(prognozy, "MAKS_SESSIJ_BEZ_SIGMY", 7)
    assert _manifest(tmp_path)["porog_dyr_sessij"] == 7


def test_manifest_sha_etalona_menyaetsya_s_fajlom(tmp_path, monkeypatch):
    chuzhoj = tmp_path / "e.csv"
    chuzhoj.write_text("1")
    monkeypatch.setattr(V, "fajly_etalonov", lambda: [sverka.PERSTRAT])
    a = _manifest(tmp_path)["etalony_sha256"]
    monkeypatch.setattr(V, "fajly_etalonov", lambda: [sverka.PERSTRAT, sverka.PER_TICKER])
    assert len(_manifest(tmp_path)["etalony_sha256"]) == len(a) + 1


class _R:
    def __init__(self, s):
        self.stdout = s


def _git_fake(monkeypatch, status):
    def run(cmd, **k):
        return _R("a" * 40 + "\n" if "rev-parse" in cmd else status)
    monkeypatch.setattr(V.subprocess, "run", run)


def test_chistota_dereva(monkeypatch):
    _git_fake(monkeypatch, "")
    assert V.git_sostoyanie() == ("a" * 40, "да")
    _git_fake(monkeypatch, "?? moex_volatility/kontr/out/\n")           # результаты не коммитятся
    assert V.git_sostoyanie()[1] == "да"
    _git_fake(monkeypatch, " M moex_volatility/kontr/prognozy.py\n")
    assert V.git_sostoyanie()[1] == "нет"
    _git_fake(monkeypatch, "?? moex_volatility/kontr/novyj.py\n?? moex_volatility/kontr/out/\n")
    assert V.git_sostoyanie()[1] == "нет"
