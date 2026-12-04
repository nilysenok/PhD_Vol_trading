"""L3: проверка файла прогнозов, манифест, сдвиг прогноза (dannye.md Д1, Д2, Д5)."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

_S = Path(__file__).resolve().parents[2] / "scripts" / "diap"
sys.path[:0] = [str(_S), str(_S / "legacy_c22a4b3")]

import l3_proverka as pr  # noqa: E402

TIK = [f"T{i:02d}" for i in range(17)]


def _prognozy(dates=None, tikery=TIK):
    dates = pd.bdate_range("2017-01-03", "2026-02-02") if dates is None else dates
    idx = pd.MultiIndex.from_product([dates, tikery], names=["date", "ticker"]).to_frame(index=False)
    for c in ("sigma_h1", "sigma_h5", "sigma_h22"):
        idx[c] = 0.02
    return idx


def test_l3_format_norma_prohodit():
    pr.proverit_prognozy(_prognozy(), TIK)


@pytest.mark.parametrize("izm, tekst", [
    (lambda d: d.drop(columns=["sigma_h5"]), "нет полей"),
    (lambda d: d[d.ticker != "T03"], "бумаги не совпадают"),
    (lambda d: pd.concat([d, d.iloc[:1].assign(date=pd.Timestamp("2026-02-04"))]), "после 03.02.2026"),
    (lambda d: d[d.date >= "2018-01-01"], "период начинается"),
    (lambda d: d.assign(sigma_h1=-0.1), "отрицательные"),
    (lambda d: pd.concat([d, d.iloc[:1]]), "повторы"),
    (lambda d: d.assign(date=d.date.astype(str)), "datetime64"),
])
def test_l3_format_otkaz(izm, tekst):
    with pytest.raises(pr.OtkazVhoda, match=tekst):
        pr.proverit_prognozy(izm(_prognozy()), TIK)


def test_l3_podmena_prognozov_pri_tom_zhe_manifeste(tmp_path):
    a, b, oh = tmp_path / "a.parquet", tmp_path / "b.parquet", tmp_path / "oh.parquet"
    _prognozy().to_parquet(a)
    _prognozy().assign(sigma_h1=0.03).to_parquet(b)
    oh.write_bytes(b"ohlcv")
    man = tmp_path / "manifest.json"
    man.write_text(json.dumps(pr.sobrat_manifest(a, ohlcv=oh)))
    pr.proverit_manifest(man, a, ohlcv=oh)  # те же входы — проходит
    with pytest.raises(pr.OtkazVhoda, match="prognozy_sha256"):
        pr.proverit_manifest(man, b, ohlcv=oh)  # подменённый файл при том же манифесте
    oh.write_bytes(b"ohlcv2")
    with pytest.raises(pr.OtkazVhoda, match="ohlcv_daily_sha256"):
        pr.proverit_manifest(man, a, ohlcv=oh)


def test_l3_manifest_lovit_pravku_koda(tmp_path):
    a, oh = tmp_path / "a.parquet", tmp_path / "oh.parquet"
    _prognozy().to_parquet(a)
    oh.write_bytes(b"x")
    man = tmp_path / "manifest.json"
    m = pr.sobrat_manifest(a, ohlcv=oh)
    m["kod_sha256"]["scripts/diap/l3_dvizhok.py"] = "0" * 64
    man.write_text(json.dumps(m))
    with pytest.raises(pr.OtkazVhoda, match="kod_sha256"):
        pr.proverit_manifest(man, a, ohlcv=oh)


def test_l3_dannye_dissertacii_prohodyat_proverku():
    if not pr.VPRED_DISS.exists():
        pytest.skip("нет файла прогнозов диссертации")
    import l3_dvizhok as dv
    pr.proverit_prognozy(pd.read_parquet(pr.VPRED_DISS), dv.tickers())
