"""K1: граница дат (< 2026-03-02) на синтетике и ставка без молчаливого умолчания; мутации. Без сети."""
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PKG = "moex_volatility.kontr"
SRC = Path(__file__).resolve().parents[1] / "moex_volatility" / "kontr"


def zagruzit(fajl, zameny=()):
    text = (SRC / fajl).read_text(encoding="utf-8")
    for a, b in zameny:
        assert text.count(a) == 1, f"мутация не применилась: {a!r}"
        text = text.replace(a, b)
    m = types.ModuleType(f"{PKG}._mut_{fajl[:-3]}")
    m.__package__ = PKG
    m.__file__ = str(SRC / fajl)
    exec(compile(text, fajl, "exec"), m.__dict__)
    return m


def sintetika(path):
    """Синтетический файл цен: даты вокруг границы, в том числе после 02.03.2026 (реальных таких данных нет)."""
    d = pd.to_datetime(["2026-02-26", "2026-02-27", "2026-03-02", "2026-03-03", "2026-06-01"])
    df = pd.DataFrame({"date": d, "ticker": "X", "close": [1.0, 2.0, 3.0, 4.0, 5.0]})
    df.to_parquet(path, index=False)
    return path


def proverki_granicy(m, path):
    df = m.zagruzit_ceny(path)
    assert list(df["date"].dt.strftime("%Y-%m-%d")) == ["2026-02-26", "2026-02-27"]
    assert df["close"].tolist() == [1.0, 2.0]
    assert m.obrezat_granitsu(pd.DataFrame({"date": ["2026-03-01", "2026-03-02"]}))["date"].tolist() == ["2026-03-01"]


def test_granica_dat(tmp_path):
    proverki_granicy(zagruzit("dannye.py"), sintetika(tmp_path / "ceny.parquet"))


def test_mutaciya_granica_snyata_lovitsya(tmp_path):
    p = sintetika(tmp_path / "ceny.parquet")
    for zam in ([("return df[d < GRANITSA].reset_index(drop=True)", "return df.reset_index(drop=True)")],
                [("df = obrezat_granitsu(df)", "pass")],
                [("d < GRANITSA", "d <= GRANITSA")]):
        with pytest.raises(AssertionError):
            proverki_granicy(zagruzit("dannye.py", zam), p)


def test_granica_realnyh_cen():
    from moex_volatility.kontr import dannye
    df = dannye.zagruzit_ceny()
    assert df["date"].max() < pd.Timestamp("2026-03-02") and df["ticker"].nunique() >= 17


def proverki_stavki(m):
    r = pd.Series([0.10, 0.20], index=pd.to_datetime(["2022-01-03", "2022-01-10"]))
    daty = pd.to_datetime(["2022-01-03", "2022-01-04", "2022-01-05", "2022-01-10"])
    np.testing.assert_allclose(m.stavka_na_daty(r, daty), [0.1, 0.1, 0.1, 0.2])
    # календарные дни: пн→вт 1, вт→пн 6; первая дата — 1
    d3 = pd.to_datetime(["2022-01-03", "2022-01-04", "2022-01-10"])
    np.testing.assert_allclose(m.kalendarnye_dni(d3), [1, 1, 6])
    np.testing.assert_allclose(m.rf_za_den(r, d3), [0.1 / 365, 0.1 / 365, 0.2 / 365 * 6], atol=1e-15)
    # нет ряда на даты — отказ, а не подстановка
    try:
        m.stavka_na_daty(r, pd.to_datetime(["2021-12-31", "2022-01-03"]))
    except m.StavkaOtkaz:
        pass
    else:
        raise AssertionError("ряд не покрывает дату, а отказа нет")
    # плоские 16 % против эталона с другой ставкой не проходят допуск
    et = pd.Series(m.rf_za_den(r, d3), index=d3)
    assert m.proverit(r, et) == pytest.approx(0.0, abs=1e-15)
    plosk = pd.Series([0.16], index=pd.to_datetime(["2022-01-03"]))
    assert m.proverit(plosk, et) > 1e-4


def test_stavka_izvestnye_otvety():
    proverki_stavki(zagruzit("stavka.py"))


@pytest.mark.parametrize("zam", [
    [("    if r.isna().any():\n        raise StavkaOtkaz", "    r = r.fillna(0.16)\n    if r.isna().any():\n        raise StavkaOtkaz")],
    [("/ 365.0 * kalendarnye_dni(daty)", "/ 365.0")],
    [('cd[1:] = np.diff(d.values).astype("timedelta64[D]").astype(float)', "cd[1:] = 1.0")],
], ids=["podstavlena_16_procentov", "bez_kalendarnyh_dnej", "kalendarnye_dni_vse_edinica"])
def test_stavka_mutaciya_lovitsya(zam):
    with pytest.raises(AssertionError):
        proverki_stavki(zagruzit("stavka.py", zam))


def test_realnye_kandidaty_ne_vosproizvodyat_sohranennyj_ryad():
    """Факт K1: ни один из трёх файлов не воспроизводит total − excess; выбор — «потолок», а не молчаливое умолчание."""
    from moex_volatility.kontr import stavka
    name, ryad, tab, status = stavka.vybrat()
    assert [t[0] for t in tab] == ["fastbt_vladelec", "fig_4_0", "discovery_parquet"]
    assert min(m for _, m in tab) > stavka.DOPUSK
    assert status == "потолок" and ryad is None
