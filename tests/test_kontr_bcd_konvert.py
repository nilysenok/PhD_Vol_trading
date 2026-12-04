"""K2 / G8: конвертер новых рядов (date, ticker, rv, f[, tp]) → файл прогнозов; только синтетика и исходный файл."""
import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr import dannye, konvert, prognozy


def ryad(n=4, f=0.0004, rv=0.0005, tickers=("A", "B")):
    daty = pd.bdate_range("2022-01-03", periods=n)
    return pd.DataFrame([(d, t, rv, f * (1 + 0.1 * i), d + pd.tseries.offsets.BDay(1)) for t in tickers for i, d in enumerate(daty)],
                        columns=["date", "ticker", "rv", "f", "tp"])


def tri(**kw):
    return {"h1": ryad(**kw), "h5": ryad(f=0.0009, **kw), "h22": ryad(f=0.0016, **kw)}


def _znaet_koren():
    """f = 0,0004 → σ = 0,02; f = 0,0009 → 0,03; f = 0,0016 → 0,04 (ручной расчёт)."""
    try:
        tab, _ = konvert.sobrat(tri())
    except konvert.KonvertOtkaz:
        return False
    first = tab[(tab["ticker"] == "A")].iloc[0]
    return (abs(first["sigma_h1"] - 0.02) < 1e-15 and abs(first["sigma_h5"] - 0.03) < 1e-15
            and abs(first["sigma_h22"] - 0.04) < 1e-15)


def test_izvestnyj_otvet_sigma_ravna_kornyu_iz_f():
    assert _znaet_koren()
    tab, sved = konvert.sobrat(tri())
    assert list(tab.columns) == prognozy.KOLONKI and len(tab) == 8
    assert sved["h1"]["mediana_sigma"] == pytest.approx(np.sqrt(0.0004 * 1.15), rel=0.05)


def test_mutaciya_bez_kornya_lovitsya(monkeypatch):
    monkeypatch.setattr(konvert, "v_sigma", lambda f: np.asarray(f, dtype=float))
    assert not _znaet_koren()          # σ = f = 0,0004 → вне допустимого масштаба: отказ; тест «знает корень» не проходит


def test_data_ne_sdvigaetsya_i_tp_ne_ispolzuetsya_v_vyhode():
    tab, _ = konvert.sobrat(tri())
    assert set(tab["date"]) == set(pd.bdate_range("2022-01-03", periods=4)) and "tp" not in tab.columns


def test_lnf_gibrida():
    r = {h: d.assign(lnf=np.log(d["f"])).drop(columns=["f"]) for h, d in tri().items()}
    tab, _ = konvert.sobrat(r, stolbec="lnf")
    assert tab[tab["ticker"] == "A"].iloc[0]["sigma_h1"] == pytest.approx(0.02, abs=1e-15)


def test_otkaz_sigma_vmesto_dispersii():
    r = tri()
    r["h1"] = r["h1"].assign(f=np.sqrt(r["h1"]["f"]))          # на вход подана σ: медиана f / медиана rv ≈ 40
    with pytest.raises(konvert.KonvertOtkaz, match="шкала f"):
        konvert.sobrat(r)


def test_otkaz_godovoj_dispersii():
    with pytest.raises(konvert.KonvertOtkaz, match="вне"):
        konvert.sobrat({h: ryad(f=0.3, rv=0.3) for h in konvert.GORIZONTY})


@pytest.mark.parametrize("izm,tekst", [
    (lambda d: d.drop(columns=["f"]), "нет колонок"),
    (lambda d: pd.concat([d, d.iloc[[1]]]), "дубли"),
    (lambda d: d.assign(f=-d["f"]), "f <= 0"),
    (lambda d: d.assign(f=np.where(d.index == 1, np.inf, d["f"])), "бесконечные"),
    (lambda d: d.assign(tp=d["date"] - pd.Timedelta(days=1)), "tp не позже"),
])
def test_otkazy_ryada(izm, tekst):
    r = tri()
    r["h5"] = izm(r["h5"])
    with pytest.raises(konvert.KonvertOtkaz, match=tekst):
        konvert.sobrat(r)


def test_nuzhny_tri_ryada():
    with pytest.raises(konvert.KonvertOtkaz, match="три ряда"):
        konvert.sobrat({"h1": ryad(), "h5": ryad()})


def test_granitsa_dat_v_konvertere():
    r = tri()
    r["h1"] = pd.concat([r["h1"], ryad(n=1).assign(date=dannye.GRANITSA, f=-1.0)])      # мусор после границы
    tab, sved = konvert.sobrat(r)
    assert sved["h1"]["strok_otbrosheno_po_granice_dat"] == 2 and tab["date"].max() < dannye.GRANITSA


def test_mutaciya_granitsa_snyata_v_konvertere_lovitsya(monkeypatch):
    monkeypatch.setattr(dannye, "obrezat_granitsu", lambda df, kolonka="date": df)
    r = tri()
    pozdno = dannye.GRANITSA + pd.Timedelta(days=3)
    r["h1"] = pd.concat([r["h1"], ryad(n=1).assign(date=pozdno, tp=pozdno + pd.Timedelta(days=1))])
    tab, _ = konvert.sobrat(r)
    assert tab["date"].max() >= dannye.GRANITSA        # без обрезки строка после границы остаётся — тест границы её бы поймал


def test_obratnoe_preobrazovanie_na_ishodnom_fajle_pobitno():
    """σ → f = σ² → σ: на исходном файле совпадает точно; результат принимается проверкой входа команды."""
    from moex_volatility.kontr import pozicii_a
    src = pd.read_parquet(dannye.DATA / "data" / "vpred_aligned.parquet")
    r = {h: src[["date", "ticker"]].assign(f=src[f"sigma_{h}"] ** 2, rv=src[f"sigma_{h}"] ** 2) for h in konvert.GORIZONTY}
    tab, _ = konvert.sobrat(r)
    sr = src.sort_values(["ticker", "date"]).reset_index(drop=True)
    for c in prognozy.SIGMA:
        a, b = tab[c].to_numpy(), sr[c].to_numpy()
        assert np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])
    assert tab[["date", "ticker"]].equals(sr[["date", "ticker"]])
    prognozy.proverit(tab, pozicii_a.spisok_bumag())


def test_main_pishet_fajl_ne_perezapisyvaet(tmp_path):
    for h, d in tri().items():
        d.to_parquet(tmp_path / f"{h}.parquet", index=False)
    arg = [a for h in konvert.GORIZONTY for a in (f"--{h}", str(tmp_path / f"{h}.parquet"))]
    out = tmp_path / "prog.parquet"
    assert konvert.main(arg + ["--out", str(out)]) == 0
    pol = pd.read_parquet(out)
    assert list(pol.columns) == prognozy.KOLONKI and (tmp_path / "prog.konvert.json").exists()
    isxod = out.read_bytes()
    assert konvert.main(arg + ["--out", str(out)]) == 2 and out.read_bytes() == isxod
