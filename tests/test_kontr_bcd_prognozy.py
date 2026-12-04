"""K2 / G7: проверка входа (файл прогнозов), граница дат, отказ при занятом каталоге результатов."""
import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr import dannye, pozicii_c, prognozy

BUMAGI = [f"T{i:02d}" for i in range(17)]


def prog(n=6, **izm):
    """Синтетический вход: 17 бумаг, n сессий с 2022-01-03, σ ≈ 0,02."""
    daty = pd.bdate_range("2022-01-03", periods=n)
    df = pd.DataFrame([(d, t, 0.02, 0.021, 0.022) for t in BUMAGI for d in daty], columns=prognozy.KOLONKI)
    return df


def proverit(df):
    return prognozy.proverit(df, BUMAGI)


def test_horoshij_vhod_prinyat_i_otsortirovan():
    r = proverit(prog().sample(frac=1.0, random_state=1))
    assert len(r) == 17 * 6 and list(r.columns) == prognozy.KOLONKI
    assert r.equals(r.sort_values(["ticker", "date"]).reset_index(drop=True))


def _bez_kolonki(df):
    return df.drop(columns=["sigma_h5"])


def _shestnadcat(df):
    return df[df["ticker"] != "T16"]


def _lishnyaya(df):
    return pd.concat([df, df[df["ticker"] == "T00"].assign(ticker="ZZZ")])


def _nol(df):
    df.loc[3, "sigma_h1"] = 0.0
    return df


def _minus(df):
    df.loc[3, "sigma_h22"] = -0.02
    return df


def _inf(df):
    df.loc[3, "sigma_h5"] = np.inf
    return df


def _dispersiya(df):                     # σ² вместо σ: медиана 0,0004
    for c in prognozy.SIGMA:
        df[c] = df[c] ** 2
    return df


def _godovaya(df):                       # σ·√252: медиана ≈ 0,32
    for c in prognozy.SIGMA:
        df[c] = df[c] * np.sqrt(252)
    return df


def _dubl(df):
    return pd.concat([df, df.iloc[[5]]])


def _stroka(df):
    df["sigma_h1"] = df["sigma_h1"].astype(str)
    return df


def _vremya(df):
    df["date"] = df["date"] + pd.Timedelta(hours=10)
    return df


def _vse_nan(df):
    df["sigma_h22"] = np.nan
    return df


@pytest.mark.parametrize("izm,tekst", [
    (_bez_kolonki, "нет колонок"), (_shestnadcat, "бумаги не те"), (_lishnyaya, "бумаги не те"),
    (_nol, "σ <= 0"), (_minus, "σ <= 0"), (_inf, "бесконечные"), (_dispersiya, "вне \\["), (_godovaya, "вне \\["),
    (_dubl, "дубли"), (_stroka, "не числовая"), (_vremya, "время суток"), (_vse_nan, "нет ни одного значения")])
def test_otkaz_vhoda(izm, tekst):
    with pytest.raises(prognozy.PrognozyOtkaz, match=tekst):
        proverit(izm(prog()))


def test_nan_dopustim_i_schitaetsya():
    df = prog()
    df.loc[2, "sigma_h5"] = np.nan
    assert proverit(df)["sigma_h5"].isna().sum() == 1


def zapisat(tmp_path, df, imya="p.parquet"):
    p = tmp_path / imya
    df.to_parquet(p, index=False)
    return p


def _granitsa_rabotaet():
    """Строки с date >= 2026-03-02 отброшены сразу после чтения, строка 2026-03-01 осталась, число записано."""
    import tempfile
    from pathlib import Path
    df = prog(3)
    plokho = df[df["ticker"] == "T00"].iloc[:1].assign(date=dannye.GRANITSA, sigma_h1=-5.0)   # мусор после границы
    posle = df[df["ticker"] == "T01"].iloc[:1].assign(date=dannye.GRANITSA + pd.Timedelta(days=40))
    nakanune = df[df["ticker"] == "T02"].iloc[:1].assign(date=dannye.GRANITSA - pd.Timedelta(days=1))
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "p.parquet"
        pd.concat([df, plokho, posle, nakanune]).to_parquet(p, index=False)
        try:
            r, sv = prognozy.chitat(p, BUMAGI)
        except prognozy.PrognozyOtkaz:
            return False
    return (r["date"].max() == dannye.GRANITSA - pd.Timedelta(days=1)
            and sv["strok_otbrosheno_po_granice_dat"] == 2 and sv["granica_dat"] == "2026-03-02")


def test_granitsa_dat_u_prognozov():
    assert _granitsa_rabotaet()


def test_mutaciya_granitsa_snyata_u_prognozov_lovitsya(monkeypatch):
    monkeypatch.setattr(dannye, "obrezat_granitsu", lambda df, kolonka="date": df)
    assert not _granitsa_rabotaet()


def test_obrezka_do_proverok_musor_posle_granitsy_ne_otkaz(tmp_path):
    df = prog(3)
    plokho = df.iloc[:1].assign(date=dannye.GRANITSA + pd.Timedelta(days=1), sigma_h5=np.inf)
    r, sv = prognozy.chitat(zapisat(tmp_path, pd.concat([df, plokho])), BUMAGI)
    assert sv["strok_otbrosheno_po_granice_dat"] == 1 and len(r) == len(df)


def test_chitat_nichego_ne_pechataet(tmp_path, capsys):
    df = prog(3)
    prognozy.chitat(zapisat(tmp_path, pd.concat([df, df.iloc[:2].assign(date=dannye.GRANITSA)])), BUMAGI)
    assert capsys.readouterr().out == ""


def test_chitat_net_kolonki_date_i_net_fajla(tmp_path):
    with pytest.raises(prognozy.PrognozyOtkaz, match="нет колонок"):
        prognozy.chitat(zapisat(tmp_path, prog().drop(columns=["date"])), BUMAGI)
    with pytest.raises(prognozy.PrognozyOtkaz, match="нет файла"):
        prognozy.chitat(tmp_path / "net.parquet", BUMAGI)


def test_pokrytie_schitaet_sessii_bez_stroki():
    daty = pd.bdate_range("2022-01-03", periods=6)
    ceny = pd.DataFrame([(d, t) for t in BUMAGI for d in daty], columns=["date", "ticker"])
    df = prog(6)
    df = df[~((df["ticker"] == "T03") & (df["date"].isin(daty[[1, 4]])))]
    tab = prognozy.pokrytie(df, ceny).set_index("ticker")
    assert tab.loc["T03", "bez_stroki_prognoza"] == 2 and tab["bez_stroki_prognoza"].sum() == 2
    assert tab.loc["T00", "sessij_perioda"] == 6
    df.loc[(df["ticker"] == "T05") & (df["date"] == daty[0]), "sigma_h5"] = np.nan
    assert prognozy.pokrytie(df, ceny).set_index("ticker").loc["T05", "nan_sigma_h5"] == 1


def test_pokrytie_otkaz_bumaga_bez_strok_v_periode():
    daty = pd.bdate_range("2022-01-03", periods=3)
    ceny = pd.DataFrame([(d, t) for t in BUMAGI for d in daty], columns=["date", "ticker"])
    df = prog(3)
    df.loc[df["ticker"] == "T07", "date"] = pd.Timestamp("2019-01-01") + pd.to_timedelta(range(3), "D")
    with pytest.raises(prognozy.PrognozyOtkaz, match="T07"):
        prognozy.pokrytie(df, ceny)


def test_perenos_poslednej_stroki_sohranyon_i_posle_pervoj_nan():
    """Нет строки на сессию — берётся последняя (как searchsorted в process_ticker_v4); до первой строки — NaN."""
    p = pd.DataFrame({"date": pd.to_datetime(["2022-01-04", "2022-01-06"]), "ticker": "X",
                      "sigma_h1": [0.01, 0.02], "sigma_h5": [0.03, 0.04], "sigma_h22": [0.05, 0.06]})
    bary = pd.to_datetime(["2022-01-03", "2022-01-04", "2022-01-05", "2022-01-06", "2022-01-07"])
    s = pozicii_c.sigma_na_bary(p, bary)
    assert np.isnan(s["h1"][0]) and list(s["h1"][1:]) == [0.01, 0.01, 0.02, 0.02]


