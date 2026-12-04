"""L3: сверка пересчитанных позиций S5/S6 с сохранёнными позициями диссертации."""
import numpy as np
import pandas as pd

from l3_proverka import ROOT

WF = ROOT / "moex_volatility" / "results" / "final" / "strategies" / "walkforward_v4"
ETALONY = [WF / "daily_positions_pre2026.parquet", WF / "daily_positions_2026.parquet"]
STRATEGII = ["S5_PivotPoints", "S6_VWAP"]
KLYUCH = ["strategy", "approach", "ticker", "test_year"]
GOD_OT = 2022
EPS = 1e-9


def zagruzit_etalon():
    """Сохранённые позиции daily S5/S6 за 2022–2026 (2022–2025 — pre2026, 2026 — отдельный файл)."""
    chasti = [pd.read_parquet(p) for p in ETALONY]
    e = pd.concat(chasti, ignore_index=True)
    e = e[e["strategy"].isin(STRATEGII) & (e["tf"] == "daily") & (e["test_year"] >= GOD_OT)]
    return e.copy()


def sverit(novye, etalon):
    """Таблица по (стратегия, подход, бумага, год): дни, доля совпавших, ненулевые дни."""
    n = novye[novye["test_year"] >= GOD_OT]
    m = n.merge(etalon, on=KLYUCH + ["date"], how="outer", suffixes=("_n", "_e"), indicator=True)
    sovp = (m["_merge"] == "both") & (np.abs(m["position_n"] - m["position_e"]) <= EPS)
    m = m.assign(sovp=sovp, nz_n=m["position_n"].fillna(0) != 0, nz_e=m["position_e"].fillna(0) != 0,
                 tolko_n=m["_merge"] == "left_only", tolko_e=m["_merge"] == "right_only")
    g = m.groupby(KLYUCH, sort=True).agg(
        dney=("sovp", "size"), sovpalo=("sovp", "sum"), tolko_novye=("tolko_n", "sum"),
        tolko_etalon=("tolko_e", "sum"), nenulevyh_novye=("nz_n", "sum"),
        nenulevyh_etalon=("nz_e", "sum")).reset_index()
    g["dolya_sovpavshih"] = g["sovpalo"] / g["dney"]
    return g


def sverit_gorizont(parametry):
    """Горизонт σ по (стратегия, подход, бумага, год) B/C/D против v4_horizon_selections.csv."""
    ref = pd.read_csv(WF / "tables" / "v4_horizon_selections.csv")
    ref = ref[ref["strategy"].isin(STRATEGII) & (ref["test_year"] >= GOD_OT)]
    # в v4_horizon_selections.csv годы 2022–2025; горизонты 2026 (из прогона 2025 года) сверять не с чем
    p = parametry[parametry["approach"].isin(["B", "C", "D"]) & (parametry["test_year"] >= GOD_OT)
                  & (parametry["test_year"] <= 2025)]
    m = p.merge(ref, on=KLYUCH, how="outer", suffixes=("_novyj", "_etalon"), indicator=True)
    # у C без допустимой конфигурации (fallback C=A, V41:937-945) горизонта нет: у нас NaN, в эталоне '?'
    bez = m["gorizont"].isna() & (m["horizon"] == "?")
    m["bez_gorizonta_fallback_A"] = bez
    m["sovpal"] = (m["_merge"] == "both") & ((m["gorizont"] == m["horizon"]) | bez)
    return m.drop(columns=["parametry_json"]).sort_values(KLYUCH).reset_index(drop=True)


def itog(tablica):
    """'OK' либо список несовпадений (по ключам, где доля < 1)."""
    plohie = tablica[tablica["dolya_sovpavshih"] < 1.0]
    if plohie.empty:
        return "OK"
    return "НЕСОВПАДЕНИЯ:\n" + "\n".join(
        f"  {r.strategy} {r.approach} {r.ticker} {r.test_year}: {r.dolya_sovpavshih:.4f} "
        f"(дней {r.dney}, только новые {r.tolko_novye}, только эталон {r.tolko_etalon})"
        for r in plohie.itertuples())
