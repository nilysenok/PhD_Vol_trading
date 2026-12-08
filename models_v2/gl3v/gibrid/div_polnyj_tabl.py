"""Z21: расследование — таблица всех событий свода и их флагов в панели R7 (только чтение; панели, свод и общий код не меняются).

`python3 -m models_v2.gl3v.gibrid.div_polnyj_tabl` пишет `docs/plany/gibrid/div_polnota/{SOBYTIYA,PO_GODAM,PO_BUMAGAM}.csv`.
Флаги события: h1 — `div_*_gap_tp` на строке с tp = дата гэпа; h5 — `div_*_okno` хотя бы на одной строке окна (d < гэп ≤ tp); h22 — то же, мягкое.
Пустое значение — у бумаги нет строк окна в панели. Данные позже 27.02.2026 не читаются; 2026 год — только строки до 03.02.2026.
`ozhidaemye` — независимый пересчёт столбцов панели по правилу словаря (цикл по событиям, не слияние): панель = правило ⇒ дефекта сборки нет.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c5 import events as EV
from models_v2.gl3v.t4k1s import events as K1S

from . import puti, rasshir_sostoyanie as S

OUT = puti.REPO / "docs/plany/gibrid/div_polnota"
PANEL = puti.REPO / "data/regen/gl3v_gibrid/panel_r7"
KONEC_2026 = pd.Timestamp("2026-02-03")
COLS_DIV = ["div_s_okno", "div_s_gap_tp", "div_s_g", "div_s_g2", "div_m_okno", "div_m_gap_tp", "div_m_g", "div_m_g2"]


def panel(period: str, h: int) -> pd.DataFrame:
    """Строки панели R7; для Y2026 — только d ≤ 03.02.2026 (фильтр при чтении)."""
    f = PANEL / f"PANEL_R7_{period}_h{h}.parquet"
    fl = [("date", "<=", KONEC_2026)] if period == "Y2026" else None
    return pd.read_parquet(f, columns=["ticker", "date", "tp", *COLS_DIV], filters=fl)


def ozhidaemye(p: pd.DataFrame, ev: pd.DataFrame, close: pd.Series, pre: str) -> pd.DataFrame:
    """Столбцы `{pre}okno, gap_tp, g, g2` по правилу: событие (ticker, dps, announce_pit = дата известности, gap) входит в строку, если известность ≤ d < gap ≤ tp."""
    n = len(p)
    okno, gap_tp, dps = np.zeros(n), np.zeros(n), np.zeros(n)
    tk, d, tp = p["ticker"].to_numpy(), p["date"].to_numpy("datetime64[ns]"), p["tp"].to_numpy("datetime64[ns]")
    for e in ev.itertuples():
        m = (tk == e.ticker) & (d >= np.datetime64(e.announce_pit)) & (d < np.datetime64(e.gap)) & (tp >= np.datetime64(e.gap))
        okno[m] = 1.0
        gap_tp[m & (tp == np.datetime64(e.gap))] = 1.0
        dps[m] += e.dps
    px = close.reindex(pd.MultiIndex.from_arrays([p["ticker"], p["date"]])).to_numpy(float)
    x = np.where(okno > 0, dps / px, np.nan)
    ok = np.isfinite(x) & (x > 0) & (x < 1)
    g = np.where(ok, np.log1p(-np.where(ok, x, 0.0)), np.nan)
    g = np.where(okno > 0, g, 0.0)
    return pd.DataFrame({f"{pre}okno": okno, f"{pre}gap_tp": gap_tp, f"{pre}g": g, f"{pre}g2": np.where(ok, g ** 2, 0.0)}, index=p.index)


def chislo_rashozhdenij(p: pd.DataFrame, ev_s: pd.DataFrame, ev_m: pd.DataFrame, close: pd.Series) -> int:
    """Число (строка, столбец) панели, где столбец не равен независимому пересчёту (NaN = NaN)."""
    n = 0
    for pre, ev in (("div_s_", ev_s), ("div_m_", ev_m)):
        o = ozhidaemye(p, ev, close, pre)
        for c in o.columns:
            n += int((~np.isclose(p[c].to_numpy(float), o[c].to_numpy(float), rtol=0, atol=1e-12, equal_nan=True)).sum())
    return n


def _okno(p: pd.DataFrame | None, t: str, gap: pd.Timestamp, col: str, tp_only: bool):
    """1/0 — флаг события на строках окна; '' — строк окна нет."""
    if p is None:
        return ""
    w = p[(p["ticker"] == t) & (p["date"] < gap) & (p["tp"] >= gap)]
    w = w[w["tp"] == gap] if tp_only else w
    return "" if w.empty else int(w[col].max() > 0)


def prichina(r: dict) -> str:
    """Причина отсутствия флага h1 (строгого или мягкого) или 'est'."""
    if not r["bumaga_v_istorii"]:
        return "bumaga_ne_v_istorii_panelej"
    if r["godna_korr"] != 1:
        return f"godna_korr0:{r['prichina_svoda']}"
    if not r["v_nabore"]:
        return "ne_v_strogom_nabore_D8:tolko_agregatory"
    if r["gap"] is None:
        return "gap_vne_kalendarya"
    if r["h1_s"] == 1 and r["h1_m"] == 1:
        return "est"
    return "vne_panelej" if r["h1_s"] == "" else "NEOBJASNENO"


def tablica(svod: pd.DataFrame, hist: pd.DataFrame, ev_set: set, pan: dict) -> pd.DataFrame:
    """Одна строка на строку свода (247). `pan[(period, h)]` — панели; период — по дате гэпа (до 2025 — full, 2026 — Y2026)."""
    cal, tick = np.sort(hist["date"].unique()), set(hist["ticker"])
    rows = []
    for r in svod.itertuples():
        g = EV.gap_date(r.record_date, cal)
        per = "Y2026" if pd.notna(g) and g.year == 2026 else "full"
        gp = g if pd.notna(g) else pd.Timestamp("2200-01-01")
        t = r.ticker
        row = dict(ticker=t, record_date=r.record_date.date(), dps=r.dps_rub, announce_pit=str(r.announce_pit.date()) if pd.notna(r.announce_pit) else "",
                   godna=r.godna, godna_korr=r.godna_korr, prichina_svoda=r.prichina if isinstance(r.prichina, str) else "",
                   v_nabore=int((t, r.record_date) in ev_set), bumaga_v_istorii=int(t in tick), gap=g.date() if pd.notna(g) else None, panel=per)
        for key, h, pre, tp_only in (("h1_s", 1, "div_s_", True), ("h1_m", 1, "div_m_", True), ("h5_s", 5, "div_s_", False), ("h5_m", 5, "div_m_", False), ("h22_m", 22, "div_m_", False)):
            row[key] = _okno(pan.get((per, h)), t, gp, pre + ("gap_tp" if tp_only else "okno"), tp_only)
        row["prichina"] = prichina(row)
        rows.append(row)
    return pd.DataFrame(rows).drop(columns="bumaga_v_istorii")


def po_godam(tab: pd.DataFrame, p1: pd.DataFrame) -> pd.DataFrame:
    """По году даты гэпа: строк свода, годных (godna_korr = 1), в строгом наборе, флаги h1/h5/h22, строк панели h1 с gap_tp = 1 (= «стало»), событий без флага в наборе."""
    t = tab.assign(god=pd.to_datetime(tab["gap"]).dt.year)
    pf = p1[p1["div_s_gap_tp"] > 0].assign(god=lambda x: x["tp"].dt.year).groupby("god").size()
    g = t.groupby("god").agg(strok_svoda=("ticker", "size"), godna_korr1=("godna_korr", "sum"), v_nabore=("v_nabore", "sum"),
                             h1_s=("h1_s", lambda s: int((s == 1).sum())), h1_m=("h1_m", lambda s: int((s == 1).sum())),
                             h5_s=("h5_s", lambda s: int((s == 1).sum())), h5_m=("h5_m", lambda s: int((s == 1).sum())), h22_m=("h22_m", lambda s: int((s == 1).sum())))
    g["bez_flaga_godna_korr1"] = [int(((t["god"] == y) & (t["godna_korr"] == 1) & (t["h1_s"] != 1) & (t["panel"] == "full")).sum()) for y in g.index]
    g["panel_h1_strok_gap_tp"] = pf.reindex(g.index).fillna(0).astype(int)
    return g.reset_index()


def po_bumagam(tab: pd.DataFrame) -> pd.DataFrame:
    return tab.groupby("ticker").agg(strok_svoda=("ticker", "size"), godna_korr1=("godna_korr", "sum"), v_nabore=("v_nabore", "sum"), h1_s=("h1_s", lambda s: int((s == 1).sum()))).reset_index()


def sobrat():
    hist = S.istoriya()
    svod = pd.read_csv(EV.SVOD, parse_dates=["record_date", "announce_pit"])
    ev_s = EV.with_gap(K1S.load(True, True), np.sort(hist["date"].unique()))
    pan = {("full", h): panel("full", h) for h in (1, 5, 22)} | {("Y2026", h): panel("Y2026", h) for h in (1, 5, 22)}
    tab = tablica(svod, hist, set(zip(ev_s["ticker"], ev_s["record_date"])), pan)
    return tab, po_godam(tab, pan[("full", 1)]), po_bumagam(tab)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    tab, god, bum = sobrat()
    for name, d in (("SOBYTIYA", tab), ("PO_GODAM", god), ("PO_BUMAGAM", bum)):
        d.to_csv(OUT / f"{name}.csv", index=False)
    print(len(tab), tab["prichina"].value_counts().to_dict())


if __name__ == "__main__":
    main()
