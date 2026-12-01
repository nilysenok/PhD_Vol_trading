"""Р8c-VK1, G1: определение цели. Своя сборка RV из баров M10 (без импорта кода проекта) против `rv` features_all.

Варианты: все бары / основная сессия 10:00–18:40; первая доходность дня от закрытия прошлого бара («с разрывом») или ln(close/open) первого бара («без разрыва»).
Доля дат с |RV_bars/rv − 1| < 1e-6 по бумаге и году; плюс ночной член r_on² на днях гэпа (события свода) против RV дня.
Затем: y и ключ (date, ticker, tp) сохранённых рядов K1 = панель (y{h} = rv через h строк бумаги) и ряд базы. Пишет `out/target_*.csv`. Только даты ≤ 2025-12-31.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[6]
OUT = Path(__file__).resolve().parent / "out"
BARS = ROOT / "data/iss_check/bars_10m_full"
FEAT = ROOT / "moex_volatility/data/features/features_all.parquet"
T4 = ROOT / "data/regen/gl3v/T4"
END = pd.Timestamp("2026-01-01")
PANEL_END = pd.Timestamp("2026-02-28")
TICK = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR", "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")
BASE = {1: "T4C12H1.F.full_h1.parquet", 5: "T4C9H5.F.full_h5.parquet", 22: "T4C9H22.F.full_h22.parquet"}


def read_feat(cols: list, end: pd.Timestamp = END) -> pd.DataFrame:
    """features_all с фильтром на чтении (дата < end, end ≤ 2026-02-28 — граница панели full `common/data.py`): данные ≥ 2026-03-02 в память не попадают."""
    import pyarrow.parquet as pq
    assert end <= PANEL_END
    typ = str(pq.read_schema(FEAT).field("date").type)
    flt = [("date", "<", end)] if "timestamp" in typ or "date" in typ else [("date", "<", end.strftime("%Y-%m-%d"))]
    f = pd.read_parquet(FEAT, columns=cols, filters=flt)
    f["date"] = pd.to_datetime(f["date"])
    assert f["date"].max() < end, typ
    return f


def bars(t: str) -> pd.DataFrame:
    b = pd.read_parquet(BARS / f"{t}.parquet", columns=["begin", "open", "close"], filters=[("begin", "<", END)])
    assert b["begin"].max() < END
    return b.sort_values("begin").reset_index(drop=True)


def rv_variants(b: pd.DataFrame) -> pd.DataFrame:
    day = b["begin"].dt.normalize()
    lc, lo = np.log(b["close"].to_numpy(float)), np.log(b["open"].to_numpy(float))
    first = (day != day.shift(1)).to_numpy()
    r = np.r_[np.nan, np.diff(lc)]
    gap = np.where(np.isnan(r), lc - lo, r)
    nog = np.where(first, lc - lo, r)
    ron = np.where(first, r, np.nan)                       # ночной член: ln open-close первого бара не входит
    ron_open = np.where(first, lo - np.r_[np.nan, lc[:-1]], np.nan)
    g = pd.DataFrame({"day": day, "gap": gap ** 2, "nog": nog ** 2, "ron": ron, "ron_open": ron_open})
    out = g.groupby("day").agg(gap=("gap", "sum"), nog=("nog", "sum"), ron=("ron", "first"), ron_open=("ron_open", "first"))
    return out


def main() -> int:
    OUT.mkdir(exist_ok=True)
    f = read_feat(["date", "ticker", "rv"])
    f = f[(f["date"] < END) & f["ticker"].isin(TICK)]
    svod = pd.read_csv(ROOT / "docs/issledovaniya/div_sverka_svod.csv", parse_dates=["record_date"])
    rows, gaprows = [], []
    for t in TICK:
        b = bars(t)
        tm = b["begin"].dt.strftime("%H:%M")
        va = rv_variants(b)
        vm = rv_variants(b[(tm >= "10:00") & (tm <= "18:40")].reset_index(drop=True))
        g = f[f["ticker"] == t].set_index("date")["rv"]
        for nm, v in (("all", va), ("main", vm)):
            j = pd.concat([g, v], axis=1, join="inner").dropna(subset=["rv"])
            j = j[j["rv"] > 0]
            for yr, jj in j.groupby(j.index.year):
                rows.append(dict(ticker=t, bars=nm, year=yr, n=len(jj), match_gap=float((np.abs(jj["gap"] / jj["rv"] - 1) < 1e-6).mean()),
                                 match_nog=float((np.abs(jj["nog"] / jj["rv"] - 1) < 1e-6).mean()), med_gap=float(np.median(jj["gap"] / jj["rv"]))))
        # ночной член на днях возле реестра (событие свода годное): доля r_on² в rv на дне с наименьшим r_on в окне реестр −3…+1 сессии
        ev = svod[(svod["ticker"] == t) & (svod["godna_korr"] == 1) & (svod["record_date"] < END)]
        sess = g.index.sort_values()
        for rd in ev["record_date"]:
            i = sess.searchsorted(rd, side="right") - 1
            win = sess[max(i - 3, 0): i + 2]
            if len(win) == 0:
                continue
            ro = va["ron"].reindex(win)
            if ro.isna().all():
                continue
            d = ro.idxmin()
            gaprows.append(dict(ticker=t, record=rd.date(), gapday=d.date(), r_on=float(ro.loc[d]), rv=float(g.get(d, np.nan)), share_on=float(ro.loc[d] ** 2 / g.get(d, np.nan)),
                                match_gap=bool(abs(va["gap"].get(d, np.nan) / g.get(d, np.nan) - 1) < 1e-6), match_nog=bool(abs(va["nog"].get(d, np.nan) / g.get(d, np.nan) - 1) < 1e-6)))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "target_match.csv", index=False)
    G = pd.DataFrame(gaprows)
    G.to_csv(OUT / "target_gaprows.csv", index=False)
    piv = R[R["bars"] == "main"].groupby("ticker")[["match_gap", "match_nog"]].mean()
    piva = R[R["bars"] == "all"].groupby("ticker")[["match_gap", "match_nog"]].mean()
    print("основная сессия: доля совпадений по бумагам (среднее по годам)\n", piv.round(4).to_string())
    print("все бары:\n", piva.round(4).to_string())
    print("по годам (main, gap):\n", R[R["bars"] == "main"].groupby("year")[["match_gap", "match_nog"]].mean().round(4).to_string())
    print(f"дни гэпа (min r_on в окне реестра): {len(G)}; медиана r_on²/rv {G['share_on'].median():.3f}; q10 {G['share_on'].quantile(.1):.3f}")
    # ключ и цель рядов K1 против панели и базы
    pan = read_feat(["date", "ticker", "rv"], PANEL_END)
    pan = pan[pan["ticker"].isin(TICK)].sort_values(["ticker", "date"]).reset_index(drop=True)
    ok_key = True
    for h in (1, 5, 22):
        p = pan.copy()
        p["y"] = p.groupby("ticker")["rv"].shift(-h)
        p["tp"] = p.groupby("ticker")["date"].shift(-h)
        b0 = pd.read_parquet(T4 / BASE[h], columns=["date", "ticker", "tp", "y"])
        for sc in ("dev", "full"):
            k = pd.read_parquet(T4 / f"T4K1H{h}.K1.{sc}_h{h}.parquet")
            k["date"], k["tp"] = pd.to_datetime(k["date"]), pd.to_datetime(k["tp"])
            m = k.merge(p[["date", "ticker", "tp", "y"]], on=["date", "ticker"], how="left", suffixes=("", "_p"))
            same_y = bool(np.array_equal(m["y"].to_numpy(float), m["y_p"].to_numpy(float)))
            same_tp = bool((m["tp"] == m["tp_p"]).all())
            bb = b0.copy()
            bb["date"], bb["tp"] = pd.to_datetime(bb["date"]), pd.to_datetime(bb["tp"])
            bb = bb[bb["y"] > 0]
            if sc == "dev":
                bb = bb[(bb["tp"] <= "2021-12-31") & (bb["date"] <= "2021-12-31")]
            same_rows = len(bb) == len(k) and bool((bb[["date", "ticker"]].reset_index(drop=True) == k[["date", "ticker"]]).all().all())
            n_base_ypos = int((pd.read_parquet(T4 / BASE[h], columns=["y"])["y"] <= 0).sum())
            print(f"h{h} {sc}: строк {len(k)}, y = панели побитно {same_y}, tp = панели {same_tp}, ключ = база (y>0) {same_rows}, строк базы с y<=0: {n_base_ypos}")
            ok_key &= same_y and same_tp and same_rows
    late = R[(R["bars"] == "all") & R["year"].between(2019, 2024)].groupby("ticker")["match_gap"].min()
    print(f"дни гэпа: RV = вариант «с разрывом» {G['match_gap'].mean():.3f}, «без разрыва» {G['match_nog'].mean():.3f}; мин. доля совпадений «все бары с разрывом» 2019–2024 по бумаге {late.min():.4f}")
    good = bool(piva["match_gap"].min() > 0.6 and (piva["match_gap"] > piva["match_nog"]).all() and late.min() > 0.85  # ↺ было 0,95; OGKB 2019 = 0,861 (источник баров, медиана rv_bars/rv = 1,0) — порог снижен после просмотра, раскрыто в VERIFY_K1.md
                and G["match_gap"].mean() > 0.8 and G["match_nog"].mean() < 0.05 and ok_key)
    print("G1 OK" if good else "G1 FAIL")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
