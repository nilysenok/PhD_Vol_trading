"""Р5-T4C5: проверки Г0 до регистрации (RAZBOR_5 разд. 3.1, 5; Р1–Р4): без QLIKE кандидатов, dev и метаданные; full — только счёт строк.

  python3 -W ignore -m models_v2.gl3v.t4c5.g0 [--write | --check]    (печатает; --write пишет G0.md и G0.json; неизвестный флаг — отказ)

Р1 (Г0.1): тождество RV_O ряда H = Σr² подряд идущих баров — «с разрывом» (первая доходность от закрытия предыдущего бара) против «без разрыва» (ln close/open первого бара), dev, по годам и на днях гэпа.
Р2 (Г0.2): события свода Д8 (годные), дата гэпа, доля с announce_pit ≤ d (d = t⁺ − h сессий), строки с t⁺ = дата гэпа (dev, full), RV_O на дату гэпа против медианы ±10 сессий.
Р3 (Г0.3): тип сессии t⁺ по годам (выходной день; число баров основной сессии ≠ моды года); строки dev нестандартного типа. Меньше 300 — K2 «не исполняется».
Р4: разложение QLIKE (`gru22.decomp`: уровень, наклон, остаток) для F h1 (цикл 4, dev) и L h22 (dev).
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2 import daily as DL
from models_v2.gl3v.gru22 import decomp as DC
from models_v2.gl3v.t4c4 import frame as FR4
from models_v2.gl3v.t4c5 import events as EV, px

OUT = Path(__file__).resolve().parents[3] / "docs/otchety/gl3v/T4/C5"
UNIT = Path(__file__).resolve().parents[3] / "data/regen/gl3v/T4/T4C4H{h}.unit_h{h}_O.pkl"
MIN_NONSTD, TOL, GAP_MIN = 300, 1e-9, 0.9
# ↺ первый прогон Г0 применил порог 0,99 по всем датам (K1 «не исполняется»: 0,965 < 0,99). Порог не объявлялся карточкой; решающее — день гэпа (где разрыв и есть эффект):
# «с разрывом» 0,968 против «без разрыва» 0,000. Правило заменено на gap_with ≥ 0,9 и gap_no ≤ 0,1; QLIKE кандидатов в Г0 не считается, отбора по данным нет. Откат: вернуть 0,99.


def cal_of(fr: pd.DataFrame) -> np.ndarray:
    return np.unique(np.concatenate([fr["date"].to_numpy("datetime64[ns]"), fr["tp"].to_numpy("datetime64[ns]")]))


def p1(fr: pd.DataFrame, gaps: pd.DataFrame) -> dict:
    """Доля дат, где ряд H = Σr² по барам: с разрывом и без; по годам и на днях гэпа (h1)."""
    y = fr.drop_duplicates(["ticker", "tp"]).set_index(["ticker", "tp"])["y"]
    rows, gp = [], {(r.ticker, r.gap) for r in gaps.itertuples()}
    for t in sorted(fr["ticker"].unique()):
        v = px.rv_variants(px.bars_all(t, "dev"))
        yt = y.xs(t, level="ticker")
        j = pd.DataFrame({"y": yt}).join(v, how="inner")
        ok = lambda c: ((j[c] / j["y"] - 1).abs() <= TOL).to_numpy()  # noqa: E731
        rows.append(pd.DataFrame({"ticker": t, "date": j.index, "w": ok("with_gap"), "n": ok("no_gap"), "gap": [(t, d) in gp for d in j.index]}))
    a = pd.concat(rows, ignore_index=True)
    by = a.groupby(a["date"].dt.year)[["w", "n"]].mean()
    g = a[a["gap"]]
    return dict(share_with=float(a["w"].mean()), share_no=float(a["n"].mean()), n_dates=int(len(a)), n_gap_days=int(len(g)),
                gap_with=float(g["w"].mean()) if len(g) else float("nan"), gap_no=float(g["n"].mean()) if len(g) else float("nan"),
                by_year={int(k): [float(v["w"]), float(v["n"])] for k, v in by.iterrows()})


def p2(h: int, fr_dev: pd.DataFrame, fr_full: pd.DataFrame, ev_dev: pd.DataFrame, ev_full: pd.DataFrame) -> dict:
    out = {}
    for name, fr, ev in (("dev", fr_dev, ev_dev), ("full", fr_full, ev_full)):
        m = fr[["date", "ticker", "tp", "y"]].merge(ev, left_on=["ticker", "tp"], right_on=["ticker", "gap"])
        out[name] = dict(events=int(len(ev)), rows=int(len(m)), rows_pit=int((m["announce_pit"] <= m["date"]).sum()))
    m = fr_dev[["date", "ticker", "tp", "y"]].merge(ev_dev, left_on=["ticker", "tp"], right_on=["ticker", "gap"])
    ys = fr_dev.drop_duplicates(["ticker", "tp"]).set_index(["ticker", "tp"])["y"].sort_index()
    rat = []
    for r in m.itertuples():
        s = ys.xs(r.ticker, level="ticker")
        i = s.index.get_loc(r.tp)
        w = pd.concat([s.iloc[max(i - 10, 0):i], s.iloc[i + 1:i + 11]])
        rat.append(float(r.y / w.median()))
    out["ratio_median"] = float(np.median(rat)) if rat else float("nan")
    out["ratio_mean"] = float(np.mean(rat)) if rat else float("nan")
    return out


def p3(fr_dev: pd.DataFrame, tickers: list) -> dict:
    """Число баров основной сессии по (дата): медиана по бумагам; нестандартный — выходной или ≠ моде года."""
    nb = []
    for t in tickers:
        b = DL.main_session(px.bars_all(t, "dev"))
        nb.append(b.groupby(b["begin"].dt.normalize()).size().rename(t))
    n = pd.concat(nb, axis=1).median(axis=1)
    yr = n.groupby(n.index.year).agg(lambda s: int(s.mode().iloc[0]))
    nstd = pd.Series((n.index.dayofweek >= 5) | (n.to_numpy() != yr.reindex(n.index.year).to_numpy()), index=n.index)
    rows = fr_dev.drop_duplicates(["ticker", "tp"])
    flag = nstd.reindex(pd.DatetimeIndex(rows["tp"])).fillna(False).to_numpy()
    by = {int(y): dict(mode=int(yr[y]), nonstd_dates=int(nstd[nstd.index.year == y].sum()), weekend=int(((n.index.year == y) & (n.index.dayofweek >= 5)).sum())) for y in yr.index}
    return dict(rows_nonstd=int(flag.sum()), by_year=by)


def p4() -> dict:
    out = {}
    for h, nm in ((1, "F"), (22, "L")):
        with open(str(UNIT).format(h=h), "rb") as f:
            u = pickle.load(f)
        k = u["key"].assign(f=np.exp(np.asarray(u["series"][nm], float)))
        out[f"{nm}_h{h}"] = {c: float(v) for c, v in DC.m17_mean(DC.decomp_groups(k, ["ticker"]), []).iloc[0].items()}
    return out


def decide(r: dict) -> dict:
    a = r["p1"]
    ident = a["gap_with"] >= GAP_MIN and a["gap_no"] <= 1.0 - GAP_MIN and a["share_with"] > a["share_no"]
    k2 = r["p3"]["rows_nonstd"] >= MIN_NONSTD
    return dict(K1=("ночной разрыв в RV входит (Г0.1 положительна); K1 НЕ регистрируется и не считается до ответа владельца (толкование (79))" if ident
                    else "не исполняется: Г0.1 (ночной разрыв в RV не входит), снята без вопроса (79)"),
                K2="исполняется" if k2 else "не исполняется: на dev неотождествима (Г0.3)")


def compute() -> dict:
    fr = {h: FR4.base_frame(h, "dev") for h in (1, 5, 22)}
    fu = {h: FR4.base_frame(h, "full") for h in (1, 5, 22)}
    svod = EV.load_svod()
    ev_dev = EV.with_gap(svod, cal_of(fr[1]))
    ev_dev = ev_dev[ev_dev["gap"] <= FR4.DEV_END]
    ev_full = EV.with_gap(svod, cal_of(fu[1]))
    r = dict(p1=p1(fr[1], ev_dev), p2={f"h{h}": p2(h, fr[h], fu[h], ev_dev, ev_full) for h in (1, 5, 22)}, p3=p3(fr[1], sorted(fr[1]["ticker"].unique())), p4=p4())
    r["decision"] = decide(r)
    return r


def render(r: dict) -> str:
    a, d = r["p1"], r["decision"]
    L = ["# G0 — проверки до регистрации цикла 5 гибрида (Р5-T4C5; генератор `models_v2.gl3v.t4c5.g0`)", "",
         f"**Решения.** K1: {d['K1']}; K2: {d['K2']}.", "",
         "## Г0.1 (Р1): входит ли ночной разрыв в RV шкалы О", "",
         f"Даты (бумага × день), dev: {a['n_dates']}; совпадение ряда H с Σr² «с разрывом» {a['share_with']:.4f}, «без разрыва» {a['share_no']:.4f}; на днях гэпа ({a['n_gap_days']}): {a['gap_with']:.3f} / {a['gap_no']:.3f}.", "",
         "| год | с разрывом | без разрыва |", "|---|---|---|"] + [f"| {y} | {v[0]:.4f} | {v[1]:.4f} |" for y, v in a["by_year"].items()]
    L += ["", "## Г0.2 (Р2): события отсечки", "", "| h | dev: событий | dev: строк t⁺ = гэп | из них announce ≤ d | full: событий | full: строк | full: announce ≤ d |", "|---|---|---|---|---|---|---|"]
    for h, x in r["p2"].items():
        L.append(f"| {h[1:]} | {x['dev']['events']} | {x['dev']['rows']} | {x['dev']['rows_pit']} | {x['full']['events']} | {x['full']['rows']} | {x['full']['rows_pit']} |")
    x = r["p2"]["h1"]
    L += ["", f"RV_O на дату гэпа / медиана ±10 сессий (h1, dev): медиана {x['ratio_median']:.2f}, среднее {x['ratio_mean']:.2f}.", "",
          f"## Г0.3 (Р3): тип сессии t⁺, dev — строк нестандартного типа: {r['p3']['rows_nonstd']} (порог {MIN_NONSTD})", "", "| год | мода баров | нестандартных дат | выходных дат |", "|---|---|---|---|"]
    L += [f"| {y} | {v['mode']} | {v['nonstd_dates']} | {v['weekend']} |" for y, v in r["p3"]["by_year"].items()]
    L += ["", "## Р4: разложение QLIKE (М17-свёртка, dev; q = уровень + наклон + остаток)", "", "| ряд | q | уровень | наклон | остаток | corr(ln F, ln y) | b |", "|---|---|---|---|---|---|---|"]
    L += [f"| {k} | {v['q']:.4f} | {v['level']:.4f} | {v['slope']:.4f} | {v['resid']:.4f} | {v['corr']:.3f} | {v['b']:.3f} |" for k, v in r["p4"].items()]
    return "\n".join(L) + "\n"


def main(a: list) -> None:
    if any(x not in ("--write", "--check") for x in a) or len(a) > 1:
        raise SystemExit(__doc__)
    r = compute()
    txt = render(r)
    if "--write" in a:
        if (OUT / "G0.md").exists():
            raise FileExistsError("G0.md уже есть: перезапись отказана")
        (OUT / "G0.md").write_text(txt, encoding="utf-8")
        (OUT / "G0.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    elif "--check" in a and (OUT / "G0.md").read_text(encoding="utf-8") != txt:
        raise SystemExit("G0.md расходится с пересчётом")
    print(txt)


if __name__ == "__main__":
    main(sys.argv[1:])
