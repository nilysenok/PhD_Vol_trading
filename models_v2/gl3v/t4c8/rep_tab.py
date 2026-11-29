"""Р6-K8E, K8-5: таблицы отчёта `C8_DEV.md` — R1 по ступеням, (42), годы, бумаги, снимки `RFit` (w по месяцам), Холм по N = своим строкам обеих серий `T4C8*` (толкование (118)).

Только чтение: единицы dev `T4C8H{h}.unit_h{h}_O.pkl` (digest сверяется), реестр (число пар dev). N — число пар (id, h) kind = reg, scope = dev, id с префиксом `T4C8`: 36 + 36 (`.r2`) = 72;
пары full (`T4C8H{h}.F.full`, scope full) в N dev не входят — отчёт закрытого этапа не зависит от последующих регистраций (классы № 178/215)."""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr, stats
from models_v2.gl3v.t4c2 import rule as R
from models_v2.gl3v.t4c4 import tabs
from models_v2.gl3v.t4c8 import run_io as IO

ROW_COLS = ["h", "slot", "name", "base", "m17_base", "m17_alt", "adv_pct", "years_better", "year_worst_pct", "tickers_better", "p_dm", "p_holm_72", "a", "b", "c", "d", "e42", "f_ctl", "pass", "reason"]
FIX_NOTE = {1: "HH½", 22: "M22"}                                # пометка (114): исследовательская, после просмотра dev-диагностики


def load_unit(h: int, out=IO.OUT) -> dict:
    with open(IO.unit_path(h, out), "rb") as f:
        o = pickle.load(f)
    if IO.digest(o["u"]) != o["digest"]:
        raise ValueError(f"h{h}: digest единицы не сходится с содержимым")
    return o["u"]


def n_dev(path=reestr.REESTR) -> dict:
    """Пары dev `T4C8*` по сериям: {'всего': 72, '.r2': 36, 'первая': 36}."""
    ids = {(r["id"], r["h"]) for r in reestr.read(path) if r["kind"] == "reg" and r["scope"] == "dev" and r["id"].startswith("T4C8")}
    r2 = sum(1 for i, _ in ids if i.endswith(".r2"))
    return {"всего": len(ids), ".r2": r2, "первая": len(ids) - r2}


def holm_all(rows_by_h: dict, n: int) -> dict:
    """Холм m = n по p DM (г) всех ступеней R1 цикла: (h, имя) -> p_holm. Это справочная колонка; решение R1 — по p < 0,10 без поправки (70)."""
    keys = [(h, nm) for h in sorted(rows_by_h) for nm in rows_by_h[h]]
    adj = stats.holm(np.asarray([rows_by_h[h][nm]["p_dm"] for h, nm in keys], float), n)
    return dict(zip(keys, map(float, adj)))


def r1_table(h: int, rows: dict, ph: dict) -> pd.DataFrame:
    out = []
    for nm, r in rows.items():
        out.append(dict(h=h, slot=r["slot"], name=nm, base=r["base"], m17_base=r["m17_base"], m17_alt=r["m17_alt"], adv_pct=100 * r["adv"], years_better=r["years_better"],
                        year_worst_pct=100 * r["year_worst"], tickers_better=r["tickers_better"], p_dm=r["p_dm"], p_holm_72=ph[(h, nm)], a=r["a"], b=r["b"], c=r["c"], d=r["d"],
                        e42=r["e42"], f_ctl=r["f_ctl"], **{"pass": r["pass"]}, reason=r["reason"]))
    return pd.DataFrame(out).reindex(columns=ROW_COLS)


def ctl_lines(rows: dict) -> str:
    out = []
    for nm, r in rows.items():
        c = "; ".join(f"{k}: М17 {v['m17']:.4f}, p {v['p']:.3f}, {'не хуже и p < 0,10' if v['ok'] else 'не выполнено'}" for k, v in r["ctl"].items())
        out.append(f"- {nm} против {r['base']}: {100 * r['adv']:+.2f} %, p DM {r['p_dm']:.3f}" + (f"; контроли — {c}" if c else "; контролей карточки нет (вход слота — выход S1)")
                   + ("; прошла R1 (а)–(е)" if r["pass"] else f"; не прошла: {r['reason']}"))
    return "\n".join(out)


def simp_table(simp: list, rows: dict) -> pd.DataFrame:
    """(42)/(87): потеря М17 к ANC, верхняя граница 90 %; устойчивость — годы и бумаги, где ступень не хуже ANC (графа рядом, порога нет)."""
    return pd.DataFrame([dict(step=s["name"], loss_pct=s["loss_pct"], upper90_pct=s["upper90_pct"], years_better=rows[s["name"]]["years_better"],
                              tickers_better=rows[s["name"]]["tickers_better"], **{"pass": s["pass"]}) for s in simp])


def ser_tables(u: dict, names: list) -> dict:
    return tabs.tables(u["key"], {n: u["series"][n] for n in names}, "dev")


def years_table(u: dict, names: list) -> pd.DataFrame:
    t = ser_tables(u, names)
    return t["years"].assign(h=u["h"])[["h", "year", *names]]


def tick_table(u: dict) -> pd.DataFrame:
    """QLIKE бумаги (dev): B0, F (ряд итога цикла) и разность % (минус — F лучше)."""
    t = ser_tables(u, ["B0", "F"])["tick"]
    return t.assign(h=u["h"], delta_pct=100 * (t["F"] / t["B0"] - 1))[["h", "ticker", "B0", "F", "delta_pct"]]


def vs_series(u: dict, ln_base) -> dict:
    """F (ряд итога) против произвольного ln-ряда на dev: М17, преимущество (плюс — F лучше), p DM (Ньюи–Уэст, односторонний), как R1 (а), (г)."""
    L = R._L(u["key"], {"B": np.asarray(ln_base, float), "X": u["series"]["F"]})
    m = R.m17_dev(L, ["B", "X"], True)
    return dict(m17_base=float(m["B"]), m17_alt=float(m["X"]), adv=float(1 - m["X"] / m["B"]), p_dm=float(stats.dm(L, "B", "X", u["h"])["nw"]["p1"]))


def rfit_rows(u: dict) -> pd.DataFrame:
    """Снимки `RFit` по месяцам для всех проходов R единицы: w (общий вес якоря), θ = 0 (`point = null`), уровень."""
    out = []
    for run, d in u["rfit"].items():
        for _, r in d.iterrows():
            p = json.loads(r["params"]) if isinstance(r["params"], str) else (r["params"] or {})
            out.append(dict(h=u["h"], run=run, D=str(pd.Timestamp(r["D"]).date()), active=bool(r["active"]), theta0=bool(r["active"]) and str(r["point"]) == "null",
                            w=p.get("w") if r["active"] and str(r["point"]) != "null" else np.nan, lam=p.get("lam"), won=int(r["won"]), level_dev=float(r["level_dev"]), n_dates=int(r["n_dates"])))
    return pd.DataFrame(out, columns=["h", "run", "D", "active", "theta0", "w", "lam", "won", "level_dev", "n_dates"])


def rfit_summary(rf: pd.DataFrame) -> pd.DataFrame:
    """По проходу и году: месяцев, активных, доля θ = 0, средний/мин/макс w в активных месяцах без θ = 0 (ориентир для 'w по месяцам'; полная таблица — `C8_RFIT.csv`)."""
    d = rf.assign(year=rf["D"].str[:4])
    out = []
    for (h, run, y), g in d.groupby(["h", "run", "year"], sort=True):
        a = g[g["active"]]
        w = a["w"].dropna()
        out.append(dict(h=h, run=run, year=y, months=len(g), active=len(a), theta0_share=float(a["theta0"].mean()) if len(a) else np.nan,
                        w_mean=float(w.mean()) if len(w) else np.nan, w_min=float(w.min()) if len(w) else np.nan, w_max=float(w.max()) if len(w) else np.nan))
    return pd.DataFrame(out)


def md(d: pd.DataFrame, nd: int = 4) -> str:
    return d.round(nd).to_markdown(index=False) if len(d) else "—"
