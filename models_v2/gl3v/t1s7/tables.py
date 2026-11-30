"""T1S7: решение (42) через `stat.ni_upper` против точной (FINAL + КЛ1, (59)) и против действующей рекомендованной (задание листа); принята ступень, прошедшая обе базы.
Устойчивость по годам и бумагам — графы рядом; (43); контроль HAR-RV — роль control (не принимается). Чистые функции от кадров."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.stat import core
from models_v2.gl3v.t1s import s_tables as TB
from models_v2.gl3v.t1s2 import s2_tables as T2
from models_v2.gl3v.t1s4 import s4_tables as T4

from . import spec as S


def rec_frames(h: int, window: str) -> list:
    """Ряд действующей рекомендованной (`T1s5.Z.K1E1` h = 1, `T1c10.E1` + КЛ1 h = 5): читается, не пересчитывается."""
    return [pd.read_parquet(S.base_path(h, window))]


def stability_vs(sel: pd.DataFrame, base: list, h: int, window: str) -> dict:
    """Годы и бумаги, где ряд не хуже базы: графа рядом, порога нет (87)."""
    L = core.pair_losses([sel], base, h, window)
    yr, _ = m17.m17_by_year(L, ["a", "b"], WINDOWS[window])
    tk = m17.per_ticker(L, ["a", "b"], WINDOWS[window])
    return {"years_ok": int((yr["a"] <= yr["b"]).sum()), "n_years": len(yr), "tickers_ok": int((tk["a"] <= tk["b"]).sum()), "n_tickers": len(tk)}


def decide_both(sel: pd.DataFrame, h: int) -> dict:
    """(42) против точной и против рекомендованной (оба — `stat.ni_upper`, B = 2000, seed 2811); принята — оба прошли."""
    ex = T4.decide_vs(sel, TB.exact_frames(h, "dev"), h)
    rc = T4.decide_vs(sel, rec_frames(h, "dev"), h)
    return {**ex, "m17_rec": rc["m17_exact"], "r_loss_pct": rc["loss_pct"], "r_upper90_pct": rc["upper90_pct"], "r_cond_a": rc["cond_a"], "r_cond_b": rc["cond_b"],
            "r_passed": rc["passed"], "both": bool(ex["passed"] and rc["passed"])}


def step_row(h: int, name: str, role: str, sp: S.Spec, kl: str, sel: pd.DataFrame) -> dict:
    """Строка ступени: (42) против обеих баз, устойчивость против обеих, сложность (43). Контроль HAR-RV и основа не принимаются (accepted = False)."""
    d = decide_both(sel, h)
    st = stability_vs(sel, TB.exact_frames(h, "dev"), h, "dev")
    sr = stability_vs(sel, rec_frames(h, "dev"), h, "dev")
    return {"h": h, "cand": name, "id": S.series_id(h, name), "role": role, "comps": "+".join(S.comps_of(name)) if role == "select" else "", "selected_kl": kl,
            "params": S.n_params(sp, kl), "slopes": S.n_slopes(sp), "intercepts": S.n_intercepts(sp), "hyper": S.n_hyper(sp), "components": S.n_components(sp, kl),
            "jump": sp.jump, "refits": S.refits(sp.k), "sig": sp.sig, **d, "r_years_ok": sr["years_ok"], "r_tickers_ok": sr["tickers_ok"], **st,
            "accepted": bool(role == "select" and d["both"])}


def years_ticks(sel: pd.DataFrame, h: int) -> tuple:
    """М17 по годам dev и QLIKE по бумагам: ряд, точная и рекомендованная."""
    out = []
    for base in (TB.exact_frames(h, "dev"), rec_frames(h, "dev")):
        L = core.pair_losses([sel], base, h, "dev")
        out.append((m17.m17_by_year(L, ["a", "b"], WINDOWS["dev"])[0], m17.per_ticker(L, ["a", "b"], WINDOWS["dev"])))
    (ye, te), (yr, tr) = out
    return ([{"year": int(y), "m17": float(ye.loc[y, "a"]), "m17_exact": float(ye.loc[y, "b"]), "m17_rec": float(yr.loc[y, "b"])} for y in ye.index],
            [{"ticker": t, "qlike": float(te.loc[t, "a"]), "qlike_exact": float(te.loc[t, "b"]), "qlike_rec": float(tr.loc[t, "b"])} for t in te.index])


def full_row(h: int, name: str, kl: str, sel: pd.DataFrame) -> tuple:
    """full принятой (просмотр, потолок): строка (против точной и против рекомендованной), годы, бумаги."""
    r, y, t = T2.full_row(name, h, kl, sel)
    L = core.pair_losses([sel], rec_frames(h, "full"), h, "full")
    core.require_years(L, "full")
    d = core.dm_m17([], [], h, "full", L=L)
    yr, _ = m17.m17_by_year(L, ["a", "b"], WINDOWS["full"])
    tk = m17.per_ticker(L, ["a", "b"], WINDOWS["full"])
    r |= {"id": S.series_id(h, name), "m17_rec_full": d["m17_b"], "rel_rec_pct": d["rel_pct"], "dm_p1_rec": d["p1"], "years_ok_rec": int((yr["a"] <= yr["b"]).sum()),
          "tickers_ok_rec": int((tk["a"] <= tk["b"]).sum())}
    yrs = [a | {"m17_rec": float(yr.loc[a["year"], "b"])} for a in y]
    tks = [a | {"qlike_rec": float(tk.loc[a["ticker"], "b"])} for a in t]
    return r, yrs, tks


def base_full_row(h: int) -> dict:
    """Рекомендованная на full (просмотр): её собственный ряд против точной — снимок для отчёта."""
    kl = "KL0" if h == 1 else "KL1"
    r, _, _ = T2.full_row(S.BASE_ID[h], h, kl, rec_frames(h, "full")[0])
    return r
