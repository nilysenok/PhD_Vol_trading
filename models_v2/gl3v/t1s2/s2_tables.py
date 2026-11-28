"""T1S2: решение (42) через `stat.ni_upper` (база — точная, толкование (59)), устойчивость по годам и бумагам (87), full, измерение времени (88)."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from models_v2.gl3v.common import data, m17, wf
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.stat import core, series as SS
from models_v2.gl3v.t1 import engine, feat, fit
from models_v2.gl3v.t1s import s_tables as TB

from . import s2_calc as C, s2_spec as S

THREADS, REPS, TICK = 1, 15, "SBER"  # число потоков и повторов измерения времени; бумага для замера


def refs() -> dict:
    """Снимок чисел эталонов из FIX (точная и текущая простейшая) для отчётов: закрытые отчёты не читают живой манифест (класс № 178)."""
    out = {}
    for h in S.HS:
        for key, (sid, kl) in (("exact", S.EXACT), ("current", (S.BASE_ID[h], "KL1"))):
            v = SS.find_version(h, sid, kl)
            out[f"h{h}.{key}"] = {"series_id": sid, "kl": kl, "m17_dev": v["numbers"]["m17_dev"], "m17_full": v["numbers"]["m17_full"]}
    return out


def stability(sel: pd.DataFrame, h: int, window: str) -> dict:
    """Годы и бумаги, где ряд не хуже точной (87): графа рядом, порога нет."""
    L = core.pair_losses([sel], TB.exact_frames(h, window), h, window)
    yr, _ = m17.m17_by_year(L, ["a", "b"], WINDOWS[window])
    tk = m17.per_ticker(L, ["a", "b"], WINDOWS[window])
    return {"years_ok": int((yr["a"] <= yr["b"]).sum()), "n_years": len(yr), "tickers_ok": int((tk["a"] <= tk["b"]).sum()), "n_tickers": len(tk)}


def current_frames(h: int) -> list:
    """Кадры текущей простейшей версии (55) на dev: h1 — T1S.S1, h5 — K6x0 (обе с КЛ1); читаются, обучения нет."""
    return SS.version_frames(SS.find_version(h, S.BASE_ID[h], "KL1"), "dev")


def step_row(name: str, comps: tuple, h: int, sp: S.Spec, kl: str, sel: pd.DataFrame, secs: float) -> dict:
    """Строка кандидата: правило (42) против точной, устойчивость, сложность (43), потеря против текущей простейшей (справочно)."""
    base = current_frames(h)
    return {"cand": name, "comps": "+".join(comps), "h": h, "selected_kl": kl, "params": S.n_params(sp, kl), "components": S.n_components(sp, kl),
            "slopes": len(sp.regs), "refit_k": sp.k, "refits": S.refits(sp.k), **TB.decide(sel, h), **stability(sel, h, "dev"),
            "loss_vs_current_pct": TB.loss_pct([sel], base, h), "seconds": secs}


def full_row(name: str, h: int, kl: str, sel: pd.DataFrame) -> tuple:
    """full кандидата (просмотр, потолок): строка, годы, бумаги; устойчивость — из годов и бумаг."""
    r, y, t = TB.full_row(name, h, kl, sel)
    r["years_ok"] = sum(a["m17"] <= a["m17_exact"] for a in y)
    r["tickers_ok"] = sum(a["qlike"] <= a["qlike_exact"] for a in t)
    r["n_years"], r["n_tickers"] = len(y), len(t)
    return r, y, t


def _one_ticker(p: pd.DataFrame, tick: str) -> pd.DataFrame:
    return p[p["ticker"] == tick].reset_index(drop=True) if tick else p


def _train_test(p: pd.DataFrame, X: np.ndarray, ok: np.ndarray, h: int, cfg: dict) -> tuple:
    pr = data.pairs(p, h)
    st = wf.split(pr, 2021, 0, cfg["rule"], cfg["freq"], cfg["window"], 0)
    tr, _ = engine._train_idx(cfg, st, pr, None, 2021)
    tr = tr[ok[tr]]
    return X[tr], np.log(pr.loc[tr, "y"].to_numpy() + 1e-10), p["ticker"].to_numpy()[tr], X[st.test], p["ticker"].to_numpy()[st.test]


def _median_ms(fn) -> float:
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts))


def time_version(p: pd.DataFrame, X: np.ndarray, ok: np.ndarray, het: str, h: int) -> dict:
    """Одно обучение шага 2021 и прогноз его теста при THREADS потоках: медиана REPS повторов, мс; одна бумага TICK и вся панель (88)."""
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": het})
    out = {}
    with threadpool_limits(THREADS):
        for label, scope in (("one", TICK), ("panel", "")):
            keep = (p["ticker"] == TICK).to_numpy() if scope else np.ones(len(p), bool)
            q, Xq, okq = p[keep].reset_index(drop=True), X[keep], ok[keep]
            Xt, yt, kt, Xe, ke = _train_test(q, Xq, okq, h, cfg)
            mod = fit.fit(Xt, yt, kt, het, None)
            out[f"fit_ms_{label}"] = _median_ms(lambda: fit.fit(Xt, yt, kt, het, None))
            out[f"pred_ms_{label}"] = _median_ms(lambda: fit.predict(mod, Xe, ke))
    return out


def time_spec(p: pd.DataFrame, sp: S.Spec, h: int) -> dict:
    X, ok = C.x_of(p, sp.regs)
    return time_version(p, X, ok, sp.het, h)


def time_exact(p: pd.DataFrame, h: int) -> dict:
    """Точная версия (FINAL): регрессоры d, w, m + блок скачков К0, свой свободный член бумаги (`fe`)."""
    X, ok = feat.build(p, engine.cfg_full({"timing": "d0", "jump": "k0", "het": "fe"}))
    return time_version(p, X, ok, "fe", h)
