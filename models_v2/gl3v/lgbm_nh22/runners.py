"""Расчёты команд ворот: `run_full` (шаги 2017–2025, обучение с опорой, слои и K1 действующим кодом, М17 full в чтениях А и Б) и `run_t19` (модель учится на парах с целью ≤ 31.12.2017,
2018 год — валидация и история слоёв, опора строк обучения и 2018–2019 — из `OPORA_T2019_h22`). Вызываются только из `vorota.main` после замка; на настоящих данных лист их не запускал.
Предел дат блока 2026-02-03 принудительно: на время расчёта `FORBIDDEN_FROM` читателей `lgbm_h22*` сдвигается на 2026-02-04 (предикат при чтении).
"""
from __future__ import annotations

import contextlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22f import frame as F, window as W22F
from models_v2.gl3v.lgbm_h22g import run as RG, window as W22G
from models_v2.gl3v.lgbm_h22k import layer, pipeline as PK, window as W22K
from models_v2.gl3v.lgbm_h22m import frame as FM, window as WM
from models_v2.gl3v.lgbm_irao import probe as P
from models_v2.gl3v.lgbm_nh22 import fit as FT, fullpanel, spec as S, sup as SU
from models_v2.gl3v.lgbm_nhc import chtenie
from models_v2.gl3v.t3 import c2final

YEARS_FULL = tuple(range(2017, 2026))
GOAL_T19 = 0.445  # цель h22 на тесте 2019 (OBSHCHEE.md)
KEYS = {"ENS": "H22-11.ENS.K", "ENSK1": "H22-18.ENSK1.K"}


@contextlib.contextmanager
def limit_dates(until: pd.Timestamp = S.LIMIT):
    """Предикаты чтения действующих окон: дата строго раньше until + 1 день (читаются в момент вызова); после расчёта значения возвращаются."""
    mods, new = (W22F, W22G, W22K, WM), until + pd.Timedelta(days=1)
    old = [m.FORBIDDEN_FROM for m in mods]
    for m in mods:
        m.FORBIDDEN_FROM = new
    try:
        yield
    finally:
        for m, v in zip(mods, old):
            m.FORBIDDEN_FROM = v


def train_members(vid: str, pr, X, y, cols, sup, years, seeds=S.SEEDS) -> dict:
    """{(член, зерно): кадр (date, ticker, rv, f) строк теста шагов `years`}; шаги — `fit_step` без предела dev (cut=None)."""
    out = {}
    for m in S.MEMBERS:
        for s in seeds:
            parts = []
            for Y in years:
                r = FT.fit_step(m, vid, pr, X, y, cols, Y, s, sup, 0, cut=None)
                te = P.split(pr, Y)[2]
                parts.append(pr.loc[te, ["date", "ticker"]].assign(rv=pr.loc[te, "y"].to_numpy(), f=P.f_of(r["raw"])))
            out[(m, s)] = pd.concat(parts, ignore_index=True)
    return out


def add_mon(D: pd.DataFrame, mon: dict) -> None:
    """Столбцы m42…m44 и mon на ключах кадра (как `lgbm_h22g.frame.add_mon`)."""
    idx = pd.MultiIndex.from_frame(D[["date", "ticker"]])
    for s in S.SEEDS:
        v = mon[s].set_index(["date", "ticker"])["f"].reindex(idx).to_numpy()
        if not np.isfinite(v).all():
            raise SystemExit("отказ: ключи ряда MON не совпали с рядом F3")
        D[f"m{s}"] = v
    D["mon"] = np.exp(np.mean([np.log(D[f"m{s}"]) for s in S.SEEDS], axis=0))


def check_dev_equal(vid: str, root, pr, X, y, cols, sup, got: dict) -> float:
    """Охрана: шаги 2017–2021 прогона full равны сохранённым dev-рядам вида побитно (до 1e-12); иначе отказ (замок остаётся)."""
    from models_v2.gl3v.lgbm_h22n import panel
    from models_v2.gl3v.lgbm_nh22 import store
    dsha, code, osha = panel.data_sha(root), store.code_sha(), store.file_sha(S.OPORA)
    worst = 0.0
    for (m, s), fr in got.items():
        for Y in S.YEARS:
            mine = fr[fr["date"].dt.year == Y]["f"].to_numpy()
            ref = P.f_of(store.load_raw(vid, m, Y, s, 0, dsha, code, osha))
            if len(mine) != len(ref):
                raise SystemExit(f"отказ: dev-часть full: шаг {Y} {m} s{s}: строк {len(mine)} ≠ {len(ref)}")
            worst = max(worst, float(np.abs(np.log(mine) - np.log(ref)).max()))
    if worst > S.TOL_KNOWN:
        raise SystemExit(f"отказ: dev-часть full не равна dev-рядам вида: max |Δ ln F| = {worst}")
    return worst


def rows_of(df: pd.DataFrame, f_ens, f_k1, prefix: str, window: str, goal: float | None) -> list:
    out = []
    for key, f in (("ENS", f_ens), ("ENSK1", f_k1)):
        d = df[["date", "ticker", "rv"]].assign(tpan=df["tp"].to_numpy(), f=np.asarray(f))  # h22: дата цели по панели (`tpan`, как в BYLO)
        for r in chtenie.READINGS:
            out.append({"what": f"{prefix} {KEYS[key]} {window} чтение {r}", "m17": chtenie.m17(d, r, window, "tpan")["m17"], "goal": goal if key == "ENS" else None})
    return out


def run_full(vid: str, root) -> dict:
    with limit_dates():
        pr, X, y, cols = fullpanel.build_matrix(root, S.LIMIT)
        sup = SU.load(pr, S.OPORA, until=S.LIMIT)
        got = train_members(vid, pr, X, y, cols, sup, YEARS_FULL)
        worst = check_dev_equal(vid, root, pr, X, y, cols, sup, got)
        cand = WM.CANDS["H22-18.ENSK1.K"]
        nomon = replace(cand, base=replace(cand.base, needs_mon=False))
        Pn = F.read_panel(root, WM.FULL)
        f3 = c2final.geo([got[("F3", s)] for s in S.SEEDS])
        e = FM.build(root, WM.FULL, nomon, "pit", None, Pn, f3, WM.CAL_PIT)
        add_mon(e.D, {s: got[("MON", s)] for s in S.SEEDS})
        ser = RG.series_of(cand.base, e)["ENS"]
        k = PK.k1_inputs(root, WM.FULL, e, Pn)
        f_k1 = layer.apply(ser, k["g2"])
    D = e.D
    rows = rows_of(D, ser, f_k1, f"H22-NH.{vid}", "full", 0.850) + rows_of(D, ser, f_k1, f"H22-NH.{vid}", "dev", None)
    rows.append({"what": f"охрана: dev-часть full = dev-ряды вида, max |Δ ln F|", "m17": worst})
    return {"series": D[["date", "ticker", "rv", "tp"]].assign(f=ser, f_k1=f_k1), "rows": rows}


def run_t19(vid: str, root) -> dict:
    from models_v2.gl3v.lgbm_h22n import panel
    from models_v2.gl3v.lgbm_nh22 import store
    from models_v2.gl3v.lgbm_nht import h1h22, guard
    from models_v2.gl3v.lgbm_t19 import cut, h22, pitk, score, t19k
    ext, log = Path(root), []
    prd = panel.build_matrix(root)[0]
    dsha, code, osha = panel.data_sha(root), store.code_sha(), store.file_sha(S.OPORA)
    hist = {}
    for m in S.MEMBERS:
        for s in S.SEEDS:
            parts = []
            for Y in (2017, 2018):
                te = P.split(prd, Y)[2]
                parts.append(prd.loc[te, ["date", "ticker"]].assign(rv=prd.loc[te, "y"].to_numpy(), f=P.f_of(store.load_raw(vid, m, Y, s, 0, dsha, code, osha))))
            hist[(m, s)] = pd.concat(parts, ignore_index=True)
    pr, X, y, _, _, cols = h22.prepare_models(ext, log)
    for idx in P.split(pr, cut.Y_TEST)[:1]:
        guard.check_train(pr, idx)  # обучение: цель и дата не позже 31.12.2017
    sup = SU.align(pr, SU.read(S.OPORA_T19, until=cut.LAST), S.LIMIT)
    got = train_members(vid, pr, X, y, cols, sup, (cut.Y_TEST,))
    fr = {s: {"f3": got[("F3", s)], "mon": got[("MON", s)]} for s in S.SEEDS}
    saved = h22.history

    def hist_of(_ext, rel, until, _log=None):
        m = "F3" if rel == h22.SAVED_F3 else "MON"
        if m == "F3":
            return c2final.geo([hist[("F3", s)] for s in S.SEEDS])
        return hist[("MON", int(rel.split(".s")[-1].split(".")[0]))]

    h22.history = hist_of
    try:
        Pn, ext_rows = h22.read_panel(ext, log), h22.read_targets(ext, log)
        D = h22.build_frame(ext, Pn, fr, log, ext_rows)
    finally:
        h22.history = saved
    days, exp = pitk.days_exp("pit", ext, log)
    new = pitk.run_cal(D, Pn, days, exp, ext, log)
    m19, vm, rows = (D["date"].dt.year == cut.Y_TEST).to_numpy(), h1h22.val_mask(D), []
    for key in ("ENS", "ENSK1"):
        t, _, _ = t19k.m17_of(D, new[key][True], m19)
        val = score.m17(score.loss_rows([D.loc[vm, ["date", "ticker", "rv"]].assign(f=np.asarray(new[key][False])[vm])], "loss"))[0]
        rows += [{"what": f"{KEYS[key]} тест 2019", "m17": t, "goal": GOAL_T19 if key == "ENS" else None}, {"what": f"{KEYS[key]} валидация 2018", "m17": val}]
    return {"series": D.loc[m19, ["date", "ticker", "rv", "tp"]].assign(f=np.asarray(new["ENS"][True])[m19], f_k1=np.asarray(new["ENSK1"][True])[m19]), "rows": rows}


RUN ={"full": run_full, "t19": run_t19}
