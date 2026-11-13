"""S-AM-EVAL (Ж-268; `S_AM_SPEC.md`, разд. 6, 10): константы критериев и загрузка рядов. Константы — ЭТОГО файла (из спецификации), не из данных. Ничего не пишет.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Исследовательский результат на изученной истории, не независимое подтверждение; конструкция предложена после просмотра S-C, S-R, S-RCD, Б10, N1.6, N3.4, N3.6, IV, Г1.
Публичное API:
- `THR` = {У1-S: 0,415; У2-S: 0,50; У3-S: 1,00} (%), `KTRIM` = 22, `M_FAMILY` = 10, `ACTIVE_FROM` = 2020-08-03, `KEY` = "S.AM.eval", `REG` = "S.AM.registered".
- `AMF` — S-AM, S-AMT, S-AMX, S-AMP → parquet листа AM-RUN (формат `r_walk.assemble`: F, X1_R, C, pi, … (+ theta_q у AMX)); `OTHER` — S-RCK, S-RCD; `SHOWN` — 11 рядов первой таблицы (= MCS); `LAYERS`, `LVL`.
- `paths(amdir, rck, rcd)`; `registered_n(ckpt) -> (N, N_wide, n_base, n_wide_base)`: из СВОЕГО ключа `S.AM.registered` (не максимум по `S.*.registered`, класс № 178).
- `lvl_series(d, F_am, F_rck)`: DX-LVL — F_rck·exp(среднее ln(F_am/F_rck) по календарному месяцу выпуска d); диагностический ряд, не прогноз.
- `load_inputs(ckpt, amdir, rck, rcd, feat)`: ряды на одних датах D_M (2198 пар); расхождение d, t_plus, rv, cfg8 с `rck.parquet`, нечисловой или неположительный прогноз — SystemExit; `feat` — только колонки span5, span22, trunc22 (окна, не цель)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w8_diag_core as K
from models_v2.s18 import r_reg as RR

ROOT, CKPT, REP = RR.ROOT, RR.CKPT, RR.ROOT / "docs/otchety/harj_struct"
KEY, REG, FIRST, LAST, N_D = "S.AM.eval", "S.AM.registered", "2018-01-04", "2026-11-10", 2198
THR, KTRIM, M_FAMILY, ACTIVE_FROM = {"У1-S": 0.415, "У2-S": 0.50, "У3-S": 1.00}, 22, 10, "2020-08-03"
H = ROOT / "data/regen/harj_struct"
AMDIR, RCK, RCD, FEAT = H / "AM", H / "R/rck.parquet", H / "RD/rcd.parquet", H / "AM/feat_am.parquet"
AMF = {"S-AM": "am", "S-AMT": "amt", "S-AMX": "amx", "S-AMP": "amp"}
SHOWN = ("S-AM", "S-AMT", "S-AMX", "S-AMP", "S-RCK", "S-RCD", "X1", "W5-G", "K1", "K2", "K3")
LAYERS, LVL = ("X1_R(S-AM)", "X1_R(S-RCK)"), "DX-LVL"
FAM = ("S-RCK", "S-AMT", "S-AMX", "S-AMP", "S-RCD", "X1", "W5-G", "K1", "K2", "K3")
NEED = ("d", "t_plus", "rv", "cfg8", "C", "F", "X1_R", "pi", "active", "lam", "refit_R")


def paths(amdir: Path = AMDIR, rck: Path = RCK, rcd: Path = RCD) -> dict:
    return {**{k: Path(amdir) / (v + ".parquet") for k, v in AMF.items()}, "S-RCK": Path(rck), "S-RCD": Path(rcd)}


def registered_n(ckpt: Path = CKPT) -> tuple:
    own = json.loads(Path(ckpt).read_text(encoding="utf-8")).get(REG)
    ks = ("n", "n_wide", "n_base", "n_wide_base")
    if not (isinstance(own, dict) and all(isinstance(own.get(k), int) for k in ks)):
        raise SystemExit("нет S.AM.registered с N — оценка отказана")
    return tuple(own[k] for k in ks)


def lvl_series(d, F_am, F_rck) -> np.ndarray:
    r = pd.Series(np.log(np.asarray(F_am, float) / np.asarray(F_rck, float)))
    m = r.groupby(pd.DatetimeIndex(d).to_period("M").astype(str).to_numpy()).transform("mean").to_numpy()
    return np.asarray(F_rck, float) * np.exp(m)


def _frame(k: str, p: Path, rk: pd.DataFrame) -> pd.DataFrame:
    a = pd.read_parquet(p)
    miss = [c for c in NEED + (("theta_q",) if k == "S-AMX" else ()) if c not in a]
    if miss:
        raise SystemExit("%s: нет колонок %s" % (k, ", ".join(miss)))
    ok = len(a) == N_D and (a["d"].to_numpy() == rk["d"].to_numpy()).all() and (pd.DatetimeIndex(a["t_plus"]) == pd.DatetimeIndex(rk["t_plus"])).all()
    ok = ok and np.array_equal(a["rv"].to_numpy(), rk["rv"].to_numpy()) and np.array_equal(a["cfg8"].to_numpy(), rk["cfg8"].to_numpy())
    if not ok:
        raise SystemExit("%s: d, t_plus, rv или cfg8 расходятся с rck.parquet" % k)
    f = a[["F", "X1_R", "C"]].to_numpy(float)
    if not (np.isfinite(f).all() and (f > 0).all()):
        raise SystemExit("%s: нечисловой или неположительный прогноз" % k)
    return a


def _feat(feat: Path, d) -> pd.DataFrame:
    f = pd.read_parquet(feat, columns=["span5", "span22", "trunc22"])
    if not pd.DatetimeIndex(d).isin(f.index).all():
        raise SystemExit("feat_am.parquet: нет дат окна M")
    return f.loc[pd.DatetimeIndex(d)]


def load_inputs(ckpt: Path = CKPT, amdir: Path = AMDIR, rck: Path = RCK, rcd: Path = RCD, feat: Path = FEAT) -> dict:
    n, nw, nb, nwb = registered_n(ckpt)
    ps = paths(amdir, rck, rcd)
    miss = [str(p) for p in ps.values() if not p.exists()]
    if miss or n == nb:
        raise SystemExit("нет рядов AM (%s) или допуск не пройден (N не вырос) — оценка отказана" % (", ".join(miss) or "—"))
    x, rk = K.load(), pd.read_parquet(rck)
    if not (len(x) == N_D and str(x["t_plus"].min().date()) == FIRST and str(x["t_plus"].max().date()) == LAST):
        raise SystemExit("окно M ≠ D_M (2198 пар, t⁺ %s…%s)" % (FIRST, LAST))
    if not (np.array_equal(rk["rv"].to_numpy(), x["rv"].to_numpy()) and (rk["d"].to_numpy() == x["d"].to_numpy()).all()):
        raise SystemExit("rck.parquet расходится с окном M")
    F = {"K1": x["K1"], "K2": x["K2"], "K3": x["K3"], "X1": x["F"], "W5-G": x["W5G"]}
    frames = {k: _frame(k, p, rk) for k, p in ps.items()}
    for k, a in frames.items():
        F[k] = a["F"]
    F["X1_R(S-AM)"], F["X1_R(S-RCK)"] = frames["S-AM"]["X1_R"], frames["S-RCK"]["X1_R"]
    F[LVL] = lvl_series(rk["d"], frames["S-AM"]["F"], frames["S-RCK"]["F"])
    return dict(x=x, rv=rk["rv"].to_numpy(float), tp=pd.DatetimeIndex(rk["t_plus"]), d=pd.DatetimeIndex(rk["d"]), F={k: np.asarray(v, float) for k, v in F.items()}, frames=frames,
                feat=_feat(feat, rk["d"]), N=n, N_wide=nw, n_base=nb, n_wide_base=nwb)
