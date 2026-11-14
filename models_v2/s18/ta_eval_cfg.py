"""S-TA-EVAL (Ж-269; `S_TA_SPEC.md`, разд. 6, 10): константы критериев и загрузка рядов. Константы — ЭТОГО файла (из спецификации), не из данных. Ничего не пишет.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Исследовательский результат на изученной истории, не независимое подтверждение; конструкция предложена после просмотра X1, NTP, W3, Б10, К2, N3.4, N3.6, S-RCK, S-RCD.
Публичное API:
- `THR` = {У1-S: 0,415; У2-S: 0,50; У3-S: 1,00} (%), `KTRIM` = 22, `M_FAMILY` = 10, `KEY` = "S.TA.eval", `REG` = "S.TA.registered", `SYN` = "S.TA.SYN".
- `TAF` — S-TA, S-TAC, S-TAX, S-TAP → parquet листа TA-RUN; `SHOWN` — 11 рядов первой таблицы (= MCS); `FAM` — 10 баз семейства Холма; `LAYERS`, `LVL`.
- `paths(tadir, rck, rcd)`; `registered_n(ckpt) -> (N, N_wide, n_base, n_wide_base)`: из СВОЕГО ключа `S.TA.registered` (не максимум по `S.*.registered`, класс № 178).
- `lvl_series(d, pi_ta, pi_rck, M, C, inp)`: DX-LVL (разд. 6.1) — π_lvl = σ(logit π_S-RCK + помесячное среднее (logit π_S-TA − logit π_S-RCK)), X1 и β — как у S-TA (`ta_core.final`); диагностика, не прогноз.
- `load_inputs(ckpt, tadir, rck, rcd)`: ряды на одних датах D_M (2198 пар); расхождение d, t_plus, rv с `rck.parquet` или C с `rck.C`, нечисловой или неположительный прогноз, допуск не пройден — SystemExit."""
from __future__ import annotations

import torch  # noqa: F401  (первым: конфликт OpenMP, класс № 152)

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from models_v2.s16 import x1_w8_diag_core as K
from models_v2.s18 import r_reg as RR
from models_v2.s18 import ta_core as CORE

ROOT, CKPT, REP = RR.ROOT, RR.CKPT, RR.ROOT / "docs/otchety/harj_struct"
KEY, REG, SYN, FIRST, LAST, N_D = "S.TA.eval", "S.TA.registered", "S.TA.SYN", "2018-01-04", "2026-11-10", 2198
THR, KTRIM, M_FAMILY = {"У1-S": 0.415, "У2-S": 0.50, "У3-S": 1.00}, 22, 10
H = ROOT / "data/regen/harj_struct"
TADIR, RCK, RCD = H / "TA", H / "R/rck.parquet", H / "RD/rcd.parquet"
TAF = {"S-TA": "ta", "S-TAC": "tac", "S-TAX": "tax", "S-TAP": "tap"}
SHOWN = ("S-TA", "S-TAC", "S-TAX", "S-TAP", "S-RCK", "S-RCD", "X1", "W5-G", "K1", "K2", "K3")
LAYERS, LVL = ("X1(S-TA)", "X1_R(S-RCK)"), "DX-LVL"
FAM = ("S-RCK", "S-TAC", "S-TAX", "S-TAP", "S-RCD", "X1", "W5-G", "K1", "K2", "K3")
NEED_TA = ("d", "t_plus", "rv", "C", "pi", "X1", "F", "alpha_N", "alpha_E", "alpha_eff_mean", "b", "abar_N", "abar_E")
NEED_RCK, NEED_RCD = ("d", "t_plus", "rv", "C", "pi", "X1_R", "F"), ("d", "t_plus", "rv", "F")


def paths(tadir: Path = TADIR, rck: Path = RCK, rcd: Path = RCD) -> dict:
    return {**{k: Path(tadir) / (v + ".parquet") for k, v in TAF.items()}, "S-RCK": Path(rck), "S-RCD": Path(rcd)}


def registered_n(ckpt: Path = CKPT) -> tuple:
    own = json.loads(Path(ckpt).read_text(encoding="utf-8")).get(REG)
    ks = ("n", "n_wide", "n_base", "n_wide_base")
    if not (isinstance(own, dict) and all(isinstance(own.get(k), int) for k in ks)):
        raise SystemExit("нет S.TA.registered с N — оценка отказана")
    return tuple(own[k] for k in ks)


def lvl_series(d, pi_ta, pi_rck, M, C, inp: dict) -> np.ndarray:
    pr = np.asarray(pi_rck, float)
    lt = pd.Series(logit(np.asarray(pi_ta, float)) - logit(pr))
    di = pd.DatetimeIndex(d)
    m = lt.groupby(di.year.to_numpy() * 100 + di.month.to_numpy()).transform("mean").to_numpy()
    return CORE.final(np.asarray(M, float), np.asarray(C, float), expit(logit(pr) + m), inp)


def _frame(k: str, p: Path, rk: pd.DataFrame) -> pd.DataFrame:
    need = NEED_TA if k in TAF else NEED_RCK if k == "S-RCK" else NEED_RCD
    a = pd.read_parquet(p)
    miss = [c for c in need if c not in a]
    if miss:
        raise SystemExit("%s: нет колонок %s" % (k, ", ".join(miss)))
    ok = len(a) == N_D and (a["d"].to_numpy() == rk["d"].to_numpy()).all() and (pd.DatetimeIndex(a["t_plus"]) == pd.DatetimeIndex(rk["t_plus"])).all()
    ok = ok and np.array_equal(a["rv"].to_numpy(), rk["rv"].to_numpy())
    if not ok:
        raise SystemExit("%s: d, t_plus или rv расходятся с rck.parquet" % k)
    if k in TAF and not np.array_equal(a["C"].to_numpy(), rk["C"].to_numpy()):
        raise SystemExit("%s: C ≠ rck.C (C заморожен)" % k)
    f = a[["F"]].to_numpy(float)
    if not (np.isfinite(f).all() and (f > 0).all()):
        raise SystemExit("%s: нечисловой или неположительный прогноз" % k)
    return a


def load_inputs(ckpt: Path = CKPT, tadir: Path = TADIR, rck: Path = RCK, rcd: Path = RCD) -> dict:
    n, nw, nb, nwb = registered_n(ckpt)
    ps = paths(tadir, rck, rcd)
    miss = [str(p) for p in ps.values() if not p.exists()]
    syn = json.loads(Path(ckpt).read_text(encoding="utf-8")).get(SYN)
    if miss or n == nb or not (isinstance(syn, dict) and syn.get("admitted") is True):
        raise SystemExit("нет рядов TA (%s) или допуск не пройден (N не вырос) — оценка отказана" % (", ".join(miss) or "—"))
    x, rk = K.load(), pd.read_parquet(rck)
    if not (len(x) == N_D and str(x["t_plus"].min().date()) == FIRST and str(x["t_plus"].max().date()) == LAST):
        raise SystemExit("окно M ≠ D_M (2198 пар, t⁺ %s…%s)" % (FIRST, LAST))
    if not (np.array_equal(rk["rv"].to_numpy(), x["rv"].to_numpy()) and (rk["d"].to_numpy() == x["d"].to_numpy()).all()):
        raise SystemExit("rck.parquet расходится с окном M")
    F = {"K1": x["K1"], "K2": x["K2"], "K3": x["K3"], "X1": x["F"], "W5-G": x["W5G"]}
    frames = {k: _frame(k, p, rk) for k, p in ps.items()}
    for k, a in frames.items():
        F[k] = a["F"]
    core = CORE.inputs()
    if not (pd.DatetimeIndex(core["d"]).equals(pd.DatetimeIndex(rk["d"])) and np.array_equal(core["C"], rk["C"].to_numpy(float))):
        raise SystemExit("ta_core.inputs: даты или C ≠ rck.parquet")
    F["X1(S-TA)"], F["X1_R(S-RCK)"] = frames["S-TA"]["X1"], frames["S-RCK"]["X1_R"]
    F[LVL] = lvl_series(rk["d"], frames["S-TA"]["pi"], frames["S-RCK"]["pi"], core["M"], core["C"], core)
    return dict(x=x, rv=rk["rv"].to_numpy(float), tp=pd.DatetimeIndex(rk["t_plus"]), d=pd.DatetimeIndex(rk["d"]), s=core["s"], core=core,
                F={k: np.asarray(v, float) for k, v in F.items()}, frames=frames, N=n, N_wide=nw, n_base=nb, n_wide_base=nwb)
