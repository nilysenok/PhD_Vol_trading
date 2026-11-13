"""S-IV-EVAL (Ж-266/Ж-267; `S_IV_SPEC.md`, разд. 7, 11): константы критериев и загрузка рядов. Константы — ЭТОГО файла (из спецификации), не из данных. Ничего не пишет.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Исследовательский результат на изученной истории, не независимое подтверждение; конструкция предложена после просмотра S-C, S-R, S-RCD, Б10, N1.6.
Публичное API:
- `THR` = {У1-S: 0,415; У2-S: 0,50; У3-S: 1,00} (%), `KTRIM` = 22, `M_FAMILY` = 10, `ACTIVE_FROM` = 2020-08-03, `KEY` = "S.IV.eval", `REG` = "S.IV.registered".
- `IVF` — S-IV, S-IVC, S-IVL, S-IVP, S-IVF → parquet листа IV-RUN (ряд F = F0·exp(lnr), F0 = `rck.F`); `OTHER` — S-RCK, S-RCD; `SHOWN` — 12 рядов первой таблицы (= MCS_SET); `BASES`.
- `registered_n(ckpt) -> (N, N_wide, n_base)`: из СВОЕГО обязательного ключа `S.IV.registered` (не максимум по `S.*.registered`, класс № 178).
- `load_inputs(ckpt, ivdir)`: ряды на одних датах D_M (2198 пар); расхождение d, t_plus, rv с `rck.parquet`, нечисловой прогноз, F ≤ 0 — SystemExit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w8_diag_core as K
from models_v2.s18 import r_reg as RR

ROOT, CKPT, REP = RR.ROOT, RR.CKPT, RR.ROOT / "docs/otchety/harj_struct"
KEY, REG, FIRST, LAST, N_D = "S.IV.eval", "S.IV.registered", "2018-01-04", "2026-11-10", 2198
THR, KTRIM, M_FAMILY, ACTIVE_FROM = {"У1-S": 0.415, "У2-S": 0.50, "У3-S": 1.00}, 22, 10, "2020-08-03"
H = ROOT / "data/regen/harj_struct"
IVDIR = H / "IV"
IVF = {"S-IV": "iv", "S-IVC": "ivc", "S-IVL": "ivl", "S-IVP": "ivp", "S-IVF": "ivf"}
RCK = H / "R/rck.parquet"
OTHER = {"S-RCK": RCK, "S-RCD": H / "RD/rcd.parquet"}
SHOWN = ("S-IV", "S-IVC", "S-IVL", "S-IVP", "S-IVF", "S-RCK", "S-RCD", "X1", "W5-G", "K1", "K2", "K3")
FAM = ("S-RCK", "S-IVC", "S-IVP", "S-IVL", "S-RCD", "X1", "W5-G", "K1", "K2", "K3")
BASES = ("S-RCK", "S-IVC", "S-IVP", "W5-G", "X1", "S-RCD", "K1", "K2", "K3")


def paths(ivdir: Path = IVDIR) -> dict:
    return {**{k: Path(ivdir) / (v + ".parquet") for k, v in IVF.items()}, **OTHER}


def registered_n(ckpt: Path = CKPT) -> tuple:
    own = json.loads(Path(ckpt).read_text(encoding="utf-8")).get(REG)
    if not (isinstance(own, dict) and all(isinstance(own.get(k), int) for k in ("n", "n_wide", "n_base"))):
        raise SystemExit("нет S.IV.registered с N — оценка отказана")
    return own["n"], own["n_wide"], own["n_base"]


def load_inputs(ckpt: Path = CKPT, ivdir: Path = IVDIR) -> dict:
    n, nw, nb = registered_n(ckpt)
    miss = [str(p) for p in paths(ivdir).values() if not p.exists()]
    if miss or n == nb:
        raise SystemExit("нет рядов IV (%s) или допуск не пройден (N не вырос) — оценка отказана" % (", ".join(miss) or "—"))
    x = K.load()
    rk = pd.read_parquet(RCK)
    if not (len(x) == N_D and str(x["t_plus"].min().date()) == FIRST and str(x["t_plus"].max().date()) == LAST):
        raise SystemExit("окно M ≠ D_M (2198 пар, t⁺ %s…%s)" % (FIRST, LAST))
    F = {"K1": x["K1"], "K2": x["K2"], "K3": x["K3"], "X1": x["F"], "W5-G": x["W5G"]}
    frames = {}
    for k, p in paths(ivdir).items():
        a = pd.read_parquet(p)
        ok = len(a) == N_D and (a["d"].to_numpy() == rk["d"].to_numpy()).all() and (pd.DatetimeIndex(a["t_plus"]) == pd.DatetimeIndex(rk["t_plus"])).all()
        ok = ok and (np.array_equal(a["rv"].to_numpy(), rk["rv"].to_numpy()) if "rv" in a else True)
        if not ok:
            raise SystemExit("%s: даты, t_plus или rv расходятся с rck.parquet" % k)
        f = (rk["F"].to_numpy(float) * np.exp(a["lnr"].to_numpy(float))) if k in IVF else a["F"].to_numpy(float)
        if not (np.isfinite(f).all() and (f > 0).all()):
            raise SystemExit("%s: нечисловой или неположительный прогноз" % k)
        frames[k], F[k] = a, f
    if not (np.array_equal(rk["rv"].to_numpy(), x["rv"].to_numpy()) and (rk["d"].to_numpy() == x["d"].to_numpy()).all() and np.allclose(frames["S-RCK"]["F"], F["S-RCK"], rtol=0, atol=0)):
        raise SystemExit("rck.parquet расходится с окном M")
    return dict(x=x, rv=rk["rv"].to_numpy(float), tp=pd.DatetimeIndex(rk["t_plus"]), d=pd.DatetimeIndex(rk["d"]), F={k: np.asarray(v, float) for k, v in F.items()}, frames=frames, pi=rk["pi"].to_numpy(float), N=n, N_wide=nw)
