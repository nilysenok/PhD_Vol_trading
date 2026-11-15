"""S-RR-EVAL (Ж-273; `S_RR_SPEC.md` разд. 5, 6, 9): константы критериев, ряды и загрузка входов. Константы — ЭТОГО файла (из спецификации), не из данных. Ничего не пишет.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Исследовательский результат на изученной истории, не независимое подтверждение; механизм выбран после AC (Ж-273).
Публичное API:
- `THR` = {У1-S: 0,415; У2-S: 0,50; У3-S: 1,00} (%), `KTRIM` = 22, `M_FAMILY` = 10, `ACTIVE_FROM`; ключи `KEY` = S.RR.eval, `REG` = S.RR.registered; `CKPT`, `REP` (env RR_CKPT, RR_REP — копии для проверки).
- `RRF` — S-RRK, S-RRKl, S-RRKp, S-RRD → parquet листа RR-RUN; `SHOWN` — 11 рядов (= MCS); `FAM` — 9 баз S-RRK; `LAYERS`.
- `registered_n(ckpt) -> (N, N_wide, n_base, n_wide_base)`: из СВОЕГО ключа `S.RR.registered` (не максимум по ключам, № 178; не число строк, № 103); N = n_base + 4, N_wide = n_wide_base + 8, иначе отказ.
- `p1_true(audit)`: предусловие П1 по `RR_AUDIT.md` (RR-DEC-0 — только если не истинно).
- `theta_names(series)`: колонки θ ряда (C-D — у S-RRD, S-RCD; C-K — у прочих).
- `load_inputs(ckpt, rrdir, rck, rcd)`: ряды на одних датах D_M (2198 пар); расхождение d, t_plus, rv, cfg8 с `rck.parquet`, нечисловой или неположительный прогноз — SystemExit."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import ac_eval_cfg as AC
from models_v2.s18 import cm_model as CM
from models_v2.s18 import r_reg as RR

ROOT = RR.ROOT
CKPT = Path(os.environ.get("RR_CKPT") or RR.CKPT)
REP = Path(os.environ.get("RR_REP") or ROOT / "docs/otchety/harj_struct")
KEY, REG = "S.RR.eval", "S.RR.registered"
N_D, ACTIVE_FROM, KTRIM, M_FAMILY = AC.N_D, AC.ACTIVE_FROM, AC.KTRIM, 10
THR = dict(AC.THR)
H = ROOT / "data/regen/harj_struct"
RRDIR, RCK, RCD, FEAT = H / "RR", H / "R/rck.parquet", H / "RD/rcd.parquet", H / "AM/feat_am.parquet"
AUDIT = REP / "RR_AUDIT.md"
RRF = {"S-RRK": "rrk", "S-RRKl": "rrkl", "S-RRKp": "rrkp", "S-RRD": "rrd"}
SHOWN = ("S-RRK", "S-RRKl", "S-RRKp", "S-RRD", "S-RCK", "S-RCD", "X1", "W5-G", "K1", "K2", "K3")
LAYERS = ("X1_R(S-RRK)", "X1_R(S-RCK)")
FAM = ("S-RRKl", "S-RRKp", "S-RCK", "S-RCD", "X1", "W5-G", "K1", "K2", "K3")
ADD, ADD_WIDE = 4, 8


def num(x, f="%.4f") -> str:
    return AC.num(x, f)


def _cp(ckpt: Path) -> dict:
    return json.loads(Path(ckpt).read_text(encoding="utf-8"))


def registered_n(ckpt: Path = CKPT) -> tuple:
    own = _cp(ckpt).get(REG)
    ks = ("n", "n_wide", "n_base", "n_wide_base")
    if not (isinstance(own, dict) and all(isinstance(own.get(k), int) for k in ks)):
        raise SystemExit("нет S.RR.registered с N — оценка отказана")
    if (own["n"] - own["n_base"], own["n_wide"] - own["n_wide_base"]) != (ADD, ADD_WIDE):
        raise SystemExit("N − n_base ≠ 4 или N_wide − n_wide_base ≠ 8 — реестр противоречит спецификации")
    return tuple(own[k] for k in ks)


def p1_true(audit: Path = AUDIT) -> bool:
    return audit.exists() and "**П1 истинно.**" in audit.read_text(encoding="utf-8")


def theta_names(series: str) -> list:
    return list(CM.NAMES["CD" if series in ("S-RRD", "S-RCD") else "CK"])


def paths(rrdir: Path = RRDIR, rck: Path = RCK, rcd: Path = RCD) -> dict:
    return {**{k: Path(rrdir) / (v + ".parquet") for k, v in RRF.items()}, "S-RCK": Path(rck), "S-RCD": Path(rcd)}


def _frame(k: str, p: Path, rk: pd.DataFrame) -> pd.DataFrame:
    a = AC._frame(k, p, rk)
    miss = [c for c in theta_names(k) + ["refit_R"] if c not in a]
    if miss:
        raise SystemExit("%s: нет колонок %s" % (k, ", ".join(miss)))
    return a


def load_inputs(ckpt: Path = CKPT, rrdir: Path = RRDIR, rck: Path = RCK, rcd: Path = RCD, feat: Path = FEAT) -> dict:
    from models_v2.s16 import x1_w8_diag_core as K
    n, nw, nb, nwb = registered_n(ckpt)
    ps = paths(rrdir, rck, rcd)
    miss = [str(p) for p in ps.values() if not p.exists()]
    if miss:
        raise SystemExit("нет рядов RR (%s) — оценка отказана" % ", ".join(miss))
    x, rk = K.load(), pd.read_parquet(rck)
    if not (len(x) == N_D and str(x["t_plus"].min().date()) == AC.FIRST and str(x["t_plus"].max().date()) == AC.LAST):
        raise SystemExit("окно M ≠ D_M (2198 пар)")
    if not (np.array_equal(rk["rv"].to_numpy(), x["rv"].to_numpy()) and (rk["d"].to_numpy() == x["d"].to_numpy()).all()):
        raise SystemExit("rck.parquet расходится с окном M")
    F = {"K1": x["K1"], "K2": x["K2"], "K3": x["K3"], "X1": x["F"], "W5-G": x["W5G"]}
    frames = {k: _frame(k, p, rk) for k, p in ps.items()}
    for k, a in frames.items():
        F[k] = a["F"]
    F[LAYERS[0]], F[LAYERS[1]] = frames["S-RRK"]["X1_R"], frames["S-RCK"]["X1_R"]
    return dict(x=x, rv=rk["rv"].to_numpy(float), tp=pd.DatetimeIndex(rk["t_plus"]), d=pd.DatetimeIndex(rk["d"]), F={k: np.asarray(v, float) for k, v in F.items()}, frames=frames,
                feat=AC._feat(feat, rk["d"]), N=n, N_wide=nw, n_base=nb, n_wide_base=nwb)
