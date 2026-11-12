"""S-T-EVAL (Ж-262, Ж-263; `S_T_SPEC.md`, разд. 9, 11.4): константы критериев и загрузка рядов. Константы — ЭТОГО файла (из спецификации), не из данных. Ничего не пишет.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Исследовательский результат на раскрытой истории, не OOS; гипотеза выбрана после просмотра S-C, S-R, S-RCD, Б10.
Публичное API:
- `THR` = {У1-S: 0,415; У2-S: 0,50; У3-S: 1,00} (%), `KTRIM` = 22, `N_HOLM` = 868, `N_WIDE` = 3441 (ожидание из спецификации; сверка с ключом), `M_FAMILY` = 7, `ACTIVE_FROM` = 2020-08-03; `KEY` = "S.T.eval".
- `SERIES` — ряд → (parquet, колонка F, колонка слоя X1); `SHOWN` — ряды первой таблицы (разд. 9.6); `LAYERS` — слои X1; `MCS_SET` — 14 рядов; `BASES`; `TS` — пять рядов N1.6.
- `registered_n(ckpt) -> (N, N_wide)`: n, n_wide из СВОЕГО ключа `S.T.registered` (не максимум по `S.*.registered`, класс № 178), при c0 ≠ истина — SystemExit.
- `load_inputs(ckpt)`: F и слои на одних датах D_M (2198 пар); d, t_plus, rv побитно = `rck.parquet`; расхождение cfg8 или нечисловой прогноз — SystemExit; вызывает `t_reg.check`."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w8_diag_core as K
from models_v2.s18 import r_reg as RR
from models_v2.s18 import t_reg as TR

ROOT, CKPT, REP = RR.ROOT, RR.CKPT, RR.ROOT / "docs/otchety/harj_struct"
KEY, FIRST, LAST, N_D = "S.T.eval", "2018-01-04", "2026-11-10", 2198
THR, KTRIM, N_HOLM, N_WIDE, M_FAMILY = {"У1-S": 0.415, "У2-S": 0.50, "У3-S": 1.00}, 22, 868, 3441, 7
ACTIVE_FROM = "2020-08-03"
H = ROOT / "data/regen/harj_struct"
T_DIR, FEAT_T = H / "T", H / "T/feat_t.parquet"
TS = ("S-RCKT", "S-RCKTp", "S-RCKTs", "S-RCKT0", "S-RCDT")
SERIES = {"S-RCKT": (T_DIR / "rckt.parquet", "F", "X1_R"), "S-RCKTp": (T_DIR / "rcktp.parquet", "F", "X1_R"), "S-RCKTs": (T_DIR / "rckts.parquet", "F", "X1_R"),
          "S-RCKT0": (T_DIR / "rckt0.parquet", "F", "X1_R"), "S-RCDT": (T_DIR / "rcdt.parquet", "F", "X1_R"), "S-RCK": (H / "R/rck.parquet", "F", "X1_R"),
          "S-RCD": (H / "RD/rcd.parquet", "F", "X1_R"), "S-RCKZ": (H / "Z/rckz.parquet", "F", "X1_R"), "S-RL1": (H / "L/rl1.parquet", "F", "X1_R")}
LAYERS = {"X1_T(%s)" % s: s for s in TS} | {"X1_R(S-RCK)": "S-RCK"}
SHOWN = ("X1", "W5-G", "S-RCK", "S-RCD", "S-RCKT", "S-RCKTp", "S-RCKTs", "S-RCKT0", "S-RCDT", "K2", "K3", "K1", "B_mix", "S-RCKZ", "S-RL1")
MCS_SET = TS + ("S-RCK", "S-RCD", "S-RCKZ", "S-RL1", "W5-G", "X1", "K2", "K3", "B_mix")
BASES = ("S-RCK", "S-RCKTp", "W5-G", "X1", "S-RCD", "K2", "K3")
LABEL = {"S-RCKT": "кандидат", "S-RCKTp": "А1 (контроль б, перестановка)", "S-RCKTs": "А1b (сдвиг 252)", "S-RCKT0": "А2 (контроль а, константа)", "S-RCDT": "А3 (без структуры)"}


def registered_n(ckpt: Path = CKPT) -> tuple:
    cp = json.loads(Path(ckpt).read_text(encoding="utf-8"))
    own = cp.get("S.T.registered")
    if not (isinstance(own, dict) and isinstance(own.get("n"), int) and isinstance(own.get("n_wide"), int)):
        raise SystemExit("нет S.T.registered с N — оценка отказана")
    if own.get("c0") is not True:
        raise SystemExit("S.T.registered: C0 ложно — N1.6 не запускался (T-DEC-0), оценки нет")
    return own["n"], own["n_wide"]


def _frames(x, rck) -> dict:
    frames = {}
    for k, (p, fc, lc) in SERIES.items():
        a = pd.read_parquet(p)
        ok = len(a) == N_D and all(np.array_equal(a[c].to_numpy(), rck[c].to_numpy()) for c in ("d", "t_plus", "rv")) and np.allclose(a["cfg8"], x["C"], rtol=1e-12, atol=0)
        if not (ok and np.isfinite(a[[fc, lc]].to_numpy(float)).all()):
            raise SystemExit("%s: d, t_plus, rv ≠ rck.parquet побитно, cfg8 расходится с окном M или есть нечисловые прогнозы" % k)
        frames[k] = a
    return frames


def load_inputs(ckpt: Path = CKPT) -> dict:
    bad = TR.check(ckpt=ckpt)
    if bad:
        raise SystemExit("t_reg --check не проходит: " + "; ".join(bad))
    x = K.load()
    if not (len(x) == N_D and str(x["t_plus"].min().date()) == FIRST and str(x["t_plus"].max().date()) == LAST):
        raise SystemExit("окно M ≠ D_M (2198 пар, t⁺ %s…%s)" % (FIRST, LAST))
    n, nw = registered_n(ckpt)
    frames = _frames(x, pd.read_parquet(SERIES["S-RCK"][0]))
    F = {"K1": x["K1"], "K2": x["K2"], "K3": x["K3"], "B_mix": x["M"], "X1": x["F"], "W5-G": x["W5G"]} | {k: frames[k][SERIES[k][1]] for k in frames}
    F |= {lay: frames[s][SERIES[s][2]] for lay, s in LAYERS.items()}
    return dict(x=x, rv=x["rv"].to_numpy(float), tp=pd.DatetimeIndex(x["t_plus"]), d=pd.DatetimeIndex(x["d"]), F={k: np.asarray(v, float) for k, v in F.items()}, frames=frames, N=n, N_wide=nw)
