"""S-B10-EVAL-1 (Ж-260; `S_B10_SPEC.md`, разд. 8, 9): константы критериев и загрузка рядов. Константы — ЭТОГО файла (из спецификации), не из данных. Ничего не пишет.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Исследовательский результат на раскрытой истории, не OOS; гипотеза выбрана после просмотра S-R, S-L, S-Z, S-RCD; история раскрыта, не независимая проверка.
Публичное API:
- `THR` = {У1-S: 0,415; У2-S: 0,50; У3-S: 1,00} (%), `KTRIM` = 22, `N_HOLM` = 863, `N_WIDE` = 3431, `M_FAMILY` = 10, `ACTIVE_FROM` = 2020-08-03, `WANT` — sha16 d / t⁺ / RV (разд. 9); `KEY` = "S.B10.eval".
- `SERIES` — ряд → (parquet, колонка F, колонка слоя X1); `SHOWN` — ряды первой таблицы; `MCS_SET` — 16 рядов; `LAYERS` — слои X1 (имя → ряд); `BASES`.
- `registered_n(ckpt) -> (N, N_wide)`: из СВОЕГО ключа `S.B10.registered` (класс № 178). `load_inputs(ckpt)`: F и слои на одних датах D_M (2198), sha d / t⁺ / RV у рядов Б10, S-RCD, S-RCK; расхождение — SystemExit."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w8_diag_core as K
from models_v2.s18 import r_reg as RR

ROOT, CKPT, REP = RR.ROOT, RR.CKPT, RR.ROOT / "docs/otchety/harj_struct"
KEY, FIRST, LAST, N_D = "S.B10.eval", "2018-01-04", "2026-11-10", 2198
THR, KTRIM, N_HOLM, N_WIDE, M_FAMILY = {"У1-S": 0.415, "У2-S": 0.50, "У3-S": 1.00}, 22, 863, 3431, 10
ACTIVE_FROM = "2020-08-03"
WANT = dict(d="e2cf130efaa4c1d9", t_plus="cb083675964ec376", rv="d29d862ecbbc539f")
H = ROOT / "data/regen/harj_struct"
SERIES = {"S-B10": (H / "B10/b10.parquet", "F", "X1"), "S-B10P": (H / "B10/b10p.parquet", "F", "X1"), "S-B10C": (H / "B10/b10c.parquet", "F", "X1"),
          "S-B10S": (H / "B10/b10s.parquet", "F", "X1"), "S-B10F": (H / "B10/b10f.parquet", "F", "X1"), "S-RCK": (H / "R/rck.parquet", "F", "X1_R"),
          "S-RCD": (H / "RD/rcd.parquet", "F", "X1_R"), "S-RCKZ": (H / "Z/rckz.parquet", "F", "X1_R"), "S-RL1": (H / "L/rl1.parquet", "F", "X1_R"),
          "S-CKF": (H / "RD/ckf.parquet", "F", "X1_R"), "S-CDF": (H / "RD/cdf.parquet", "F", "X1_R")}
B10S = ("S-B10", "S-B10P", "S-B10C", "S-B10S", "S-B10F")
LAYERS = {"X1_B(%s)" % s: s for s in B10S} | {"X1_R(S-RCK)": "S-RCK"}
SHOWN = ("K1", "K2", "K3", "B_mix", "X1", "W5-G", "S-CKF", "S-CDF", "S-RCK", "S-RCKZ", "S-RL1", "S-RCD", "S-B10C", "S-B10S", "S-B10P", "S-B10F", "S-B10")
MCS_SET = ("S-B10", "S-B10P", "S-B10C", "S-B10S", "S-B10F", "S-RCK", "S-RCD", "S-RCKZ", "S-RL1", "S-CKF", "S-CDF", "W5-G", "X1", "K2", "K3", "B_mix")
BASES = ("S-RCK", "S-RCD", "S-B10P", "W5-G", "X1", "K2", "K3")


def sha16(s) -> str:
    return hashlib.sha256(np.ascontiguousarray(s.to_numpy()).tobytes()).hexdigest()[:16]


def registered_n(ckpt: Path = CKPT) -> tuple:
    own = json.loads(Path(ckpt).read_text(encoding="utf-8")).get("S.B10.registered")
    if not (isinstance(own, dict) and isinstance(own.get("n"), int) and isinstance(own.get("n_wide"), int)):
        raise SystemExit("нет S.B10.registered с N — оценка отказана")
    return own["n"], own["n_wide"]


def load_inputs(ckpt: Path = CKPT) -> dict:
    x = K.load()
    if not (len(x) == N_D and str(x["t_plus"].min().date()) == FIRST and str(x["t_plus"].max().date()) == LAST):
        raise SystemExit("окно M ≠ D_M (2198 пар, t⁺ %s…%s)" % (FIRST, LAST))
    F = {"K1": x["K1"], "K2": x["K2"], "K3": x["K3"], "B_mix": x["M"], "X1": x["F"], "W5-G": x["W5G"]}
    frames = {}
    for k, (p, fc, lc) in SERIES.items():
        a = pd.read_parquet(p)
        ok = len(a) == N_D and (a["d"].to_numpy() == x["d"].to_numpy()).all() and np.array_equal(a["rv"].to_numpy(), x["rv"].to_numpy()) and np.allclose(a["cfg8"], x["C"], rtol=1e-12, atol=0)
        if not (ok and np.isfinite(a[[fc, lc]].to_numpy()).all()):
            raise SystemExit("%s: даты, rv, cfg8 расходятся с окном M или есть нечисловые прогнозы" % k)
        if (k in B10S or k in ("S-RCD", "S-RCK")) and any(sha16(a[c]) != v for c, v in WANT.items()):
            raise SystemExit("%s: sha256 d / t⁺ / RV ≠ разд. 9 (неизменность D_M)" % k)
        frames[k], F[k] = a, a[fc]
    for lay, s in LAYERS.items():
        F[lay] = frames[s][SERIES[s][2]]
    n, nw = registered_n(ckpt)
    return dict(x=x, rv=x["rv"].to_numpy(float), tp=pd.DatetimeIndex(x["t_plus"]), d=pd.DatetimeIndex(x["d"]), F={k: np.asarray(v, float) for k, v in F.items()}, frames=frames, N=n, N_wide=nw)
