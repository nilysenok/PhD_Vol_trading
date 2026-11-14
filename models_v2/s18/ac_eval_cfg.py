"""S-AC-EVAL (Ж-271/Ж-272; `S_AC_SPEC.md` разд. 8.2–8.4, `S_AC_SPEC_ADD.md` разд. 3–4): константы критериев, ветка исхода и загрузка рядов. Константы — ЭТОГО файла (из спецификации), не из данных. Ничего не пишет.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Исследовательский результат на изученной истории, не независимое подтверждение; эксперимент предложен после результатов AL (Ж-270, AL-DEC-0д), Ж-271.
Модули замыкания `ac_syn` (ключ `S.AC.FREEZE`) НЕ импортируются: здесь только `r_reg` и (в ветке «допуск пройден») `x1_w8_diag_core`.
Публичное API:
- `THR` = {У1-S: 0,415; У2-S: 0,50; У3-S: 1,00} (%), `KTRIM` = 22, `M_FAMILY` = 13 (11 прежних строк + (i) + (iii-о)), `ACTIVE_FROM`, ключи `KEY` / `REG` / `SYN` / `OR`.
- `ACF` — S-AC, S-ACT, S-ACP, S-ACO → parquet листа AC-RUN; `SHOWN` — 11 рядов первой таблицы (= MCS); `FAM` — 10 баз S-AC; `LAYERS`, `LVL`.
- `registered_n(ckpt) -> (N, N_wide, n_base, n_wide_base)`: из СВОЕГО ключа `S.AC.registered` (не максимум по `S.*.registered`, № 178; не число строк, № 103).
- `branch(cp) -> "0p" | "0d" | "ok"`: «0p» — `S.AC.OR.verdict` = AC-DEC-0п; «0d» — `S.AC.SYN.admitted` = False; «ok» — допуск пройден (N вырос на 4); иное — SystemExit.
- `lvl_series(d, F_ac, F_act)`: DX-LVL — F_ACT·exp(среднее по месяцу выпуска ln(F_AC/F_ACT)); диагностика, не прогноз.
- `load_inputs(ckpt, acdir, rck, rcd, feat)`: ряды на одних датах D_M (2198 пар); расхождение d, t_plus, rv, cfg8 с `rck.parquet`, нечисловой или неположительный прогноз, допуск не пройден — SystemExit."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import r_reg as RR

ROOT = RR.ROOT
CKPT = Path(os.environ.get("AC_CKPT") or RR.CKPT)
REP = Path(os.environ.get("AC_REP") or ROOT / "docs/otchety/harj_struct")
KEY, REG, SYN, OR = "S.AC.eval", "S.AC.registered", "S.AC.SYN", "S.AC.OR"
FIRST, LAST, N_D = "2018-01-04", "2026-11-10", 2198
THR, KTRIM, M_FAMILY, ACTIVE_FROM = {"У1-S": 0.415, "У2-S": 0.50, "У3-S": 1.00}, 22, 13, "2020-08-03"
H = ROOT / "data/regen/harj_struct"
ACDIR, RCK, RCD, FEAT = H / "AC", H / "R/rck.parquet", H / "RD/rcd.parquet", H / "AM/feat_am.parquet"
ACF = {"S-AC": "ac", "S-ACT": "act", "S-ACP": "acp", "S-ACO": "aco"}
SHOWN = ("S-AC", "S-ACT", "S-ACP", "S-ACO", "S-RCK", "S-RCD", "X1", "W5-G", "K1", "K2", "K3")
LAYERS, LVL = ("X1_R(S-AC)", "X1_R(S-RCK)"), "DX-LVL"
FAM = ("S-ACT", "S-ACP", "S-ACO", "S-RCK", "S-RCD", "X1", "W5-G", "K1", "K2", "K3")
NEED = ("d", "t_plus", "rv", "cfg8", "C", "F", "X1_R", "pi", "active", "lam")
NEED_TIE = ("tie", "lam_other")
OTHER = ("S-RCK", "S-RCD")


def num(x, f="%.4f") -> str:
    return (f % x).replace(".", ",").replace("-", "−")


def paths(acdir: Path = ACDIR, rck: Path = RCK, rcd: Path = RCD) -> dict:
    return {**{k: Path(acdir) / (v + ".parquet") for k, v in ACF.items()}, "S-RCK": Path(rck), "S-RCD": Path(rcd)}


def _cp(ckpt: Path) -> dict:
    return json.loads(Path(ckpt).read_text(encoding="utf-8"))


def registered_n(ckpt: Path = CKPT) -> tuple:
    own = _cp(ckpt).get(REG)
    ks = ("n", "n_wide", "n_base", "n_wide_base")
    if not (isinstance(own, dict) and all(isinstance(own.get(k), int) for k in ks)):
        raise SystemExit("нет S.AC.registered с N — оценка отказана")
    return tuple(own[k] for k in ks)


def branch(cp: dict) -> str:
    """Ветка исхода по ключам: предпроверка AC-OR не пройдена → 0p; допуск AC-SYN не пройден → 0d; допуск пройден и N вырос на 4 / N_wide на 8 → ok; иначе отказ."""
    own = cp.get(REG)
    ks = ("n", "n_wide", "n_base", "n_wide_base")
    if not (isinstance(own, dict) and all(isinstance(own.get(k), int) for k in ks)):
        raise SystemExit("нет S.AC.registered с N — оценка отказана")
    grew = (own["n"] - own["n_base"], own["n_wide"] - own["n_wide_base"])
    if (cp.get(OR) or {}).get("verdict") == "AC-DEC-0п":
        return _flat(grew, "0p")
    syn = cp.get(SYN)
    if not isinstance(syn, dict) or not isinstance(syn.get("admitted"), bool):
        raise SystemExit("нет S.AC.SYN.admitted и S.AC.OR.verdict ≠ AC-DEC-0п — исход не определён")
    return _flat(grew, "0d") if not syn["admitted"] else _grown(grew)


def _flat(grew: tuple, code: str) -> str:
    if grew != (0, 0):
        raise SystemExit("ветка %s, но N вырос (%s) — реестр противоречит допуску" % (code, grew))
    return code


def _grown(grew: tuple) -> str:
    if grew != (4, 8):
        raise SystemExit("допуск пройден, но N − n_base = %d, N_wide − n_wide_base = %d (ожидается 4 и 8)" % grew)
    return "ok"


def lvl_series(d, F_ac, F_act) -> np.ndarray:
    r = pd.Series(np.log(np.asarray(F_ac, float) / np.asarray(F_act, float)))
    m = r.groupby(pd.DatetimeIndex(d).to_period("M").astype(str).to_numpy()).transform("mean").to_numpy()
    return np.asarray(F_act, float) * np.exp(m)


def _frame(k: str, p: Path, rk: pd.DataFrame) -> pd.DataFrame:
    a = pd.read_parquet(p)
    miss = [c for c in NEED + (NEED_TIE if k in ACF else ()) if c not in a]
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


def load_inputs(ckpt: Path = CKPT, acdir: Path = ACDIR, rck: Path = RCK, rcd: Path = RCD, feat: Path = FEAT) -> dict:
    from models_v2.s16 import x1_w8_diag_core as K            # импорт внутри: ветка 0p / 0d торч не требует
    n, nw, nb, nwb = registered_n(ckpt)
    ps = paths(acdir, rck, rcd)
    miss = [str(p) for p in ps.values() if not p.exists()]
    if branch(_cp(ckpt)) != "ok" or miss:
        raise SystemExit("нет рядов AC (%s) или допуск не пройден (N не вырос) — оценка рядов отказана" % (", ".join(miss) or "—"))
    x, rk = K.load(), pd.read_parquet(rck)
    if not (len(x) == N_D and str(x["t_plus"].min().date()) == FIRST and str(x["t_plus"].max().date()) == LAST):
        raise SystemExit("окно M ≠ D_M (2198 пар, t⁺ %s…%s)" % (FIRST, LAST))
    if not (np.array_equal(rk["rv"].to_numpy(), x["rv"].to_numpy()) and (rk["d"].to_numpy() == x["d"].to_numpy()).all()):
        raise SystemExit("rck.parquet расходится с окном M")
    F = {"K1": x["K1"], "K2": x["K2"], "K3": x["K3"], "X1": x["F"], "W5-G": x["W5G"]}
    frames = {k: _frame(k, p, rk) for k, p in ps.items()}
    for k, a in frames.items():
        F[k] = a["F"]
    F["X1_R(S-AC)"], F["X1_R(S-RCK)"] = frames["S-AC"]["X1_R"], frames["S-RCK"]["X1_R"]
    F[LVL] = lvl_series(rk["d"], frames["S-AC"]["F"], frames["S-ACT"]["F"])
    return dict(x=x, rv=rk["rv"].to_numpy(float), tp=pd.DatetimeIndex(rk["t_plus"]), d=pd.DatetimeIndex(rk["d"]), F={k: np.asarray(v, float) for k, v in F.items()}, frames=frames,
                feat=_feat(feat, rk["d"]), N=n, N_wide=nw, n_base=nb, n_wide_base=nwb)
