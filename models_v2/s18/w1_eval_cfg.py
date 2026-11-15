"""W1-EVAL (Ж-274 пп. 6, 8, 9; `docs/otchety/harj_struct/W1/W1_STAT_PLAN.md`): константы плана, роли рядов, N из СВОЕГО ключа и загрузка входов. Константы — ЭТОГО файла (из плана), не из данных. Ничего не пишет.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории, не независимое подтверждение.
Публичное API:
- `V` = "w1-eval-1"; `TEAMS` = A…F; `N_BASE`, `NW_BASE` = 885 / 3475; `RES`, `RES_W` = 48 / 96; `RMAX` = 8; `N_W1`, `NW_W1` = 933 / 3571; `M_WAVE` = 12; `ACTIVE_FROM`; `T_SHA`, `P_SHA` — sha256 дат D_M.
- `CONTROLS` — S-RCK, S-RCD, X1, W5-G, K1, K2, K3; `ROLES` = main / abl / ctrl / var / diag; `abl_of(rows)` — база главной абляции: строка `abl` или архивный контроль из поля `abl` строки main (поправка П1 плана).
- `Paths(root)` — пути (env `W1_ROOT` — копия для проверки): `ckpt`, `w1` (ряды), `rep` (документы), `rck`, `rcd`, `team_dir(X)`, `team_rep(X)`, `summary`, `plan`.
- `registered(cp, X) -> dict`: ключ `S.W1.<X>.registered`; N, N_wide — только из него (не максимум по ключам, № 178; не число строк, № 103); проверка значений плана разд. 5, иначе SystemExit.
- `roles(cp, X, reg_path) -> (rows, remark)`: строки с ролью и базой (разд. 2 плана); источник — `roles` ключа, затем REG.json при совпадении `reg_sha256`, затем REG.json с замечанием.
- `dates_sha(d, tp) -> (sha t⁺, sha пар)`; `load_inputs(X, paths, controls=None, sha=(T_SHA, P_SHA)) -> dict`: ряды команды и контроли на D_M (`F` — прогнозы, `L` — дневные потери строк diag без F); отказ при расхождении d, t_plus, rv с rck, F ≤ 0 / не конечен, parquet без регистрации, id без parquet, коллизии имён."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

V = "w1-eval-1"
TEAMS = ("A", "B", "C", "D", "E", "F")
N_BASE, NW_BASE, RES, RES_W, RMAX, M_WAVE = 885, 3475, 48, 96, 8, 12
N_W1, NW_W1 = N_BASE + RES, NW_BASE + RES_W
N_D, ACTIVE_FROM = 2198, "2020-08-03"
T_SHA = "09e01f40b0b7cad96605f3df411ccba151c7ecdaceac78b8b15114ea9523b5ca"
P_SHA = "eac29f43cafc1add278b50771182b8ec95eadc3dc81f90db7a2a92db562b776d"
CONTROLS = ("S-RCK", "S-RCD", "X1", "W5-G", "K1", "K2", "K3")
ROLES = ("main", "abl", "ctrl", "var", "diag")
ROOT = Path(__file__).resolve().parents[2]


def reg_key(x: str) -> str:
    return "S.W1.%s.registered" % x


def eval_key(x: str) -> str:
    return "S.W1.%s.eval" % x


class Paths:
    def __init__(self, root: Path | None = None):
        r = Path(root or os.environ.get("W1_ROOT") or ROOT)
        self.root = r
        self.ckpt = r / "docs/otchety/harj_x1/CHECKPOINT.json"
        self.trials = r / "docs/otchety/harj_x1/ALL_TRIALS.csv"
        self.w1 = r / "data/regen/harj_struct/W1"
        self.rep = r / "docs/otchety/harj_struct/W1"
        self.rck = r / "data/regen/harj_struct/R/rck.parquet"
        self.rcd = r / "data/regen/harj_struct/RD/rcd.parquet"
        self.summary = self.rep / "W1_SUMMARY.csv"
        self.plan = self.rep / "W1_STAT_PLAN.md"

    def team_dir(self, x: str) -> Path:
        return self.w1 / x

    def team_rep(self, x: str) -> Path:
        return self.rep / x


def sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_cp(p: Path) -> dict:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def team(x: str) -> str:
    if x not in TEAMS:
        raise SystemExit("команда %r не из A…F" % x)
    return x


def registered(cp: dict, x: str) -> dict:
    """N и N_wide — из своего ключа; значения — по плану разд. 5 (резерв 8 × 6 одинаков для всех команд)."""
    k = cp.get(reg_key(team(x)))
    ks = ("n", "n_base", "n_wide", "n_wide_base", "rows")
    if not (isinstance(k, dict) and all(isinstance(k.get(f), int) for f in ks) and isinstance(k.get("ids"), list)):
        raise SystemExit("нет %s с n, n_base, n_wide, n_wide_base, rows, ids — оценка отказана" % reg_key(x))
    want = dict(n=N_W1, n_base=N_BASE, n_wide=NW_W1, n_wide_base=NW_BASE)
    bad = ["%s = %s ≠ %s" % (f, k[f], v) for f, v in want.items() if k[f] != v]
    if not 1 <= k["rows"] <= RMAX:
        bad.append("rows = %d вне 1…%d" % (k["rows"], RMAX))
    if len(k["ids"]) != k["rows"] or len(set(k["ids"])) != len(k["ids"]):
        bad.append("ids (%d) ≠ rows (%d) или повторы" % (len(k["ids"]), k["rows"]))
    if bad:
        raise SystemExit("%s противоречит W1_STAT_PLAN.md разд. 5: %s — оценка отказана" % (reg_key(x), "; ".join(bad)))
    return k


def _rows_from(manifest: list) -> list:
    """Плана разд. 2: явная `role`; без неё — «кандидат…» → main, первая «контроль…» → abl (только если ни у одной строки нет явной роли abl), прочие «контроль…» → ctrl, иное → var."""
    out, abl_taken = [], any(r.get("role") == "abl" or r.get("abl") for r in manifest)
    for r in manifest:
        st, role = str(r.get("status", "")), r.get("role")
        if not role:
            role = ("main" if st.startswith("кандидат") else ("ctrl" if abl_taken else "abl") if st.startswith("контроль") else "diag" if st.startswith("диагностика") else "var")
            abl_taken = abl_taken or role == "abl"
        out.append(dict(id=str(r["id"]), name=str(r.get("name", "")), role=role, base=str(r.get("base") or "S-RCK"), abl=str(r.get("abl") or "")))
    return out


def abl_of(rows: list) -> str:
    """База главной абляции: id строки `abl` или архивный контроль из поля `abl` строки main (поправка П1)."""
    m = [r for r in rows if r["role"] == "main"][0]
    return m["abl"] or [r["id"] for r in rows if r["role"] == "abl"][0]


def roles(cp: dict, x: str, reg_path: Path) -> tuple:
    k, remark = registered(cp, x), ""
    if isinstance(k.get("roles"), (list, dict)) and k["roles"]:          # пустые `roles` ключа = ролей нет → правило разд. 2 по REG.json (sha сверяется ниже)
        src = k["roles"]
        src = [dict(id=i, **(v if isinstance(v, dict) else dict(role=v))) for i, v in src.items()] if isinstance(src, dict) else src
        rows = _rows_from(src)
        names = {r["id"]: r["name"] for r in (json.loads(reg_path.read_text(encoding="utf-8"))["rows"] if reg_path.exists() else [])}
        for r in rows:
            r["name"] = r["name"] or names.get(r["id"], "")
    else:
        if not reg_path.exists():
            raise SystemExit("нет ролей в ключе и нет %s — оценка отказана" % reg_path)
        if k.get("reg_sha256") and k["reg_sha256"] != sha(reg_path):
            raise SystemExit("%s изменён после регистрации (reg_sha256 ключа не совпал) — оценка отказана" % reg_path.name)
        if not k.get("reg_sha256"):
            remark = "роли не закреплены ключом регистрации (взяты из REG.json)"
        rows = _rows_from(json.loads(reg_path.read_text(encoding="utf-8"))["rows"])
    ids = [r["id"] for r in rows]
    bad = [] if sorted(ids) == sorted(k["ids"]) else ["id манифеста %s ≠ id ключа %s" % (ids, k["ids"])]
    cnt = {q: sum(r["role"] == q for r in rows) for q in ROLES}
    arch = [r["abl"] for r in rows if r["role"] == "main" and r["abl"]]
    bad += [] if cnt["main"] == 1 and cnt["abl"] + len(arch) == 1 else ["main %d, abl %d, архивная абляция %s (нужно: один main и одна абляция)" % (cnt["main"], cnt["abl"], arch)]
    bad += ["архивная абляция %r не из контролей %s" % (a, CONTROLS) for a in arch if a not in CONTROLS]
    bad += ["поле abl у не-main строки %s" % r["id"] for r in rows if r["abl"] and r["role"] != "main"]
    bad += ["неизвестная роль %r у %s" % (r["role"], r["id"]) for r in rows if r["role"] not in ROLES]
    bad += ["id %s совпадает с именем контроля" % i for i in ids if i in CONTROLS]
    bad += ["база %r у %s не контроль и не ряд команды" % (r["base"], r["id"]) for r in rows if r["role"] == "var" and r["base"] not in CONTROLS + tuple(ids)]
    if bad:
        raise SystemExit("роли команды %s: %s — оценка отказана" % (x, "; ".join(bad)))
    return rows, remark


def dates_sha(d, tp) -> tuple:
    t = pd.DatetimeIndex(tp).strftime("%Y-%m-%d")
    dd = pd.DatetimeIndex(d).strftime("%Y-%m-%d")
    return (hashlib.sha256(("\n".join(t) + "\n").encode()).hexdigest(), hashlib.sha256(("\n".join(dd + "," + t) + "\n").encode()).hexdigest())


def frame(name: str, p: Path, rk: pd.DataFrame, diag: bool = False) -> pd.DataFrame:
    """d, t_plus, rv побитно = rck; F конечен и > 0. Строка `diag` без F — колонка `loss` (конечна, ≥ 0; поправка П1 п. 2)."""
    a = pd.read_parquet(p)
    loss_only = diag and "F" not in a and "loss" in a
    miss = [c for c in ("d", "t_plus", "rv") + (() if loss_only else ("F",)) if c not in a]
    if miss:
        raise SystemExit("%s: нет колонок %s" % (name, ", ".join(miss)))
    ok = len(a) == len(rk) and (pd.DatetimeIndex(a["d"]) == pd.DatetimeIndex(rk["d"])).all() and (pd.DatetimeIndex(a["t_plus"]) == pd.DatetimeIndex(rk["t_plus"])).all()
    if not (ok and np.array_equal(a["rv"].to_numpy(float), rk["rv"].to_numpy(float))):
        raise SystemExit("%s: d, t_plus или rv ≠ rck.parquet побитно — оценка отказана" % name)
    if loss_only:
        v = a["loss"].to_numpy(float)
        if not (np.isfinite(v).all() and (v >= 0).all()):
            raise SystemExit("%s: loss не конечна или < 0 — оценка отказана" % name)
        return a
    f = a["F"].to_numpy(float)
    if not (np.isfinite(f).all() and (f > 0).all()):
        raise SystemExit("%s: F не конечен или ≤ 0 на %d датах — оценка отказана" % (name, int((~(np.isfinite(f) & (f > 0))).sum())))
    return a


def real_controls(rk: pd.DataFrame) -> dict:
    """K1, K2, K3, X1, W5-G — загрузчик окна M (как `rr_eval_cfg.load_inputs`); только чтение."""
    from models_v2.s16 import x1_w8_diag_core as K
    x = K.load()
    if not (len(x) == len(rk) and np.array_equal(rk["rv"].to_numpy(float), x["rv"].to_numpy(float)) and (pd.DatetimeIndex(rk["d"]) == pd.DatetimeIndex(x["d"])).all()):
        raise SystemExit("окно M расходится с rck.parquet")
    return {"K1": x["K1"], "K2": x["K2"], "K3": x["K3"], "X1": x["F"], "W5-G": x["W5G"]}


def load_inputs(x: str, paths: Paths | None = None, controls=None, sha_want: tuple = (T_SHA, P_SHA)) -> dict:
    ps = paths or Paths()
    cp = read_cp(ps.ckpt)
    k = registered(cp, x)
    rows, remark = roles(cp, x, ps.team_rep(x) / "REG.json")
    rk = pd.read_parquet(ps.rck)
    if len(rk) != N_D or dates_sha(rk["d"], rk["t_plus"]) != tuple(sha_want):
        raise SystemExit("rck.parquet: не 2198 пар или sha дат ≠ пакету — оценка отказана")
    td = ps.team_dir(x)
    have = sorted(p.stem for p in td.glob("*.parquet")) if td.exists() else []
    ids = [r["id"] for r in rows]
    extra, miss = sorted(set(have) - set(ids)), sorted(set(ids) - set(have))
    if extra or miss:
        raise SystemExit("команда %s: parquet без регистрации %s, зарегистрированные без parquet %s — оценка отказана" % (x, extra, miss))
    rl = {r["id"]: r["role"] for r in rows}
    frames = {i: frame(i, td / (i + ".parquet"), rk, rl[i] == "diag") for i in ids}
    frames["S-RCK"], frames["S-RCD"] = frame("S-RCK", ps.rck, rk), frame("S-RCD", ps.rcd, rk)
    F = {n: a["F"].to_numpy(float) for n, a in frames.items() if "F" in a}
    L = {n: a["loss"].to_numpy(float) for n, a in frames.items() if "F" not in a}
    for n, v in (controls(rk) if controls else real_controls(rk)).items():
        v = np.asarray(v, float)
        if not (len(v) == N_D and np.isfinite(v).all() and (v > 0).all()):
            raise SystemExit("контроль %s: не 2198 конечных положительных значений" % n)
        F[n] = v
    ins = {str(p.relative_to(ps.root)) if ps.root in p.parents else str(p): sha(p) for p in [td / (i + ".parquet") for i in ids] + [ps.rck, ps.rcd, ps.team_rep(x) / "REG.json"] if p.exists()}
    return dict(team=x, rows=rows, remark=remark, key=k, N=k["n"], N_wide=k["n_wide"], rv=rk["rv"].to_numpy(float), tp=pd.DatetimeIndex(rk["t_plus"]), d=pd.DatetimeIndex(rk["d"]),
                F=F, L=L, frames=frames, inputs=ins)
