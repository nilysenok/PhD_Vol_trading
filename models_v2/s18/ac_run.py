"""S-AC-RUN (Ж-271/Ж-272; `S_AC_SPEC.md`, разд. 8.2): прогон S-ACT, S-ACO, S-AC, S-ACP на реальных данных (RV t⁺ читается впервые здесь — после регистрации и допуска AC-SYN).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. QLIKE и сравнения не считаются (лист AC-EVAL).
API: `gate()` — отказ без `S.AC.registered`, при ветке не "ok", непустом `ac_reg.check()`, id вне реестра, чужом sha rck / rcd / w5g; ДО чтения RV.
`FEATURES`: AMT → (None, act), AM → (aco, ac), AMP → (None, acp); один `al_rule.walk2(am_walk.ctx(kind))` на вид признаков, AMT первым. Угол «календарь × старая» — S-RCK:
старая процедура AMT сверяется с `rck.parquet` в памяти (R.G2), не записывается (S-ACOT не строится).
`compute(kind, positions)` — боевой путь и прогона, и проверки (№ 182 в); `run(which, positions)` — запись `AC/*.parquet` атомарно, отказ перезаписи, только в `ac_reg.AC_DIR`
(`positions` — одно окно для проверки на копиях; CLI его не передаёт). Запуск: `python3 -W ignore -m models_v2.s18.ac_run --run AMT|AM|AMP|all | --check | --check-inputs`.
`--check` только читает (хэши до и после): сторож, sha, вложение S-ACT / S-RCK на одном активном месяце боевым путём + порча должна ловиться. Пути: AC_TRIALS, AC_CKPT, AC_DIR, AM_RCK."""
from __future__ import annotations

import torch  # noqa: F401  (первым, класс № 152)
import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

from models_v2.s18 import ac_reg as REG
from models_v2.s18 import am_run as AR

torch.set_num_threads(1)
OUT, RCK, ROOT = REG.AC_DIR, AR.RCK, REG.ROOT
FROZEN = {RCK: AR.RCK_SHA16, ROOT / "data/regen/harj_struct/RD/rcd.parquet": "88b6b8e2e25fc3dc", ROOT / "data/regen/harj_x1/W5/w5g.parquet": "0ae40e1bcc7691e1"}
FEATURES = {"AMT": (None, "act"), "AM": ("aco", "ac"), "AMP": (None, "acp")}


def _sha16(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def frozen_bad() -> list:
    return ["sha256 %s %s ≠ %s (AC-M13, R.G2)" % (p.name, _sha16(p) if p.exists() else "нет файла", s) for p, s in FROZEN.items() if not p.exists() or _sha16(p) != s]


def gate() -> None:
    cp = json.loads(REG.CKPT.read_text(encoding="utf-8"))
    if REG.KEY not in cp:
        raise SystemExit("ac_run: нет ключа %s — реестр до прогноза (№ 30), прогон отказан" % REG.KEY)
    if REG.branch(cp) != "ok":
        raise SystemExit("ac_run: нет пройденного допуска %s (admitted = True) — прогон отказан" % REG.SYN)
    bad = REG.check()
    if bad:
        raise SystemExit("ac_run: ac_reg --check: %s — прогон отказан" % "; ".join(bad))
    for i in REG.IDS:
        REG.require(i)
    bad = frozen_bad()
    if bad:
        raise SystemExit("ac_run: %s — прогон отказан" % "; ".join(bad))


def window_bad(df: pd.DataFrame, rck: pd.DataFrame, rows: np.ndarray) -> list:
    """Строки rows: λ*, w строго равны rck, C ≤ 1e-8 отн. (вложение К1 ⊃ R)."""
    bad = ["%s ≠ rck строго" % c for c in ["lam"] + [c for c in rck.columns if c.startswith("w_")]
           if not np.array_equal(df[c].to_numpy(float)[rows], rck[c].to_numpy(float)[rows], equal_nan=True)]
    r = AR._rel(df["C"].to_numpy(float)[rows], rck["C"].to_numpy(float)[rows])
    return bad + ([] if r <= AR.REL else ["C: отн. расхождение %.3g > %.0e" % (r, AR.REL)])


def tiefree_bad(new: pd.DataFrame, rck: pd.DataFrame, rows: np.ndarray) -> list:
    """S-ACT в месяцах без ничьей: λ*, w строго равны rck."""
    m = rows & ~new["tie"].to_numpy(bool) & new["active"].to_numpy(bool)
    return ["без ничьей: " + b for b in window_bad(new, rck, m)] if m.any() else []


def dates_bad(df: pd.DataFrame, rck: pd.DataFrame) -> list:
    if len(df) != len(rck):
        return ["строк %d ≠ %d у rck" % (len(df), len(rck))]
    bad = []
    for c in ("d", "t_plus", "rv"):
        a, b = df[c].to_numpy(), rck[c].to_numpy()
        a, b = (a, b) if c == "rv" else (a.astype("datetime64[ns]"), b.astype("datetime64[ns]"))
        bad += [] if a.tobytes() == b.tobytes() else ["%s ≠ rck побитно" % c]
    return bad


def nest_bad(kind: str, res: dict, rck: pd.DataFrame, positions=None) -> list:
    bad = dates_bad(res["new"], rck)
    if kind != "AMT":
        return bad
    rows = res["new"]["refit_R"].notna().to_numpy() if positions is not None else np.ones(len(rck), bool)
    old = AR.nest_bad(res["old"], rck) if positions is None else window_bad(res["old"], rck, rows)
    return bad + old + tiefree_bad(res["new"], rck, rows)


def compute(kind: str, positions=None) -> dict:
    """Боевой путь: сторож → am_walk.ctx (RV читается здесь) → al_rule.walk2."""
    gate()
    from models_v2.s18 import al_rule as RU
    from models_v2.s18 import am_walk as W
    return RU.walk2(W.ctx(kind), positions)


def _write(df: pd.DataFrame, name: str) -> None:
    p = OUT / ("%s.parquet" % name)
    if p.name not in REG.OUTS or p.parent != REG.AC_DIR:
        raise SystemExit("ac_run: запись только в %s/{ac,act,acp,aco}.parquet" % REG.AC_DIR)
    if p.exists():
        raise SystemExit("ac_run: %s уже есть — перезапись отказана" % p)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(p)


def run(which: str, positions=None) -> dict:
    gate()
    kinds, rck, info = list(FEATURES) if which == "all" else [which], pd.read_parquet(RCK), {}
    for kind in kinds:
        old_n, new_n = FEATURES[kind]
        if kind != "AMT" and not (OUT / "act.parquet").exists():
            raise SystemExit("ac_run: S-ACT не записан — ряд %s отказан (вложение к S-RCK не проверено)" % kind)
        before, t0 = {p: _sha16(p) for p in FROZEN}, time.time()
        res = compute(kind, positions)
        bad = nest_bad(kind, res, rck, positions)
        if bad:
            raise SystemExit("ac_run: ряд %s не вложен в S-RCK / даты не rck (R.G2) — стоп, файл не записан: %s" % (kind, "; ".join(bad)))
        if {p: _sha16(p) for p in FROZEN} != before or frozen_bad():
            raise SystemExit("ac_run: rck/rcd/w5g изменились во время прогона (AC-M13) — стоп, ничего не записано")
        for nm, key in ((old_n, "old"), (new_n, "new")):
            if nm:
                _write(res[key], nm)
        info[kind] = dict(sec=round(time.time() - t0, 1), n=len(res["new"]), tie_share=float(res["new"]["tie"].mean()))
        print(kind, info[kind], flush=True)
    return info


def _hashes() -> dict:
    ps = [REG.CKPT, REG.TRIALS, *FROZEN, *sorted(OUT.glob("*.parquet"))]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in ps if p.exists()}


def check(inputs_only: bool = False) -> list:
    """R.G2 / R.G3: только чтение. Боевой `compute` на одном активном месяце S-ACT; порча λ* обязана ловиться."""
    bad = frozen_bad() + ["ac_reg: " + b for b in REG.check()]
    if set(REG.OUTS) != {n + ".parquet" for o in FEATURES.values() for n in o if n} or FEATURES["AM"] != ("aco", "ac") or FEATURES["AMT"][0] is not None:
        bad.append("FEATURES: ряды и выходы не по разд. 8.2 (S-ACOT не строится)")
    rck = pd.read_parquet(RCK)
    for p in sorted(OUT.glob("*.parquet")):     # до включения F ≡ rck.F побитно, даты — rck
        df, off = pd.read_parquet(p), ~rck["active"].to_numpy(bool)
        bad += ["%s: %s" % (p.name, b) for b in dates_bad(df, rck)]
        bad += [] if len(df) == len(rck) and df["F"].to_numpy()[off].tobytes() == rck["F"].to_numpy()[off].tobytes() else ["%s: до включения F ≠ rck.F побитно" % p.name]
    if inputs_only or bad:
        return bad
    from models_v2.s16 import x1_ya_walk as YA
    st = YA.month_starts(pd.DatetimeIndex(rck["d"]))
    a = next(s for s in st if rck["active"].iloc[s])
    res = compute("AMT", {a})
    rows = res["new"]["refit_R"].notna().to_numpy()
    bad += nest_bad("AMT", res, rck, {a})
    pert = res["old"].copy()
    lam = pert["lam"].to_numpy(float).copy()
    lam[a] += 1e-9
    pert["lam"] = lam
    bad += [] if window_bad(pert, rck, rows) else ["проверка слепая: порча λ* на 1e-9 не ловится"]
    print("S-ACT, месяц с позиции %d: строк окна %d; вложение в S-RCK проверено боевым compute" % (a, int(rows.sum())))
    return bad


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 2 and a[0] == "--run" and (a[1] in FEATURES or a[1] == "all"):
        run(a[1])
    elif len(a) == 1 and a[0] in ("--check", "--check-inputs"):
        before = _hashes()
        b = check(a[0] == "--check-inputs")
        b += ["проверка изменила файлы (AC-M12)"] if _hashes() != before else []
        print("%s %s" % (a[0], "ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("usage: python3 -W ignore -m models_v2.s18.ac_run --run AMT|AM|AMP|all | --check | --check-inputs")
