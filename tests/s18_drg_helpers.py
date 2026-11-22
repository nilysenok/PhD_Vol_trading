"""RG, тестировщик T1: общие помощники для `tests/test_s18_drg_rule*.py`, `tests/test_s18_drg_reg*.py` (тестов в этом файле нет).
- `mutant(mod, pairs, tag)` — копия `models_v2/s18/<mod>.py` с заменами в scratchpad `rgt1/` (отсутствие якоря — RuntimeError: ошибка теста, не «поймано»).
- `series(...)` — короткие ряды (календарные даты, t⁺_i = d_{i+1+s_i}); `oracle(...)` — независимая метка на чистом Python и Fraction.
- `reg_root(tmp)` — копия реестра и ключей во временном каталоге (строки RG и ключ S.RG убраны, ADMIT создаётся там); боевые CHECKPOINT / ALL_TRIALS не пишутся.
Seeds тестов: 42200…42299 (SEEDS.md, T1). Данные ≥ 2022 в синтетике не используются; реальные ряды читаются только для сверки меток (read-only)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from fractions import Fraction
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "models_v2/s18"
SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/rgt1")
CAUGHT = (AssertionError, SystemExit, RuntimeError, ValueError, KeyError, TypeError)
RG = ROOT / "docs/otchety/harj_struct/DRE/RG"
_N = [0]


def mutant(mod: str, pairs=(), tag: str = "m"):
    SCR.mkdir(parents=True, exist_ok=True)
    src = (S18 / (mod + ".py")).read_text(encoding="utf-8")
    for old, new in pairs:
        if old not in src:
            raise RuntimeError("якорь мутанта не найден: %r" % old)
        src = src.replace(old, new)
    _N[0] += 1
    f = SCR / ("%s_%s_%d.py" % (mod, tag, _N[0]))
    f.write_text(src, encoding="utf-8")
    sp = importlib.util.spec_from_file_location("rgt1_%s_%s_%d" % (mod, tag, _N[0]), f)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    m.ROOT = ROOT
    return m


def sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else ("каталог:%s" % sorted(x.name for x in p.rglob("*")) if p.exists() else "нет")


def guard_snapshot() -> dict:
    """Боевые артефакты: реестр, ключи, rck, выходы и документы RG (ADMIT, FREEZE) — до и после тестов модуля (№ 204 г)."""
    ps = [ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv", ROOT / "data/regen/harj_struct/R/rck.parquet",
          ROOT / "data/regen/harj_struct/DRE/RG", RG / "ADMIT.json", RG / "FREEZE.json", RG / "REG.json"]
    return {str(p): sha(p) for p in ps}


def series(n: int, rvf, skips=None):
    """d_i = D[i], t⁺_i = D[i + 1 + s_i], s неубывающая (пропуски дат: у даты без пары t⁺ = d нет RV_d); rv_i = rvf(i)."""
    s = np.zeros(n, int) if skips is None else np.asarray(skips, int)
    D = pd.date_range("2020-01-01", periods=n + 1 + int(s.max()), freq="D")
    return D[:n].to_numpy("datetime64[ns]"), D[np.arange(n) + 1 + s].to_numpy("datetime64[ns]"), np.array([rvf(i) for i in range(n)], float)


def rand_series(seed: int, n: int = 260, p_skip: float = 0.04):
    rng = np.random.default_rng(seed)
    s = np.cumsum(rng.random(n) < p_skip)
    rv = 1 + rng.integers(0, 40, n) / 8.0                  # кратно 1/8: много равенств, точные дроби
    return series(n, lambda i: rv[i], s)


def _q23(v) -> Fraction:
    v = sorted(Fraction(float(x)) for x in v)
    pos = Fraction(2 * (len(v) - 1), 3)
    lo = int(pos)
    return v[lo] + ((v[lo + 1] - v[lo]) * (pos - lo) if lo + 1 < len(v) else 0)


def oracle(d, tp, rv):
    """Независимая метка: (lab, ambiguous). Словарь t⁺ → k, история — перебор, квантиль 2/3 на Fraction. ambiguous — |RV_d − q| < 1e-9 при неточном q."""
    n, pos = len(d), {np.datetime64(t, "ns"): k for k, t in enumerate(tp)}
    lab, amb = [], []
    for i in range(n):
        k = pos.get(np.datetime64(d[i], "ns"))
        if k is None or k >= i or not np.isfinite(rv[k]):
            lab.append("нет RV_d"); amb.append(False); continue
        hist = [rv[j] for j in range(n) if tp[j] < d[i]]
        if len(hist) < 60:
            lab.append("мало истории"); amb.append(False); continue
        q = _q23(hist)
        x = Fraction(float(rv[k]))
        lab.append("верх" if x > q else "не верх")
        amb.append(x != q and abs(float(x - q)) < 1e-9)
    return np.array(lab, object), np.array(amb)


def must_refuse(fn, what: str = "") -> None:
    try:
        fn()
    except SystemExit:
        return
    raise AssertionError("не отказано: %s" % what)


def copy_reg_root(tmp, extra_tail: bool = True) -> Path:
    """Копия реестра и ключей без RG; RG/ с REG.json, CARD.md, STAT_PLAN.md; ADMIT.json (admitted = true) создаётся в копии."""
    r = Path(tmp)
    h = r / "docs/otchety/harj_x1"
    h.mkdir(parents=True)
    (r / "docs/otchety/harj_struct/DRE/RG").mkdir(parents=True)
    (r / "docs/otchety/harj_struct/DRE/DX").mkdir(parents=True)
    tr = (ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv").read_text(encoding="utf-8")
    keep = [ln for ln in tr.splitlines(keepends=True) if not ln.startswith(("RG-e,", "RG-r,", "RG-s,"))]
    (h / "ALL_TRIALS.csv").write_text("".join(keep) + ("ZZ-extra,n,f,p,зарегистрирована,01.01.2026 00:00:00\n" if extra_tail else ""), encoding="utf-8")
    cp = json.loads((ROOT / "docs/otchety/harj_x1/CHECKPOINT.json").read_text(encoding="utf-8"))
    cp.pop("S.RG.registered", None)
    (h / "CHECKPOINT.json").write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    for f in ("REG.json", "CARD.md", "STAT_PLAN.md"):
        (r / "docs/otchety/harj_struct/DRE/RG" / f).write_bytes((RG / f).read_bytes())
    (r / "docs/otchety/harj_struct/DRE/DX/DX_T4.csv").write_bytes((ROOT / "docs/otchety/harj_struct/DRE/DX/DX_T4.csv").read_bytes())
    (r / "docs/otchety/harj_struct/DRE/RG/ADMIT.json").write_text(json.dumps({"v": "drg-admit-1", "admitted": True}), encoding="utf-8")
    return r
