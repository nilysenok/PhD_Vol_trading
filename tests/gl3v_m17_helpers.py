"""Помощники тестов М17 (Р1-A): независимый известный ответ на дробях и мутанты — копии модулей в scratchpad.

Мутант грузится как `models_v2.gl3v.common.<имя>__mut_<тег>` (относительные импорты работают), оригинал не правится;
после теста запись в `sys.modules` снимает фикстура `clean_mutants` (класс № 43/52).
"""
from __future__ import annotations

import importlib
import importlib.util
import math
import os
import re
import sys
from fractions import Fraction as F
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COMMON = ROOT / "models_v2/gl3v/common"
OUT = ROOT / "docs/otchety/gl3v/M17"
MUT_DIR = Path(os.environ.get(
    "GL3V_M17_MUT_DIR",
    "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/M17T"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

YEARS = (2019, 2020, 2021, 2022)
NT = 17


def real(name: str):
    return importlib.import_module(f"models_v2.gl3v.common.{name}")


def mutant(name: str, *repl: tuple[str, str], tag: str):
    """Копия модуля `name` с подменами (old, new); каждое old обязано встретиться ровно один раз."""
    src = (COMMON / f"{name}.py").read_text(encoding="utf-8")
    for old, new in repl:
        assert src.count(old) == 1, f"мутант {tag}: фрагмент встретился {src.count(old)} раз: {old!r}"
        src = src.replace(old, new)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"\W", "_", tag)
    path = MUT_DIR / f"{name}__{safe}.py"
    path.write_text(src, encoding="utf-8")
    modname = f"models_v2.gl3v.common.{name}__mut_{safe}"
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


def drop_mutants() -> None:
    for k in [k for k in sys.modules if "__mut_" in k]:
        del sys.modules[k]


# ---- известный ответ: бумага k, год y, строки j; число строк разное; считается на дробях независимо от кода М17 ----
def tk(k: int) -> str:
    return f"Z{k:02d}"


def n_of(k: int, yi: int) -> int:
    return 1 + (3 * k + 2 * yi + k * yi * yi) % 5  # 1..5 строк на бумагу и год; сумма по годам у бумаг разная


def loss_of(k: int, yi: int, j: int) -> F:
    return F(1 + (5 * k + 3 * yi + 2 * j) % 17, 20) + F(k % 4, 40) + F((5 - n_of(k, yi)) * (1 + yi % 2), 8) + F(k * k, 3000)  # мало строк — большая потеря


def delta_of(k: int) -> F:
    """База b = a + delta: k < 6 — модель лучше (6), 6..8 — равно (3), остальные — хуже (8)."""
    return F(1, 20) if k < 6 else (F(0) if k < 9 else F(-1, 20))


YEARS5 = (2017, 2018, 2019, 2020, 2021)  # окно dev


def rows(skip: tuple = (), years: tuple = YEARS) -> list:
    """(бумага, год, потеря, дельта базы); `skip` — номера бумаг, которых нет."""
    return [(tk(k), y, loss_of(k, yi, j), delta_of(k)) for k in range(NT) if k not in skip
            for yi, y in enumerate(years) for j in range(n_of(k, yi))]


def exact(rs: list, ys) -> dict:
    """Q_k, M17, D2, D1 по годам `ys` на дробях."""
    sel = [r for r in rs if r[1] in ys]
    names = sorted({r[0] for r in sel})
    q = {t: sum(r[2] for r in sel if r[0] == t) / sum(1 for r in sel if r[0] == t) for t in names}
    qb = {t: sum(r[2] + r[3] for r in sel if r[0] == t) / sum(1 for r in sel if r[0] == t) for t in names}
    yr = {y: sum(r[2] for r in sel if r[1] == y) / sum(1 for r in sel if r[1] == y) for y in ys}
    return {"Q": q, "Qb": qb, "M": sum(q.values()) / len(q), "D2": sum(r[2] for r in sel) / len(sel), "D1": sum(yr.values()) / len(ys)}


def frame(rs: list | None = None) -> pd.DataFrame:
    rs = rows() if rs is None else rs
    return pd.DataFrame({"ticker": [r[0] for r in rs], "year": [r[1] for r in rs], "a": [float(r[2]) for r in rs],
                         "b": [float(r[2] + r[3]) for r in rs]})


def full_L() -> pd.DataFrame:
    """L с датами для `evalq`-совместимых путей (date, ticker, rv, year, a, b)."""
    L = frame()
    L["date"] = pd.to_datetime(L["year"].astype(str) + "-01-01") + pd.to_timedelta(L.groupby(["ticker", "year"]).cumcount(), unit="D")
    L["rv"] = 1.0
    return L


# ---- через align: прогноз f = rv / r, потеря r − ln r − 1 считается независимо на math ----
def ratio(k: int, yi: int, j: int) -> float:
    return 1.0 + ((7 * k + 3 * j + 2 * yi) % 9) / 10


def align_frame(skip: tuple = (), shift: float = 1.0, years=(2019, 2020)) -> pd.DataFrame:
    out = []
    for k in range(NT):
        for yi, y in enumerate(years):
            for j in range(n_of(k, yi)):
                r = ratio(k, yi, j) * shift
                out.append((pd.Timestamp(f"{y}-01-01") + pd.Timedelta(days=j), tk(k), 0.0 if k in skip else 2.0, 2.0 / r))
    return pd.DataFrame(out, columns=["date", "ticker", "rv", "f"])


def align_truth(years=(2019, 2020)) -> dict:
    q = {}
    for k in range(NT):
        v = [ratio(k, yi, j) - math.log(ratio(k, yi, j)) - 1 for yi, y in enumerate(years) for j in range(n_of(k, yi))]
        q[tk(k)] = math.fsum(v) / len(v)
    allv = [ratio(k, yi, j) - math.log(ratio(k, yi, j)) - 1 for k in range(NT) for yi in range(len(years)) for j in range(n_of(k, yi))]
    return {"Q": q, "M": math.fsum(q.values()) / NT, "D2": math.fsum(allv) / len(allv)}


def snapshot(d: Path) -> dict:
    import hashlib
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file()}
