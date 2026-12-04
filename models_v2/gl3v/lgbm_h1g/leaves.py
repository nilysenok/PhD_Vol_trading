"""Число деревьев и листьев каждой модели цепочки кандидата (3 вида × 9 шагов × 3 зерна = 81 модель) и запись `LISTYA.csv`.

Модели берутся из прохода `lgbm_h1f.pipe.run` без его правки: на время прохода `lightgbm.LGBMRegressor` заменён наследником, который запоминает обученные
модели в порядке обучения (зерно → цепочка по шагам, затем TR по шагам: первая модель шага — с остановкой, финальная — на всех закрытых парах).
Виды: `chain` (цепочка «+ признаки», K1p), `tr_first` (первая модель TR, её ES-прогноз — вход K1p), `tr_final` (финальная TR, прогноз теста).
Деревьев — `booster_.num_trees()`; листьев — сумма `num_leaves` по деревьям `dump_model`. В LightGBM 4.6 после остановки по блоку ES бустер усечён до best_iteration
(хвост терпения не хранится: у цепочки и первой TR деревьев = best_iteration), так что число деревьев — то, что участвует в прогнозе.
"""
from __future__ import annotations

import contextlib
import csv
import io

import lightgbm as lgb

COLS = ["candidate", "seed", "step", "kind", "trees", "leaves", "best_iteration"]
KINDS = ("chain", "tr_first", "tr_final")


@contextlib.contextmanager
def record():
    """Журнал обученных моделей (список) на время блока; `lightgbm.LGBMRegressor` восстанавливается."""
    base, log = lgb.LGBMRegressor, []

    class Recorded(base):
        def fit(self, *a, **k):
            r = base.fit(self, *a, **k)
            log.append(self)
            return r

    lgb.LGBMRegressor = Recorded
    try:
        yield log
    finally:
        lgb.LGBMRegressor = base


def info(m) -> dict:
    """Деревья и листья одной обученной модели (все деревья бустера); best_iteration — как у модели (0 у финальной TR: без остановки)."""
    trees = m.booster_.dump_model(num_iteration=-1)["tree_info"]
    n = int(m.booster_.num_trees())
    if len(trees) != n:
        raise RuntimeError(f"dump_model вернул {len(trees)} деревьев, в бустере {n}")
    return {"trees": n, "leaves": int(sum(t["num_leaves"] for t in trees)), "best_iteration": int(m.best_iteration_ or 0)}


def rows(infos: list, name: str, seeds: tuple, years: tuple) -> list:
    """Строки LISTYA по `info` моделей прохода (порядок обучения: на зерно — цепочка по шагам, затем пары «первая, финальная» TR по шагам).
    Порядок и связь «первая → финальная» проверяются: деревьев у финальной = max(1, best_iteration первой)."""
    n = len(years)
    if len(infos) != len(seeds) * 3 * n:
        raise RuntimeError(f"моделей {len(infos)}, ожидалось {len(seeds) * 3 * n}")
    out = []
    for i, s in enumerate(seeds):
        blk = infos[i * 3 * n:(i + 1) * 3 * n]
        chain, tr = blk[:n], blk[n:]
        for j, Y in enumerate(years):
            first, final = tr[2 * j], tr[2 * j + 1]
            if final["trees"] != max(1, first["best_iteration"]):
                raise RuntimeError(f"зерно {s}, шаг {Y}: финальная TR не из этой первой модели (порядок обучения нарушен)")
            out += [{"candidate": name, "seed": s, "step": Y, "kind": kind, **x} for kind, x in (("chain", chain[j]), ("tr_first", first), ("tr_final", final))]
    return out


def to_csv(rs: list) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLS, lineterminator="\n")
    w.writeheader()
    w.writerows(rs)
    return buf.getvalue()


def means(rs: list) -> dict:
    """Среднее по моделям каждого вида: {вид: (деревьев, листьев, число моделей)}."""
    out = {}
    for k in KINDS:
        x = [r for r in rs if r["kind"] == k]
        if x:
            out[k] = (sum(r["trees"] for r in x) / len(x), sum(r["leaves"] for r in x) / len(x), len(x))
    return out


def summary(rs: list) -> str:
    return "; ".join(f"{k}: деревьев {m[0]:.1f}, листьев {m[1]:.1f}, моделей {m[2]}" for k, m in means(rs).items())
