"""Круг 10, лист К10-Л2: ряд опоры по имени и начальное приближение деревьев (связь круга 8: квадрат ошибки ln(RV + EPS), base_margin = `opora`, без сдвига).

Имена опор круга 10 (карточка К10 п. 2): 12 опор `l{0,s,p}{62,e}{k,g}` и справка `st` — ряды листа К10-Л1 (`st31_ryad.load_opora(имя, h)`). Для проверок на прежних рядах работают и имена
p1, p2 (st25_ryad), g, m (st28_ryad) — те же столбцы `ticker, date, h, f, opora, repl, yakor, pravilo, n_par`; `opora` = ln f.
Начальное приближение строки `bm` = `opora` её (бумага, дата): один и тот же на обучении, валидации и прогнозе, регрессии внутри ячейки нет.
"""
from __future__ import annotations

import importlib
import itertools

import pandas as pd

from .store import sha_file

OPORY12 = tuple(f"l{a}{b}{c}" for a, b, c in itertools.product("0sp", ("62", "e"), "kg"))
OPORY = OPORY12 + ("st",)
OLD_NAMES = {"p1": "st25_ryad", "p2": "st25_ryad", "g": "st28_ryad", "m": "st28_ryad"}


def _mod(name: str):
    """Модуль ряда по имени опоры; st31 (лист К10-Л1) подключается только по требованию."""
    if name in OLD_NAMES:
        return importlib.import_module(f".{OLD_NAMES[name]}", __package__)
    if name not in OPORY:
        raise ValueError(f"опора {name!r}: одна из {OPORY} или p1, p2, g, m")
    return importlib.import_module(".st31_ryad", __package__)


def load_opora(name: str, h: int, root=None) -> pd.DataFrame:
    """Ряд опоры (имя, h) с проверкой sha256 загрузчиком листа-автора; root — каталог рядов (тесты)."""
    f = _mod(name).load_opora
    return f(name, h) if root is None else f(name, h, root)


def file_sha(name: str, h: int, root=None) -> str:
    """sha256 файла ряда, сверенный с записанным рядом (`.sha256`); иначе ValueError."""
    m = _mod(name)
    kw = {} if root is None else {"root": root}
    have, want = sha_file(m.path(name, h, **kw)), m.sha_path(name, h, **kw).read_text().split()[0]
    if have != want:
        raise ValueError(f"ряд опоры {name} h{h}: sha256 не равен записанному")
    return have


def prepare(panel: pd.DataFrame, comps: pd.DataFrame, name: str, h: int, root=None) -> pd.DataFrame:
    """Панель + компоненты + `opora` (ряд name, h) + `bm` (= opora); нет пары в ряду или дубль ключа — ValueError. Порядок строк — как в панели."""
    op = load_opora(name, h, root)
    if op.duplicated(["ticker", "date"]).any():
        raise ValueError("дубли ключа в ряду опоры")
    df = panel.join(comps).merge(op[["ticker", "date", "opora"]], on=["ticker", "date"], how="left", indicator=True)
    if (df.pop("_merge") != "both").any():
        raise ValueError("строки панели без пары в ряду опоры")
    df["bm"] = df["opora"]
    return df
