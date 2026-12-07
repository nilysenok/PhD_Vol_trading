"""Круг 11, лист К11-Л2: ряд опоры по имени для ступеней T28* и начальное приближение деревьев (base_margin = `opora` ряда, ln f, без сдвига).

Имена восьми опор круга 11 (карточка К11 п. 2): шесть новых `lpc62k lpc62g lpc62m l0c62g lxc62g lxc62m`, справки `lpceg`, `st` — ряды листа К11-Л1 (`st34_ryad.load_opora(имя, h)`, те же столбцы, что у `st31_ryad`:
ticker, date, h, f, opora = ln f, repl, yakor, pravilo, n_par). Для проверок на прежних рядах работают имена p1, p2, g, m (`st32_opora`). Тестовый каталог рядов — аргумент `root`.
"""
from __future__ import annotations

import importlib

import pandas as pd

from . import st32_opora as OP32
from .store import sha_file

NEW6 = ("lpc62k", "lpc62g", "lpc62m", "l0c62g", "lxc62g", "lxc62m")
TREES = NEW6 + ("st",)  # опоры, на которых считаются деревья и доли
NAMES = NEW6 + ("lpceg", "st")  # опоры без деревьев T28o_0 (восемь)


def _mod(name: str):
    if name in NAMES:
        return importlib.import_module(".st34_ryad", __package__)
    return OP32._mod(name)  # p1, p2, g, m (тесты); иное имя — ValueError


def load_opora(name: str, h: int, root=None) -> pd.DataFrame:
    """Ряд опоры (имя, h) с проверкой sha256 загрузчиком листа-автора."""
    f = _mod(name).load_opora
    return f(name, h) if root is None else f(name, h, root)


def file_sha(name: str, h: int, root=None) -> str:
    """sha256 файла ряда, сверенный с записанным рядом (`.sha256`); иначе ValueError."""
    m = importlib.import_module(".st31_ryad", __package__) if name in NAMES else _mod(name)  # файлы рядов К11-Л1 лежат там же, где ряды круга 10 (пути — `st31_ryad.path`)
    kw = {} if root is None else {"root": root}
    have, want = sha_file(m.path(name, h, **kw)), m.sha_path(name, h, **kw).read_text().split()[0]
    if have != want:
        raise ValueError(f"ряд опоры {name} h{h}: sha256 не равен записанному")
    return have


def ready(name: str, h: int) -> bool:
    """Ряд опоры есть на диске и его sha256 сходится с записанным (для очереди счёта; не бросает)."""
    try:
        file_sha(name, h)
        return True
    except (FileNotFoundError, ValueError, ImportError, AttributeError):
        return False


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
