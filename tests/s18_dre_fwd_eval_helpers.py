"""Тестировщик `models_v2/s18/dre_fwd_eval.py`: общие помощники (тестов в файле нет).
- Мутанты — копии модуля с одной подменой текста в каталоге `MUTDIR` (вне дерева); подмена обязана найтись ровно один раз.
- `caught(prop, M, mp)`: свойство `prop` на модуле `M` падает (AssertionError / отказ модуля) — мутант пойман.
- `snap` — снимок (размер, mtime) файлов каталога; охраняемые боевые каталоги сверяются со снимком ДО тестов (класс № 204 г), а не с «отсутствием».
- Записи — только во временные каталоги (`--out`); `data/dre_fwd`, `data/fwd2`, `DRE/` не пишутся."""
import importlib.util
import math
from pathlib import Path

import pandas as pd

from models_v2.s18 import dre_fwd_eval as E
from models_v2.s19 import dre2_vypusk as V

ROOT = Path(__file__).resolve().parents[1]
MUTDIR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/evt")
GUARDED = (ROOT / "data/dre_fwd", ROOT / "data/fwd2", E.DRE)
KEYS = V.F_KEYS


def mutant(name: str, *repls):
    src = Path(E.__file__).read_text(encoding="utf-8")
    for old, new in repls:
        assert src.count(old) == 1, (name, old, src.count(old))
        src = src.replace(old, new)
    MUTDIR.mkdir(parents=True, exist_ok=True)
    p = MUTDIR / (name + ".py")
    p.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("dre_fwd_eval_mut_" + name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def caught(prop, M, mp) -> bool:
    try:
        prop(M, mp)
    except (AssertionError, SystemExit):
        return True
    return False


def snap(*dirs) -> dict:
    out = {}
    for d in dirs:
        for p in sorted(Path(d).rglob("*")):
            if p.is_file():
                s = p.stat()
                out[str(p)] = (s.st_size, s.st_mtime_ns)
    return out


def ql(rv, f):
    r = rv / f
    return r - math.log(r) - 1.0


def frow(d, t_exp, status="retro", issued="2026-11-21T00:00:00+03:00", **f):
    F = {k: 1.0 for k in KEYS}
    F.update(f)
    return {"d": d, "t_plus_exp": t_exp, "status": status, "issued_at": issued, "F": F}


def nrow(d, reason="нет данных"):
    r = frow(d, "2026-12-31", status=V.ST_N)
    r["reason"] = reason
    return r


def ts(x):
    return pd.Timestamp(x)
