"""st35 (К11-Л2): сводка dev — строки не шире 60 знаков; лучшая пара общих деревьев и своей бумаги выбирается по наименьшему dev среди долей; опора без деревьев берётся из T28o_0; `lpceg` и ступени без оценки
в пары не попадают. Известный ответ — на заданных строках (ступень, h, форма, dev)."""
from __future__ import annotations

from models_v2.gl3v.xgbtik import st35_ocenka as O


def rows() -> list:
    r = [("T28lpc62g_0", h, f, v, "x") for h, f, v in ((1, "exp", 0.30), (1, "T2a", 0.28), (5, "T2a", 0.37))]
    r += [("T28lpc62gv25", 1, "T2a", 0.279, "x"), ("T28lpc62gv50", 1, "T2b", 0.2785, "x"), ("T28lpc62gv100", 1, "T2a", 0.31, "x")]
    r += [("T28lpc62gb25", 1, "T2a", 0.2795, "x"), ("T28lpc62gb100", 1, "T2v", 0.29, "x"), ("T28lpceg_0", 1, "T2a", 0.40, "x")]
    return r


def test_svodka_picks_min_dev_per_family_and_fits_width():
    s = O.svodka(rows())
    assert s[0] == "lpc62g h1: опора 0.2800 (T2a)" and "  общие v50   T2b   0.2785" in s and "  своя  b25   T2a   0.2795" in s
    assert all(len(x) <= 60 for x in s) and not any("lpceg h1:" in x and "общие" in x for x in s)
    assert [x for x in s if x.startswith("lpc62g h5")] == ["lpc62g h5: опора 0.3700 (T2a)"]  # на h5 пар нет — строк пар нет
    assert O.best_of({}, "lpc62g", "v", 1) is None
