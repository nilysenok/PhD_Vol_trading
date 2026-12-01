"""REB: разбор напечатанных ячеек и сравнение по объявленному допуску (GATES.md)."""
import math
import re

import numpy as np

TOL_EPS = 1e-9


def parse_num(s):
    """Возвращает (значение, знаков после запятой без хвостовых нулей, значащих цифр) или None."""
    if s is None:
        return None
    t = str(s).strip().replace("−", "-").replace(" ", "")
    if t in ("", "—", "-", "nan", "NaN"):
        return None
    t = t.replace("%", "").replace(",", ".")
    if t.startswith("+"):
        t = t[1:]
    if not re.fullmatch(r"-?\d+(\.\d+)?([eE][-+]?\d+)?", t):
        return None
    v = float(t)
    mant = re.split(r"[eE]", t)[0]
    if "." in mant:
        dec = mant.split(".")[1]
        dec_s = dec.rstrip("0")
        d = len(dec_s)
    else:
        d = 0
    digs = mant.replace("-", "").replace(".", "").lstrip("0")
    sig = max(1, len(digs.rstrip("0")))
    return v, d, sig


def cmp_abs(printed, rebuilt, min_d=0):
    """Правило допуска 1: |пересобранное − напечатанное| ≤ 0,5·10^(−d) + 1e-9, d — число знаков без хвостовых нулей;
    дополнительно признак строгого совпадения на 6 знаках (0,5e-6)."""
    p = parse_num(printed)
    if p is None or rebuilt is None or (isinstance(rebuilt, float) and not np.isfinite(rebuilt)):
        return None
    v, d, _ = p
    d = max(d, min_d)
    diff = rebuilt - v
    ok = abs(diff) <= 0.5 * 10 ** (-d) + TOL_EPS
    strict = abs(diff) <= 0.5e-6 + TOL_EPS
    return {"ok": ok, "strict": strict, "d": d, "diff": diff, "val": v}


def cmp_sig(printed, rebuilt, rel=0.0):
    """Сравнение по значащим цифрам напечатанного (для статистик и p-значений)."""
    p = parse_num(printed)
    if p is None or rebuilt is None:
        return None
    v, d, sig = p
    if v == 0:
        tol = 0.5 * 10 ** (-d)
    else:
        e = math.floor(math.log10(abs(v)))
        tol = 0.5 * 10 ** (e - (sig - 1))
    diff = rebuilt - v
    return {"ok": abs(diff) <= tol + TOL_EPS * max(1.0, abs(v)), "diff": diff, "val": v, "sig": sig}
