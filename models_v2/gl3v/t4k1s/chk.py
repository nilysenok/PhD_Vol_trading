"""Р8d-K1S: проверка записанных рядов K1s — только чтение. `python3 -W ignore -m models_v2.gl3v.t4k1s.chk --check` пересчитывает ряды dev из входов тем же кодом (`calc.compute`) и сверяет с файлами и реестром;
full — по файлам (ряд K1s пересчитан слоем над базой), реестр — пара и результат. Ничего не пишет.

↺ Почему отдельный модуль: `io.check_dev` (копия `t4k1.io.check_dev`) обращается к `new["ser"]["B0"]`, которого `compute` не отдаёт (KeyError); `io.py` входит в `code_sha` зарегистрированных пар,
правка после регистрации изменила бы sha (№ 217) — поэтому исправленная проверка здесь, а `io.check_dev` не используется. Откат: править `io.check_dev` при следующей регистрации."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4k1s import calc as CA, io as IO, ladder as LD, repfull

TOL = IO.TOL


def check_dev(h: int, out: Path = IO.OUT, path: Path = reestr.REESTR) -> list:
    """Ряды пересчитаны из входов и сверены с файлами; перестановки — по значениям; реестр — пары и результаты."""
    bad = []
    try:
        old = IO.load_dev(h, out)
    except (FileNotFoundError, ValueError) as e:
        return [f"h{h}: нет рядов или чужая шапка ({e})"]
    new = CA.compute(h, "dev", True, True, True, lambda *_: None)
    new_ser = new["ser"] | {"B0": new["key"]["lb0"].to_numpy(float)}
    for k in CA.VARIANTS + ("B0",):
        dv = float(np.abs(old["ser"][k] - new_ser[k]).max())
        if not dv <= TOL:
            bad.append(f"h{h} {k}: пересчёт из входа отличается на {dv:.2e}")
    for k in CA.VARIANTS:
        if not np.array_equal(old["g2"][k], new["g2"][k]):
            bad.append(f"h{h} {k}: g² не совпал с пересчётом")
    for k in LD.PERM:
        a, b = old["perm"][k], new["perm"][k]
        if a["seeds"] != b["seeds"] or any(abs(x - y) > 1e-15 for x, y in zip(a["m17_perm"], b["m17_perm"])) or abs(a["p"] - b["p"]) > 1e-15:
            bad.append(f"h{h} {k}: перестановки не совпали с пересчётом")
    for n, r in new["refs"].items():
        if any(float(np.abs(x - y).max()) > TOL for x, y in zip(old["refs"][n]["lnf"], r["lnf"])):
            bad.append(f"h{h} X.{n}: ряд не совпал с пересчётом")
    if new["simple"] and float(np.abs(old["simple"]["lnf"] - new["simple"]["lnf"]).max()) > TOL:
        bad.append(f"h{h} {LD.SIMPLE}: ряд не совпал с пересчётом")
    return bad + IO.check_registry(new, h, path)


def check_full(out: Path = IO.OUT) -> list:
    """Full принятых h: ряд K1s = слой над базой по пересчитанным g² (календарь full)."""
    bad = []
    for h, n in repfull.names().items():
        old = IO.load_full(h, n, out)
        new = CA.compute_full(h, n, log=lambda *_: None)
        if not np.array_equal(old["g2"], new["g2"]) or float(np.abs(old["lnf"] - new["lnf"]).max()) > TOL:
            bad.append(f"h{h} full K1s: ряд не совпал с пересчётом")
    return bad


def main(a: list) -> int:
    if a != ["--check"]:
        raise SystemExit("нужен ровно --check: отказ без записи")
    bad = [b for h in LD.HS for b in check_dev(h)] + check_full()
    print("\n".join(bad) if bad else "K1s: ряды и реестр совпадают с пересчётом")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
