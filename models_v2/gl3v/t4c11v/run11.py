"""Р7-K11V, K11V1-4: счёт dev угла В1 h22 цикла C11 (шкала О). CLI (из корня; процессов 1, потоки 2):

  python3 -W ignore -m models_v2.gl3v.t4c11v.run11 --dry-run   сторож регистрации и входы (PIN, кадр) без счёта и без записи
  python3 -W ignore -m models_v2.gl3v.t4c11v.run11             счёт dev: сторож -> ступени S1, S2 и правила карточки -> к2 -> файл ряда -> результаты в реестр
  python3 -W ignore -m models_v2.gl3v.t4c11v.run11 --check     только чтение: записанный ряд против пересчёта (`io11.check_file`) и реестра

Г-пары Б и В2 не считаются (диагностика «посчитано до регистрации», без ряда). Сторож (классы № 174, 216): до любых вычислений и записи все 14 пар цикла обязаны быть в реестре (kind = reg) с теми же `code_sha`
и `params_sha` своей группы, что сейчас (`reg11`); входы — по PIN; результатов `T4C11V1H22.*` ещё нет; файла ряда нет. Иначе — отказ (`NotRegistered`), ничего не считано и не записано. Неизвестный аргумент — отказ без записи."""
from __future__ import annotations

import os

NUM_THREADS = 2
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(NUM_THREADS)                 # до импорта numpy: BLAS и OpenMP — 2 потока

import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c11v import calc11 as CA, io11 as IO, kadr11 as K, ladder11 as LD, reg11 as RG

FLAGS = {"--dry-run", "--check"}


class NotRegistered(Exception):
    """Сторож регистрации: пара не в реестре, sha не сходятся, результаты уже есть или ряд уже записан. Отказ до вычислений и записи."""


def shas() -> tuple:
    return RG.code_sha(), {g: RG.params_sha(g) for g in RG.GROUPS}


def guard(path: Path = reestr.REESTR, sha: tuple | None = None, out: Path = IO.OUT, pin: bool = True, fresh: bool = True) -> None:
    code, params = sha or shas()
    rows = reestr.read(path)
    reg = {(r["id"], r["h"]): r for r in rows if r["kind"] == "reg"}
    pairs = [(i, str(h)) for i, h in LD.all_pairs()]
    miss = [i for i, h in pairs if (i, h) not in reg]
    if miss:
        raise NotRegistered(f"не зарегистрировано до расчёта: {miss[:5]}{' …' if len(miss) > 5 else ''}")
    bad = [i for i, h in pairs if reg[(i, h)]["code_sha"] != code or reg[(i, h)]["params_sha"] != params[RG.group_of(i)]]
    if bad:
        raise NotRegistered(f"code_sha или params_sha не совпали с регистрацией (код, карточки или входы изменены): {bad[:3]}")
    if pin:
        try:
            RG.pin_check()
        except RG.Refusal as e:
            raise NotRegistered(str(e)) from e
    if fresh:
        mine = set(LD.registered())
        done = [r["id"] for r in rows if r["kind"] == "res" and r["h"] == str(LD.H) and r["id"] in mine]
        if done:
            raise NotRegistered(f"результаты h{LD.H} уже записаны: {done[:3]}")
        if IO.unit_path(out).exists():
            raise NotRegistered(f"{IO.unit_path(out).name} уже есть: повторный счёт отказан (проверка — --check)")


def run(path: Path = reestr.REESTR, out: Path = IO.OUT, fr: dict | None = None, strict: bool = True, sha: tuple | None = None, pin: bool = True, log=print) -> dict:
    guard(path, sha, out, pin)                                      # все отказы — до вычислений и записи
    u = CA.compute(K.frame("dev") if fr is None else fr, strict, True, log)
    log(f"h22: {IO.write_unit(IO.unit_path(out), u)}; F = {u['f_name']}, М17 dev {u['f_score']['m17']:.6f}, B0 {u['scores']['B0']['m17']:.6f}")
    log(f"h22: результатов в реестр: {IO.record_all(u, path)}")
    return u


def dry_run(path: Path = reestr.REESTR, sha: tuple | None = None, pin: bool = True, log=print) -> None:
    guard(path, sha, pin=pin, fresh=False)
    if pin:
        fr = K.frame("dev")
        log(f"h22: пар {len(LD.all_pairs())} зарегистрировано, sha сходятся; кадр {len(fr['key'])} строк, бумаг {fr['key']['ticker'].nunique()}")


def check(path: Path = reestr.REESTR, out: Path = IO.OUT, log=print) -> int:
    if not IO.unit_path(out).exists():
        log("h22: ряда ещё нет")
        return 0
    bad = IO.check_file(out, path)
    log("h22: " + ("ок" if not bad else "; ".join(bad)))
    return len(bad)


def main(a: list) -> int:
    rest = [x for x in a if x not in FLAGS]
    flags = [x for x in a if x in FLAGS]
    if rest or len(flags) > 1 or len(set(flags)) != len(flags):
        raise SystemExit(__doc__ + f"\nнеизвестные или противоречивые аргументы {a}: отказ без записи")
    if flags == ["--dry-run"]:
        dry_run()
        print("dry-run: ок")
    elif flags == ["--check"]:
        n = check()
        print("check:", "ок" if n == 0 else f"замечаний {n}")
        return int(n > 0)
    else:
        run()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except NotRegistered as e:
        sys.exit(f"ОТКАЗ: {e}")
