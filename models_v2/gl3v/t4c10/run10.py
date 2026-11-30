"""Р7-K10, K10-4: счёт dev цикла 10 (шкала О, ARH10 разд. 8). CLI (из корня; процессов 1, потоки 2):

  python3 -W ignore -m models_v2.gl3v.t4c10.run10 --dry-run [--h H]   сторож регистрации и входы (PIN, кадры) без счёта и без записи
  python3 -W ignore -m models_v2.gl3v.t4c10.run10 --h H               счёт dev по h ∈ {1, 22}: сторож -> ступени и правила карточки -> к2 -> файл ряда -> результаты в реестр
  python3 -W ignore -m models_v2.gl3v.t4c10.run10 --check [--h H]     только чтение: записанные ряды против пересчёта (`io10.check_file`) и реестра

h = 5 не считается: карточка C10_CARD_h5 — отказ с доводом (кандидатов нет, F ≡ F5c C9); в реестре у h5 только Г-пара. Любое другое h — отказ без записи.
Сторож регистрации (классы № 174, 216): до любых вычислений и записи каждая пара единицы h (`ladder10.registered(h)`) обязана быть в реестре (kind = reg) с теми же `code_sha` и `params_sha`, что сейчас (`reg10`);
входы — по PIN; результатов `T4C10H{h}.*` в реестре ещё нет; файла ряда нет. Иначе — отказ (`NotRegistered`), ничего не считано и не записано. Неизвестный аргумент — отказ без записи.
Ряд — `data/regen/gl3v/T4/T4C10H{h}.unit_h{h}_O.pkl`, результаты — `common/reestr.record` (D1 dev)."""
from __future__ import annotations

import os

NUM_THREADS = 2
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(NUM_THREADS)                 # до импорта numpy: BLAS и OpenMP — 2 потока

import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c10 import calc10 as CA, io10 as IO, kadr10 as K, ladder10 as LD, reg10 as RG

FLAGS = {"--dry-run", "--check"}


class NotRegistered(Exception):
    """Сторож регистрации: пара не в реестре, sha не сходятся, результаты уже есть или ряд уже записан. Отказ до вычислений и записи."""


def shas() -> tuple:
    return RG.code_sha(), RG.params_sha()


def guard(h: int, path: Path = reestr.REESTR, sha: tuple | None = None, out: Path = IO.OUT, pin: bool = True, fresh: bool = True) -> None:
    if h not in LD.CALC_HS:
        raise NotRegistered(f"h = {h}: считаются {LD.CALC_HS} (h5 — отказ с доводом, карточка C10_CARD_h5)")
    code, params = sha or shas()
    rows = reestr.read(path)
    reg = {(r["id"], r["h"]): r for r in rows if r["kind"] == "reg"}
    miss = [i for i in LD.registered(h) if (i, str(h)) not in reg]
    if miss:
        raise NotRegistered(f"не зарегистрировано до расчёта: {miss[:5]}{' …' if len(miss) > 5 else ''}")
    bad = [i for i in LD.registered(h) if reg[(i, str(h))]["code_sha"] != code or reg[(i, str(h))]["params_sha"] != params]
    if bad:
        raise NotRegistered(f"code_sha или params_sha не совпали с регистрацией (код, карточки или входы изменены): {bad[:3]}")
    if pin:
        try:
            RG.pin_check()
        except RG.Refusal as e:
            raise NotRegistered(str(e)) from e
    if fresh:
        done = [r["id"] for r in rows if r["kind"] == "res" and r["h"] == str(h) and r["id"] in set(LD.registered(h))]
        if done:
            raise NotRegistered(f"результаты h{h} уже записаны: {done[:3]}")
        if IO.unit_path(h, out).exists():
            raise NotRegistered(f"{IO.unit_path(h, out).name} уже есть: повторный счёт отказан (проверка — --check)")


def run_h(h: int, path: Path = reestr.REESTR, out: Path = IO.OUT, fr: dict | None = None, strict: bool = True, sha: tuple | None = None, pin: bool = True, log=print) -> dict:
    guard(h, path, sha, out, pin)                                  # все отказы — до вычислений и записи
    u = CA.compute(K.frame(h, "dev") if fr is None else fr, strict, True, log)
    log(f"h{h}: {IO.write_unit(IO.unit_path(h, out), u)}; F = {u['f_name']}, М17 dev {u['f_score']['m17']:.6f}, B0 {u['scores']['B0']['m17']:.6f}")
    log(f"h{h}: результатов в реестр: {IO.record_all(u, h, path)}")
    return u


def dry_run(hs: tuple, path: Path = reestr.REESTR, sha: tuple | None = None, pin: bool = True, log=print) -> None:
    for h in hs:
        guard(h, path, sha, pin=pin, fresh=False)
        if pin:
            fr = K.frame(h, "dev")
            log(f"h{h}: пар {len(LD.registered(h))} зарегистрировано, sha сходятся; кадр {len(fr['key'])} строк, бумаг {fr['key']['ticker'].nunique()}")


def check(hs: tuple, path: Path = reestr.REESTR, out: Path = IO.OUT, log=print) -> int:
    n = 0
    for h in hs:
        if not IO.unit_path(h, out).exists():
            log(f"h{h}: ряда ещё нет")
            continue
        bad = IO.check_file(h, out, path)
        n += len(bad)
        log(f"h{h}: " + ("ок" if not bad else "; ".join(bad)))
    return n


def parse(a: list) -> tuple:
    flags = [x for x in a if x in FLAGS]
    rest, h = [x for x in a if x not in FLAGS], None
    if len(rest) == 2 and rest[0] == "--h" and rest[1].isdigit() and int(rest[1]) in LD.CALC_HS:
        h = int(rest[1])
    elif rest:
        raise SystemExit(__doc__ + f"\nнеизвестные аргументы {rest}: отказ без записи")
    if len(set(flags)) != len(flags) or len(flags) > 1 or (not flags and h is None):
        raise SystemExit(__doc__ + "\nнужен один из режимов: --dry-run, --check, --h {1,22}")
    return (flags[0] if flags else "run"), h


def main(a: list) -> int:
    mode, h = parse(a)
    hs = (h,) if h else LD.CALC_HS
    if mode == "--dry-run":
        dry_run(hs)
        print("dry-run: ок")
    elif mode == "--check":
        n = check(hs)
        print("check:", "ок" if n == 0 else f"замечаний {n}")
        return int(n > 0)
    else:
        run_h(h)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except NotRegistered as e:
        sys.exit(f"ОТКАЗ: {e}")
