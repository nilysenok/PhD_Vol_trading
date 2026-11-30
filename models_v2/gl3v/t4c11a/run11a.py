"""Р7-K11A, K11A-3/4: счёт dev цикла 11А h1 (шкала О, карточка C11 разд. 3, 5). CLI (из корня; процессов ≤ 2, потоки 2):

  python3 -W ignore -m models_v2.gl3v.t4c11a.run11a --dry-run          сторож регистрации и входы (PIN, кадр) без счёта и без записи
  python3 -W ignore -m models_v2.gl3v.t4c11a.run11a --h 1              счёт dev: сторож -> ряды, правило карточки, механизмы -> файл ряда -> результаты в реестр (кроме C2k)
  python3 -W ignore -m models_v2.gl3v.t4c11a.run11a --c2 HGN|A3N       к2 цепочки: 19 перестановок -> файл `T4C11AH1.C2k.<цепь>_h1.json` (после ряда; два процесса — две цепочки)
  python3 -W ignore -m models_v2.gl3v.t4c11a.run11a --finish           результат пары C2k в реестр (оба файла к2 есть); итог F уже записан
  python3 -W ignore -m models_v2.gl3v.t4c11a.run11a --check            только чтение: записанное против пересчёта (`io11a.check_file`) и реестра

Сторож регистрации (классы № 174, 216): до любых вычислений и записи каждая из 14 пар (`ladder11a.registered`) обязана быть в реестре (kind = reg) с теми же `code_sha` и `params_sha`, что сейчас (`reg11a`);
входы — по PIN; результатов `T4C11AH1.*` в реестре ещё нет; файла ряда нет. Иначе — отказ (`NotRegistered`), ничего не считано и не записано. Неизвестный аргумент — отказ без записи.
Ряд — `data/regen/gl3v/T4/T4C11AH1.unit_h1_O.pkl`, результаты — `common/reestr.record` (D1 dev). к2 считается для обеих цепочек (карточка разд. 7, K11A-4), в решение не входит."""
from __future__ import annotations

import os

NUM_THREADS = 2
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(NUM_THREADS)                 # до импорта numpy: BLAS и OpenMP — 2 потока

import sys
from pathlib import Path

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c11a import calc11a as CA, io11a as IO, kadr11a as K, ladder11a as LD, reg11a as RG

FLAGS = {"--dry-run", "--check", "--finish"}


class NotRegistered(Exception):
    """Сторож регистрации: пара не в реестре, sha не сходятся, результаты уже есть или ряд уже записан. Отказ до вычислений и записи."""


def shas() -> tuple:
    return RG.code_sha(), RG.params_sha()


def guard(path: Path = reestr.REESTR, sha: tuple | None = None, out: Path = IO.OUT, pin: bool = True, fresh: bool = True) -> None:
    code, params = sha or shas()
    rows = reestr.read(path)
    reg = {(r["id"], r["h"]): r for r in rows if r["kind"] == "reg"}
    miss = [i for i in LD.registered() if (i, "1") not in reg]
    if miss:
        raise NotRegistered(f"не зарегистрировано до расчёта: {miss[:5]}{' …' if len(miss) > 5 else ''}")
    bad = [i for i in LD.registered() if reg[(i, "1")]["code_sha"] != code or reg[(i, "1")]["params_sha"] != params]
    if bad:
        raise NotRegistered(f"code_sha или params_sha не совпали с регистрацией (код, карточки или входы изменены): {bad[:3]}")
    if pin:
        try:
            RG.pin_check()
        except RG.Refusal as e:
            raise NotRegistered(str(e)) from e
    if fresh:
        done = [r["id"] for r in rows if r["kind"] == "res" and r["id"] in set(LD.registered())]
        if done:
            raise NotRegistered(f"результаты h1 уже записаны: {done[:3]}")
        if IO.unit_path(out).exists():
            raise NotRegistered(f"{IO.unit_path(out).name} уже есть: повторный счёт отказан (проверка — --check)")


def run(path: Path = reestr.REESTR, out: Path = IO.OUT, fr: dict | None = None, strict: bool = True, sha: tuple | None = None, pin: bool = True, log=print) -> dict:
    guard(path, sha, out, pin)                                     # все отказы — до вычислений и записи
    u = CA.compute(K.frame("dev") if fr is None else fr, strict, log)
    log(f"{IO.write_unit(IO.unit_path(out), u)}; F = {u['f_name']}, М17 dev {u['f_score']['m17']:.6f}, B0 {u['scores']['B0']['m17']:.6f}")
    log(f"результатов в реестр: {IO.record_all(u, path)}")
    return u


def run_c2(chain: str, path: Path = reestr.REESTR, out: Path = IO.OUT, fr: dict | None = None, strict: bool = True, n: int = LD.N_PERM, log=print) -> dict:
    """к2 цепочки: нужен записанный ряд (ступень посчитана) и регистрация; файл — новый."""
    if chain not in LD.CHAINS:
        raise SystemExit(f"к2: цепочка {chain!r}, допустимы {LD.CHAINS}: отказ без записи")
    guard(path, None, out, True, fresh=False)
    if not IO.unit_path(out).exists():
        raise NotRegistered("нет ряда единицы: к2 считается после `--h 1`")
    if IO.c2_path(chain, out).exists():
        raise NotRegistered(f"{IO.c2_path(chain, out).name} уже есть: повторный счёт отказан")
    u = IO.load_unit(out)
    c2 = CA.c2k(K.frame("dev") if fr is None else fr, chain, u["scores"][chain], strict, n)
    log(f"к2 {chain}: {IO.write_c2(IO.c2_path(chain, out), c2)}; p = {c2['p']:.3f}, не хуже ступени {c2['n_le']} из {c2['n']}")
    return c2


def finish(path: Path = reestr.REESTR, out: Path = IO.OUT, log=print) -> float:
    """Результат пары C2k: среднее D1 перестановок принятой цепочки (ничего не принято — HGN)."""
    guard(path, None, out, True, fresh=False)
    miss = [c for c in LD.CHAINS if not IO.c2_path(c, out).exists()]
    if miss:
        raise NotRegistered(f"нет файлов к2: {miss}; сначала `--c2 <цепь>`")
    u = IO.load_unit(out)
    v = CA.c2_value({c: IO.read_c2(c, out) for c in LD.CHAINS}, u["f_name"])
    reestr.record(LD.pid("C2k"), v, path, h=1)
    log(f"C2k: D1 {v!r} записан")
    return v


def dry_run(path: Path = reestr.REESTR, sha: tuple | None = None, pin: bool = True, log=print) -> None:
    guard(path, sha, pin=pin, fresh=False)
    if pin:
        fr = K.frame("dev")
        log(f"пар {len(LD.registered())} зарегистрировано, sha сходятся; кадр {len(fr['key'])} строк, бумаг {fr['key']['ticker'].nunique()}")


def check(path: Path = reestr.REESTR, out: Path = IO.OUT, log=print) -> int:
    if not IO.unit_path(out).exists():
        log("ряда ещё нет")
        return 0
    bad = IO.check_file(out, path)
    log("ок" if not bad else "; ".join(bad))
    return len(bad)


def parse(a: list) -> tuple:
    flags = [x for x in a if x in FLAGS]
    rest = [x for x in a if x not in FLAGS]
    if len(set(flags)) != len(flags) or len(flags) > 1:
        raise SystemExit(__doc__ + "\nнужен один режим")
    if rest == ["--h", "1"] and not flags:
        return "run", None
    if len(rest) == 2 and rest[0] == "--c2" and not flags:
        return "c2", rest[1]
    if rest or not flags:
        raise SystemExit(__doc__ + f"\nнеизвестные аргументы {rest}: отказ без записи")
    return flags[0], None


def main(a: list) -> int:
    mode, arg = parse(a)
    if mode == "--dry-run":
        dry_run()
        print("dry-run: ок")
    elif mode == "--check":
        n = check()
        print("check:", "ок" if n == 0 else f"замечаний {n}")
        return int(n > 0)
    elif mode == "--finish":
        finish()
    elif mode == "c2":
        run_c2(arg)
    else:
        run()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except NotRegistered as e:
        sys.exit(f"ОТКАЗ: {e}")
