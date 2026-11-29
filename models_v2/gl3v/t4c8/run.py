"""Р6-K8D, K8-4: счёт dev цикла 8 (шкала О, ARH8 разд. 9). CLI (из корня; процессов ≤ 2, потоки `num_threads` = 2):

  python3 -W ignore -m models_v2.gl3v.t4c8.run --dry-run [--h H]   сторож регистрации и входы (PIN, кадры) без счёта и без записи
  python3 -W ignore -m models_v2.gl3v.t4c8.run --h H               счёт dev по h ∈ {1, 5, 22}: сторож -> ступени и правила карточки -> к2 -> файл ряда -> результаты в реестр
  python3 -W ignore -m models_v2.gl3v.t4c8.run --check [--h H]     только чтение: записанные ряды против пересчёта применения (`run_io.check_file`) и реестра

Сторож регистрации (классы № 174, 216): до любых вычислений и записи каждая пара единицы h (`ladder.registered(h)`) обязана быть в реестре (kind = reg) с тем же `code_sha` и `params_sha`,
что сейчас (`reg.code_sha`, `reg.params_sha`); входы K8-0 — по PIN (`reg.pin_check`); результатов `T4C8H{h}.*` в реестре ещё нет; файла ряда нет. Иначе — отказ (`NotRegistered`), ничего не считано и не записано.
Ряд — `data/regen/gl3v/T4/T4C8H{h}.unit_h{h}_O.pkl` (новый файл; иное содержимое при повторе — отказ), результаты — `common/reestr.record`. Снимки `RFit` по месяцам — в ряд единицы.
Любой неизвестный аргумент — отказ без записи. Full — лист K8-6. Запускать через журнал `common/zapusk`, по одному h на процесс (не больше двух одновременно)."""
from __future__ import annotations

import os

NUM_THREADS = 2
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = str(NUM_THREADS)                 # до импорта numpy: BLAS и OpenMP — 2 потока

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c8 import inputs as I8, ladder as LD, reg as RG, run_calc as RC, run_io as IO

C1K_UNIT = {1: "T4C5H1.unit_h1_O.pkl", 5: "T4C7H5.unit_h5_O.pkl", 22: "T4C5H22.unit_h22_O.pkl"}     # ряд к1 — единица C5 / C7 (как карточки)
FLAGS = {"--dry-run", "--check"}


class NotRegistered(Exception):
    """Сторож регистрации: пара не в реестре, sha не сходятся, результаты уже есть или ряд уже записан. Отказ до вычислений и записи."""


def shas() -> tuple:
    return RG.code_sha(), RG.params_sha()


def guard(h: int, path: Path = reestr.REESTR, sha: tuple | None = None, out: Path = IO.OUT, pin: bool = True, fresh: bool = True) -> None:
    """Сторож регистрации: все пары h в реестре с текущими sha; `fresh` — результатов и файла ряда ещё нет (режим счёта)."""
    if h not in LD.HS:
        raise NotRegistered(f"h = {h}: допустимы {LD.HS}")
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


def load(h: int) -> dict:
    """Входы счёта h: кадр K8-0 (PIN sha единиц), ключ, ln-ряды, ряд к1 из единицы; h1 — GBM C7 для диагностики HHg."""
    fr = I8.frame(h)
    c1k = np.asarray(I8.load_unit(C1K_UNIT[h])["series"]["C1k"], float)
    if len(c1k) != len(fr):
        raise I8.SpecMismatch(f"h{h}: ряд к1 длиной {len(c1k)} ≠ {len(fr)} строк кадра")
    col = {k: fr[k].to_numpy(float) for k in ("lb0", "lf0", "ll", "lx", "llin") if k in fr.columns}
    if h == 1:
        gbm = np.asarray(I8.load_unit("T4C7H1.unit_h1_O.pkl")["series"]["GBM"], float)
        if len(gbm) != len(fr):
            raise I8.SpecMismatch("h1: ряд GBM C7 не по ключу кадра")
        col["lgbm"] = gbm
    return ctx_of(h, fr[["date", "ticker", "y", "tp"]].reset_index(drop=True), col, c1k)


def ctx_of(h: int, key, col: dict, c1k) -> dict:
    ns = lambda s: s.to_numpy("datetime64[ns]")  # noqa: E731
    return dict(h=h, key=key, tk=pd.factorize(key["ticker"], sort=True)[0], d=ns(key["date"]), tp=ns(key["tp"]), y=key["y"].to_numpy(float), col=col, c1k=np.asarray(c1k, float))


def run_h(h: int, path: Path = reestr.REESTR, out: Path = IO.OUT, ctx: dict | None = None, strict: bool = True, sha: tuple | None = None, pin: bool = True,
          log=print) -> dict:
    guard(h, path, sha, out, pin)                                  # все отказы — до вычислений и записи
    u = RC.compute(load(h) if ctx is None else ctx, strict, log=log)
    log(f"h{h}: {IO.write_unit(IO.unit_path(h, out), u)}; F = {u['f_name']}, М17 dev {u['f_score']['m17']:.6f}, B0 {u['scores']['B0']['m17']:.6f}")
    log(f"h{h}: результатов в реестр: {IO.record_all(u, h, path)}")
    return u


def dry_run(hs: tuple, path: Path = reestr.REESTR, sha: tuple | None = None, pin: bool = True, log=print) -> None:
    """Сторож (без требования «результатов нет») и входы K8-0 по каждому h; ничего не считает и не пишет."""
    for h in hs:
        guard(h, path, sha, pin=pin, fresh=False)
        if pin:
            fr = I8.frame(h)
            log(f"h{h}: пар {len(LD.registered(h))} зарегистрировано, sha сходятся; кадр {len(fr)} строк, бумаг {fr['ticker'].nunique()}")


def check(hs: tuple, path: Path = reestr.REESTR, out: Path = IO.OUT, log=print) -> int:
    """Только чтение. -> число замечаний."""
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
    if len(rest) == 2 and rest[0] == "--h" and rest[1].isdigit() and int(rest[1]) in LD.HS:
        h = int(rest[1])
    elif rest:
        raise SystemExit(__doc__ + f"\nнеизвестные аргументы {rest}: отказ без записи")
    if len(set(flags)) != len(flags) or len(flags) > 1 or (not flags and h is None):
        raise SystemExit(__doc__ + "\nнужен один из режимов: --dry-run, --check, --h {1,5,22}")
    return (flags[0] if flags else "run"), h


def main(a: list) -> int:
    mode, h = parse(a)
    hs = (h,) if h else LD.HS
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
