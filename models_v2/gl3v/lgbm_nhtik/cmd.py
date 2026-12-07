"""Исполнение режимов CLI: обучение, известный ответ, выравнивание, состояние."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_nhtik import inputs, rjady, shag


def _worlds(h: int, root) -> tuple:
    """(мир, H, dsha, step_fn(seed, Y), доп. файлы кода)."""
    if h == 22:
        (pr, X, y), H, ds = inputs.world22(root)
        return (pr, X, y), H, ds, (lambda s, Y: shag.step22(pr, X, y, H, Y, s)), ()
    if h == 5:
        w, H, ds = inputs.world5(root)
        return w, H, ds, (lambda s, A: shag.step5(w, w.X15, H, A, s)), ()
    from models_v2.gl3v.lgbm_nhtik import h1
    return h1.world1(root)


def fit(o: dict) -> int:
    h, seeds = o["h"], ((o["seed"],) if o["seed"] else rjady.SEEDS)
    _, _, ds, step, extra = _worlds(h, o["root"])
    done, total, sec = rjady.run(h, None, step, ds, rjady.code_sha(extra), 60.0 * o["budget"], seeds)
    print(f"h{h}: шагов {done}/{total}, {sec:.0f} с" + ("" if done == total else "; повторить команду"))
    return 0 if done == total else 3


def _diff(mine: pd.DataFrame, saved: pd.DataFrame) -> tuple:
    m = mine.merge(saved[["date", "ticker", "f", "rv"]], on=["date", "ticker"], suffixes=("", "_s"), validate="one_to_one")
    if len(m) != len(mine):
        return float("nan"), False
    d = float(np.abs(np.log(m["f"]) - np.log(m["f_s"])).max())
    return d, d == 0.0


def known(o: dict) -> int:
    """Известный ответ: тот же код без опоры, с маской IRAO, воспроизводит сохранённые ряды по тикерам (h22 H40, шаг 2017 seed 42; h5 H5-22, якорь 2017 seed 42)."""
    from models_v2.gl3v.lgbm_h22t import reglam as rg, rjady as r22
    from models_v2.gl3v.lgbm_h5c import fit as h5fit, inputs as h5in, spec as h5spec
    root, ok = o["root"], True
    (pr, X, y), _, _ = inputs.world22(root)
    mine = shag.step22(pr, X, y, None, 2017, 42, rg.defect_mask(pr, rg.read_pairs()))["test"]
    saved = r22.load_kind("H40", root)[0][42]
    d, bit = _diff(mine, saved[saved["date"].dt.year == 2017])
    print(f"known h22 H40 seed 42 год 2017: строк {len(mine)}, max |Δ ln F| = {d}, побитно: {bit}")
    ok &= bit
    w, _, _ = inputs.world5(root)
    mine5 = shag.step5(w, w.X15, None, 2017, 42, h5in.defect_mask(w.pr))["test"]
    saved5 = h5fit.load_raw("H5-22", h5spec.mk_paths(root))[0][0]
    d5, bit5 = _diff(mine5, saved5[saved5["date"].dt.year.isin((2017, 2018))])
    print(f"known h5 H5-22 seed 42 якорь 2017: строк {len(mine5)}, max |Δ ln F| = {d5}, побитно: {bit5}")
    print("known: DONE" if ok and bit5 else "known: НЕ СОШЛОСЬ — стоп")
    return 0 if ok and bit5 else 1


def align(o: dict) -> int:
    """Опора выровнена с панелями; в строках оценки 2017–2021 пропусков нет; PIT чист."""
    from models_v2.gl3v.lgbm_nhtik import opora
    bad = 0
    for h, world in ((22, inputs.world22), (5, inputs.world5)):
        wd, H, _ = world(o["root"])
        pr = wd[0] if h == 22 else wd.pr
        o_ = opora.read(h)
        te = (pr["date"] >= "2017-01-01").to_numpy()
        miss = int((~np.isfinite(H[te])).sum())
        print(f"align h{h}: строк пар {len(pr)}, с опорой {int(np.isfinite(H).sum())}, без опоры в 2017–2021: {miss}, PIT-нарушений {opora.pit_ok(o_)}")
        bad += miss + opora.pit_ok(o_)
    print("align: DONE" if bad == 0 else "align: НЕ СОШЛОСЬ — стоп")
    return 0 if bad == 0 else 1


def status(o: dict) -> int:
    for h in (22, 5, 1):
        try:
            _, _, ds, _, extra = _worlds(h, o["root"])
        except (ImportError, SystemExit) as e:
            print(f"h{h}: мир недоступен ({e})")
            continue
        n, tot = rjady.status(h, ds, rjady.code_sha(extra))
        print(f"h{h} {n}/{tot}")
    return 0


def dispatch(mode: str, o: dict) -> int:
    if mode == "--fit":
        return fit(o)
    if mode == "--known":
        return known(o)
    if mode == "--align":
        return align(o)
    if mode == "--status":
        return status(o)
    if mode == "--table":
        from models_v2.gl3v.lgbm_nhtik import ocenka
        return ocenka.table(o)
    from models_v2.gl3v.lgbm_nhtik import s0cmd
    return s0cmd.dispatch(mode, o)
