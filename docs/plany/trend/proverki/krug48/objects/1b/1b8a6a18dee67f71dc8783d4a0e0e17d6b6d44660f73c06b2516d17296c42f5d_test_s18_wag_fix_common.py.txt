"""W12-AG `wag-pos-fix-1` (Ж-292), тестировщик: общие помощники для `tests/test_s18_wag_fix_*.py` (тестов в этом файле нет).
- `real()` — боевой `models_v2.s18.wag_fix` (torch первым, класс № 152); `mutant_fix(edits, tmp)` — копия `wag_fix.py` в tmp с точечными заменами `(старое, новое, число вхождений)`;
  `mutant_chk(edits, tmp)` — копия `wag_fix_chk.py` (число вхождений проверяется: промах замены — ошибка теста, не «пойманный» мутант). Состояние процесса возвращается (sys.modules, пакет, флаг, № 43/52/110/185).
- независимый оракул: `c_star_ind` (C* = C_R·exp(ΔH*) прямо из `wag_model`), `lay_ind` (`cm_layers.layers` на кадре без обёрток), `qlike_ind`; кэши повторов `honest_gen`, `honest_rep`, `fake_rep`.
Проверки по условиям владельца — `test_s18_wag_fix_chk.py` (1)–(4) и `test_s18_wag_fix_chk2.py` (5).
Seeds тестов — только 98000–98199; проверочный 98500–98999 и настроечный 98300–98399 не вызываются. Боевые `FIX/ADMIT.*` не создаются (замок — только в tmp_path)."""
import contextlib
import hashlib
import importlib
import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402,F401  (первым, № 152)

ROOT = Path(__file__).resolve().parents[1]
PKG = "models_v2.s18"
SLOW = os.environ.get("WAG_FIX_SLOW") == "1"
SEED, SEED2 = 98000, 98001
ACT0 = pd.Timestamp("2020-08-03")
_HON: dict = {}


def real():
    return importlib.import_module(PKG + ".wag_fix")


def real_chk():
    real()
    return importlib.import_module(PKG + ".wag_fix_chk")


def src(name: str) -> str:
    return (ROOT / "models_v2/s18" / name).read_text(encoding="utf-8")


def edited(text: str, edits) -> str:
    for old, new, cnt in edits:
        if text.count(old) != cnt:
            raise AssertionError("мутант: %r найдено %d раз, ожидалось %d" % (old, text.count(old), cnt))
        text = text.replace(old, new)
    return text


def sha(p) -> str:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else "нет"


@contextlib.contextmanager
def mutant_fix(edits, tmp):
    pkg = importlib.import_module(PKG)
    real()
    name = PKG + ".wag_fix"
    old_m, old_a = sys.modules.get(name), getattr(pkg, "wag_fix", None)
    try:
        p = Path(tmp) / "wag_fix.py"
        p.write_text(edited(src("wag_fix.py"), edits), encoding="utf-8")
        spec = importlib.util.spec_from_file_location(name, p)
        m = importlib.util.module_from_spec(spec)
        sys.modules[name] = m
        spec.loader.exec_module(m)
        yield m
    finally:
        sys.modules.pop(name, None)
        if old_m is not None:
            sys.modules[name] = old_m
        if old_a is not None:
            pkg.wag_fix = old_a
        real().set_valid_flag(False)


@contextlib.contextmanager
def mutant_chk(edits, tmp):
    real_chk()
    p = Path(tmp) / "wag_fix_chk_mut.py"
    p.write_text(edited(src("wag_fix_chk.py"), edits), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(PKG + ".wag_fix_chk_mut", p)
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
        yield m
    finally:
        real().set_valid_flag(False)


# ------------------------------------------------------------------ независимый оракул (формулы AUDIT_ADMIT разд. 2, 7; код слоёв — тот же `cm_layers.layers`)
def frame0() -> dict:
    from models_v2.s18 import wag_walk as W
    return W.frame()


def c_star_ind(a_true=None) -> np.ndarray:
    from models_v2.s18 import wag_model as WM
    from models_v2.s18 import wag_syn as SY
    Fr = frame0()
    a = SY.A_POS if a_true is None else a_true
    dh = WM.predict(np.asarray(a, float), WM.Sub(Fr["T"], np.arange(len(Fr["d"])), Fr["T"]["Z"]["main"]))
    return Fr["CR"] * np.exp(dh)


def lay_ind(y, c) -> pd.DataFrame:
    from models_v2.s18 import cm_layers as CL
    Fr = frame0()
    x = Fr["x"].copy()
    x["rv"] = np.asarray(y, float)
    return CL.layers(x, np.asarray(c, float), Fr["gap"])


def qlike_ind(y, f) -> float:
    u = np.asarray(y, float) / np.asarray(f, float)
    return float(np.mean(u - np.log(u) - 1.0))


def honest_gen() -> dict:
    """Истинная генерация pos на seed 98000 (честный модуль, один раз на процесс, ~12 с)."""
    if "gen" not in _HON:
        w = real()
        _HON["gen"] = w.generate(w.c_star("pos"), w.z_of(SEED))
    return _HON["gen"]


def honest_rep() -> dict:
    """Повтор pos на seed 98000: генерация + кадр + проход AG1 (медленно; один раз на процесс)."""
    if "rep" not in _HON:
        _HON["rep"] = real().run_rep("pos", SEED)
    return _HON["rep"]


def fake_rep() -> dict:
    """Повтор без прохода AG (быстро): ΔH — известный детерминированный вектор, выпуск и F_fr — из независимого 𝓛; проводка `series`/`q_rep`/`g_rep` проверяется на нём. Один раз на процесс."""
    if "fake" not in _HON:
        w, g = real(), honest_gen()
        Fw = w.frame_w(g["Y"])
        d = pd.DatetimeIndex(frame0()["d"])
        dh = 0.03 * np.sin(np.arange(len(d)) / 17.0) - 0.01
        C = frame0()["CR"] * np.exp(dh)
        df = pd.DataFrame(dict(d=d, rv=g["Y"], C_R=frame0()["CR"], C=C, F0=Fw["F0"], pi0=Fw["pi0"], dH=dh, F_fr=Fw["F0"] * np.exp(Fw["pi0"] * dh),
                               F=lay_ind(g["Y"], C)["F"].to_numpy(float), active=np.asarray(d >= ACT0), lam=0.01, refit_AG=d.to_period("M").start_time))
        _HON["fake"] = dict(world="pos", seed=SEED, gen=g, Fw=Fw, dfs={"ag1": df})
    return _HON["fake"]
