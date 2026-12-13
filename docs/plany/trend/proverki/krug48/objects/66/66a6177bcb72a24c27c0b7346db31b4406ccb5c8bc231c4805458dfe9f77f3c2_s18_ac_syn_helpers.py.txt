"""AC-TUNE-T / AC-SYN-T, тестировщик: общее для `tests/test_s18_ac_tune*.py`, `test_s18_ac_syn*.py`, `test_s18_ac_freeze*.py` (S_AC_SPEC разд. 5.7, 5.8, 7, 9; GATES_AC N.G1, Y.G1–Y.G4, F.G1).
- `tune()`, `tune_chk()` — боевые `ac_tune`, `ac_tune_chk` (первым torch, № 152); `syn()`, `freeze()` — `ac_syn`, `ac_freeze`, если файла ещё нет — тест пропускается с причиной;
- `mutant(short, edits, tmp)` — копия `models_v2/s18/<short>.py` с точечными заменами `(старое, новое, число вхождений)` под уникальным именем, в `sys.modules` и в пакет НЕ попадает;
  число вхождений проверяется (замена мимо места — ошибка теста, а не «пойманный» мутант); сторож `amd_guard` и `pandas.read_parquet` возвращаются после загрузки (№ 43/52/110/185);
- `make_F(sh, gd)` — плоские числа повторов в формате `ac_tune.derive` (оба уровня, ряды AM/AMT, обе процедуры; меры e, efr — разные числа, контроль силы № 184);
- `copy_ckpt(tmp)` — копия боевого CHECKPOINT в tmp (формат indent 1 + sort_keys сохраняется побайтно).
Ничего не пишется в data/, docs/, реестр, боевой CHECKPOINT, `AC/`; проверочный набор не вызывается (класс № 145)."""
import hashlib
import importlib
import importlib.util
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
PKG = "models_v2.s18"
ORIG_READ = pd.read_parquet
CKPT = ROOT / "docs/otchety/harj_x1/CHECKPOINT.json"
TRIALS = ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"
CSV_TUNE = ROOT / "docs/otchety/harj_struct/S_AC_TUNE.csv"
AC_DIR = ROOT / "data/regen/harj_struct/AC"
SCENS = ("mem", "int", "null")
KINDS = ("AM", "AMT")
GD = {("mem", "B"): 0.0027, ("mem", "A"): 0.0020, ("int", "B"): 0.0134, ("int", "A"): 0.0100}


def _imp(short: str, skip_if_absent: bool = False):
    import torch  # noqa: F401  (первым, класс № 152)
    if skip_if_absent and not (ROOT / "models_v2/s18" / (short + ".py")).exists():
        pytest.skip("models_v2/s18/%s.py ещё не написан кодером (параллельный лист)" % short)
    return importlib.import_module("%s.%s" % (PKG, short))


def tune():
    return _imp("ac_tune")


def tune_chk():
    return _imp("ac_tune_chk")


def syn():
    return _imp("ac_syn", True)


def syn_chk():
    return _imp("ac_syn_chk", True)


def freeze():
    return _imp("ac_freeze", True)


def restore() -> None:
    g = sys.modules.get(PKG + ".amd_guard")
    if g is not None:
        g.uninstall()
    pd.read_parquet = ORIG_READ


def edited(src: str, edits) -> str:
    for old, new, cnt in edits:
        if src.count(old) != cnt:
            raise AssertionError("мутант: %r найдено %d раз, ожидалось %d" % (old, src.count(old), cnt))
        src = src.replace(old, new)
    return src


def mutant(short: str, edits, tmp):
    """Модуль-копия `short` с правками. Не в sys.modules; состояние процесса возвращается."""
    _imp("ac_tune")
    p = Path(tmp) / (short + ".py")
    p.write_text(edited((ROOT / "models_v2/s18" / (short + ".py")).read_text(encoding="utf-8"), edits), encoding="utf-8")
    name = "%s_mut_%s" % (short, uuid.uuid4().hex[:8])
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    try:
        spec.loader.exec_module(m)
    finally:
        sys.modules.pop(name, None)
        restore()
    return m


def sha(p) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def unit(n: int = 16, k: int = 1) -> np.ndarray:
    """Ряд со средним 0 и с. о. (ddof = 1) ровно 1."""
    x = np.array([(-1.0) ** i * (1.0 + 0.1 * i) + 0.3 * k * (i % 3) for i in range(n)])
    x -= x.mean()
    return x / x.std(ddof=1)


def make_F(sh, gd=GD, nrep: int = 16, null_cost: float = 0.01) -> dict:
    """sh(scen, r, lv, proc, m) — доля (m = «e» или «efr»); e(AM) = 0,05, e(AMT) = e(AM) + доля·ḡ(scen, lv). S-null′ — без доли, цена новой процедуры `null_cost`."""
    T = tune()
    F = {}
    for scen in SCENS:
        for r in range(nrep):
            f = {"n1m": 10.0, "n1t": 2.0, "n1c": 1.0}
            for lv in ("A", "B"):
                for kind in KINDS:
                    tag = "%s.%s" % (lv, kind)
                    f.update({"tf." + tag: 0.2, "chg." + tag: 0.1, "gam_c." + tag: 0.5, "gam_p." + tag: 0.4})
                    f.update({"lam_%g.%s" % (lam, tag): 0.25 for lam in (0.0,) + tuple(T.AT.RW.LAMS)})
                    for proc in T.PROCS:
                        for m in ("e", "efr"):
                            base = 0.05 + (null_cost if scen == "null" and proc == "new" else 0.0)
                            add = 0.0 if scen == "null" or kind == "AM" else sh(scen, r, lv, proc, m) * gd[(scen, lv)]
                            f["%s.%s.%s" % (m, tag, proc)] = base + add
            F[(scen, r)] = f
    return F


def table(rows) -> dict:
    return {k: v for k, v, _ in rows}


def copy_ckpt(tmp) -> Path:
    p = Path(tmp) / "CHECKPOINT.json"
    p.write_bytes(CKPT.read_bytes())
    return p


# ---- AC-SYN: плоские числа повторов проверочного набора в формате `ac_syn_der.derive(F, R, gd)` ----
SYN_LV = {"mem": {"B": ("AM", "AMT", "AMP"), "A": ("AM", "AMT")}, "int": {"B": ("AM", "AMT", "AMP"), "A": ("AM", "AMT")}, "null": {"B": ("AM", "AMT", "AMP")},
          "rob": {"B": ("AM", "AMT")}, "weak": {"B": ("AM", "AMT"), "A": ("AM", "AMT")}}
SYN_GD = {("mem", "B"): 0.0027, ("mem", "A"): 0.0020, ("int", "B"): 0.0134, ("int", "A"): 0.0100, ("rob", "B"): 0.0165, ("rob", "A"): 0.0130, ("weak", "B"): 0.0002, ("weak", "A"): 0.0003}


def derive_fn():
    s = syn()
    return getattr(s, "derive", None) or s.D.derive


def make_syn_F(share, R: int = 16, damp=0.001, qamt: float = 1.0, v_am: float = 0.0, v_amp: float = 0.0, gd=SYN_GD, damp_sd: float = 0.0) -> dict:
    """share(scen, lv, proc, r) — доля (e(AMT) − e(AM))/ḡ; AMP хуже AM на `damp` (Δe(AM − AMP) = −damp); S-null′: Q(AM), Q(AMP) на v_am, v_amp процентов выше Q(AMT)."""
    F = {}
    for scen, lvs in SYN_LV.items():
        for r in range(R):
            f = {"n1m": 10.0, "n1t": 2.0, "n1c": 1.0, "iters": 5.0}
            for lv, kinds in lvs.items():
                for kd in kinds:
                    tag = "%s.%s" % (lv, kd)
                    f.update({"tf." + tag: 0.2, "chg." + tag: 0.1, "gam_c." + tag: 0.5, "gam_p." + tag: 0.4, "lam_0." + tag: 1.0})
                    for p in ("old", "new"):
                        e = 0.05 + 0.001 * ((r * 7) % 5)
                        if kd == "AMT" and scen != "null":
                            e += share(scen, lv, p, r) * gd[(scen, lv)]
                        if kd == "AMP" and p == "new":
                            e += damp + damp_sd * unit(R, 5)[r]
                        qv = {"AM": 1.0 + v_am / 100, "AMT": qamt, "AMP": 1.0 + v_amp / 100}[kd] * (1.0 + 0.001 * r)
                        f.update({"e.%s.%s" % (tag, p): e, "efr.%s.%s" % (tag, p): e * 1.5 + 0.01, "q.%s.%s" % (tag, p): qv, "qfr.%s.%s" % (tag, p): qv * 1.1})
            F[(scen, r)] = f
    return F


def good_share(scen, lv, p, r, m=0.5, sd=0.2):
    u = unit(16, 1)
    return (m + sd * u[r % 16]) if p == "new" else 0.05 + 0.02 * u[r % 16]
