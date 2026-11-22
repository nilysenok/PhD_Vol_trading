"""Общее для тестов оценки RG (T3, `drg_eval_t.py`, `drg_eval.py`, `drg_doc.py`): мутанты — копии исходника в scratchpad (`DRG_T3_MUT_DIR`), синтетические миры таблиц,
временный корень с подставными рядами RG (боевые CHECKPOINT / ALL_TRIALS / выходы RG не создаются и не меняются).
Подставные ряды строятся СВОЕЙ реализацией правила метки (CARD разд. 2), не кодом автора. Seeds мира — 42200…42299 (`SEEDS.md`, тестировщик)."""
from __future__ import annotations

import functools
import hashlib
import json
import os
import shutil
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "models_v2" / "s18"
_SCR = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/rgt3")
MUT_DIR = Path(os.environ.get("DRG_T3_MUT_DIR") or (_SCR if _SCR.parent.exists() else Path(tempfile.gettempdir()) / "rgt3"))
SEED = 42200


def mutant(name: str, old: str, new: str, count: int = 1, tag: str = ""):
    """Копия модуля `name` с одной подменой `old`→`new` (ровно `count` вхождений); копия пишется в MUT_DIR, исполняется с `__file__` оригинала (sha кода, пути)."""
    src = (S18 / (name + ".py")).read_text(encoding="utf-8")
    assert src.count(old) == count, "якорь мутанта %r: %d вхождений, ждали %d" % (old[:60], src.count(old), count)
    MUT_DIR.mkdir(parents=True, exist_ok=True)
    cp = MUT_DIR / ("%s__%s.py" % (name, hashlib.sha1((old + new + tag).encode()).hexdigest()[:8]))
    cp.write_text(src.replace(old, new), encoding="utf-8")
    m = types.ModuleType("models_v2.s18.%s_mut" % name)
    m.__file__, m._copy = str(S18 / (name + ".py")), str(cp)
    exec(compile(cp.read_text(encoding="utf-8"), str(cp), "exec"), m.__dict__)
    return m


def qlike(rv, F):
    r = np.asarray(rv, float) / np.asarray(F, float)
    return r - np.log(r) - 1.0


def tp_index(n: int = 2198) -> pd.DatetimeIndex:
    return pd.bdate_range("2018-01-04", periods=n)


@functools.lru_cache(maxsize=None)
def tw():
    """Мир таблиц n = 2198 с ТОЧНЫМИ Q у W9, K2, K3 (пороги разд. 5.1), RG-e = DRe на «верх», иначе W9; контролям свои потери. Возвращает ls, F, tp, top, lab, rv, g."""
    from s18_w15_helpers import QW, QK3, losses
    n, rng = 2198, np.random.default_rng(SEED)
    qj = QW - 4.5 / 100 * QK3                                   # A_K3 RG-e = 4,5 п.п. ровно
    base = losses(n, SEED, qj, ("DRr",))
    W9, K1, K2, K3 = base["W9-U1n"], base["K1"], base["K2"], base["K3"]
    top = rng.random(n) < 0.24
    top[-1] = top[1000] = True
    DRe = W9 * (1 + 0.02 * rng.standard_normal(n)) ** 2
    DRe = np.where(top, DRe * (1 - 0.15 * rng.random(n)), DRe)
    DRe = DRe * (QW - 4.45 / 100 * QK3) / DRe.mean()            # Q_DRe точный: A_K3(DRe) = 4,45
    DRr = DRe * (1 + 0.03 * rng.standard_normal(n)) ** 2
    RGe = np.where(top, DRe, W9)
    RGr = np.where(top, DRr, W9)
    sh = np.r_[np.zeros(252, bool), top[:-252]]
    RGs = np.where(sh, DRe, W9)
    ls = {"RG-e": RGe, "RG-r": RGr, "RG-s": RGs, "W15-DRe": DRe, "W15-DRr": DRr, "W9-U1n": W9, "K1": K1, "K2": K2, "K3": K3}
    F = {k: 0.2 * (1 + 0.1 * np.sin(np.arange(n) / (7.0 + i))) for i, k in enumerate(ls)}
    F["RG-e"] = np.where(top, F["W15-DRe"], F["W9-U1n"])
    F["RG-r"] = np.where(top, F["W15-DRr"], F["W9-U1n"])
    F["RG-s"] = np.where(sh, F["W15-DRe"], F["W9-U1n"])
    lab = np.where(top, "верх", "не верх").astype(object)
    return dict(ls=ls, F=F, tp=tp_index(n), top=top, N=1098)


def small_world(n: int = 60, seed: int = SEED + 1) -> dict:
    """Согласованный (ls = QLIKE(rv, F) побитно) малый мир для `regime`: режимы, знаки |a| 1…k различны, RG-e = DRe на «верх», иначе W9."""
    rng = np.random.default_rng(seed)
    rv = 0.2 * np.exp(0.3 * rng.standard_normal(n))
    f0 = 0.2 * np.exp(0.1 * rng.standard_normal(n))
    lab = np.array(["RV_d низ", "RV_d сред", "RV_d верх", "мало истории", "нет RV_d"], object)[np.arange(n) % 5]
    a = np.zeros(n)
    act = np.arange(n) % 7 != 0                                    # неактивные даты есть
    mag = rng.permutation(np.arange(1, n + 1)) * 0.001             # попарно различные |a|
    a[act] = (np.where(rng.random(n) < 0.5, 1, -1) * mag)[act]
    fe = f0 * np.exp(a)
    top = lab == "RV_d верх"
    F = {"W9-U1n": f0, "W15-DRe": fe, "RG-e": np.where(top, fe, f0)}
    ls = {k: qlike(rv, v) for k, v in F.items()}
    return dict(ls=ls, F=F, lab=lab, rv=rv, tp=tp_index(n), a=a, act=act)


# ---------- временный корень с подставными рядами RG (по образцу scratchpad/rge/mkroot.py, своя реализация метки) ----------

def _own_labels(d, tp, rv):
    n = len(rv)
    top, lab, rvd = np.zeros(n, bool), np.empty(n, object), np.full(n, np.nan)
    q, nh = np.full(n, np.nan), np.zeros(n, int)
    for i in range(n):
        k = int(np.searchsorted(tp, d[i], "left"))
        nh[i] = k
        if k < i and tp[k] == d[i]:
            rvd[i] = rv[k]
        if not np.isfinite(rvd[i]):
            lab[i] = "нет RV_d"
        elif k < 60:
            lab[i] = "мало истории"
        else:
            q[i] = np.quantile(rv[:k], 2 / 3)
            top[i] = rvd[i] > q[i]
            lab[i] = "верх" if top[i] else "не верх"
    return top, lab, rvd, q, nh


def build_root(dst: Path) -> Path:
    for rel in ("docs/otchety/harj_x1/CHECKPOINT.json", "docs/otchety/harj_x1/ALL_TRIALS.csv", "data/regen/harj_struct/R/rck.parquet", "data/regen/harj_struct/RD/rcd.parquet",
                "docs/otchety/harj_struct/DRE/DX/DX_T4.csv", "docs/otchety/harj_struct/DRE/DRE_HIST_T1.csv", "docs/otchety/harj_struct/DRE/RG/STAT_PLAN.md"):
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, dst / rel)
    for rel in ("data/regen/harj_struct/W15/DR", "docs/otchety/harj_struct/W15/DR"):
        shutil.copytree(ROOT / rel, dst / rel, ignore=shutil.ignore_patterns("_part", "store"))
    for sub in ("W9", "W1", "W11", "W12"):
        if not (dst / "data/regen/harj_struct" / sub).exists():
            os.symlink(ROOT / "data/regen/harj_struct" / sub, dst / "data/regen/harj_struct" / sub)
    rk = pd.read_parquet(dst / "data/regen/harj_struct/R/rck.parquet")
    d, tp, rv = pd.DatetimeIndex(rk["d"]).to_numpy(), pd.DatetimeIndex(rk["t_plus"]).to_numpy(), rk["rv"].to_numpy(float)
    W9 = pd.read_parquet(ROOT / "data/regen/harj_struct/W9/X/W9-U1n.parquet")["F"].to_numpy(float)
    dre = pd.read_parquet(dst / "data/regen/harj_struct/W15/DR/W15-DRe.parquet")["F"].to_numpy(float)
    drr = pd.read_parquet(dst / "data/regen/harj_struct/W15/DR/W15-DRr.parquet")["F"].to_numpy(float)
    top, lab, rvd, q, nh = _own_labels(d, tp, rv)
    out = dst / "data/regen/harj_struct/DRE/RG"
    out.mkdir(parents=True)
    shift = np.r_[np.zeros(252, bool), top[:-252]]
    for i, on, off, sel, name in (("RG-e", dre, W9, top, "DRe"), ("RG-r", drr, W9, top, "DRr"), ("RG-s", dre, W9, shift, "DRe")):
        pd.DataFrame(dict(d=d, t_plus=tp, rv=rv, F=np.where(sel, on, off), src=np.where(sel, name, "W9"), label=lab, rv_d=rvd, q=q, n_hist=nh)).to_parquet(out / (i + ".parquet"))
    rep = dst / "docs/otchety/harj_struct/DRE/RG"
    (rep / "ADMIT.json").write_text(json.dumps(dict(v="drg-admit-1", admitted=True, fail={}), ensure_ascii=False), encoding="utf-8")
    ck = dst / "docs/otchety/harj_x1/CHECKPOINT.json"
    cp = json.loads(ck.read_text(encoding="utf-8"))
    cp["S.RG.registered"] = dict(n_base=1095, n=1098, n_wide_base=3927, n_wide=3953, rows=3, ids=["RG-e", "RG-r", "RG-s"])
    cp["S.ZZ_T3.registered"] = dict(n_base=7000, n=7000, n_wide_base=7000, n_wide=7000, rows=0, ids=[])           # максимум по ключам ≠ N RG (№ 178)
    ck.write_text(json.dumps(cp, indent=1, sort_keys=True, ensure_ascii=False), encoding="utf-8")
    return dst


@functools.lru_cache(maxsize=None)
def master_root() -> Path:
    """Один раз на сессию: корень + готовый результат `compute` (кэш). Копии для тестов — `fresh_root`."""
    return build_root(Path(tempfile.mkdtemp(prefix="drg_t3_")) / "root")


def fresh_root(tmp: Path) -> Path:
    dst = tmp / "root"
    shutil.copytree(master_root(), dst, symlinks=True)
    return dst


def snapshot(root: Path) -> dict:
    """Все обычные файлы корня (кроме симлинков на боевые данные) → sha256."""
    out = {}
    for dp, _dn, fn in os.walk(root, followlinks=False):
        for f in fn:
            p = Path(dp) / f
            out[str(p.relative_to(root))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


@functools.lru_cache(maxsize=None)
def master_res():
    from models_v2.s18 import drg_eval as EV
    from models_v2.s18 import w1_eval_cfg as C
    return EV.compute(C.Paths(root=master_root(), wave="W15"))


def paths(root: Path):
    from models_v2.s18 import w1_eval_cfg as C
    return C.Paths(root=root, wave="W15")
