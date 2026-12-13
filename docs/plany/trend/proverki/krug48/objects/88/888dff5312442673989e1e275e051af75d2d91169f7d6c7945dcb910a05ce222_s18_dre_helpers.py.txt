"""Тестировщик HT (Ж-301): помощники для `tests/test_s18_dre_hist*.py` (тестов здесь нет).
- Модули `dre_hist{,_adm,_md,_t,_tie}` — `HM, AD, MD, HT, TI`. Мутанты: `DREHT_MUT_DIR` — каталог копий (вне дерева); при заданной переменной ВСЕ пять модулей грузятся из каталога
  (нет копии — из дерева) под теми же именами, поэтому мутант виден остальным модулям.
- `syn(n, seed)` — синтетика: даты (24.02.2022 одна), положительные потери всех шести рядов. Оракулы — на numpy/math, без кода под тестом: `nw_p`, `holm`, `sigma_lr`.
- `fake_ps(tmp)` — `C.Paths(root=tmp, wave=W15)` с заглушкой CHECKPOINT; `snap` — sha файлов (сторож «до/после»)."""
import hashlib
import importlib
import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PKG, MUT = "models_v2.s18", os.environ.get("DREHT_MUT_DIR")
ORDER = ("dre_hist_adm", "dre_hist_md", "dre_hist_t", "dre_hist_tie", "dre_hist")


def _load():
    importlib.import_module(PKG)
    if MUT:
        pkg = sys.modules[PKG]
        for n in ORDER:
            p = Path(MUT) / (n + ".py")
            p = p if p.exists() else ROOT / "models_v2/s18" / (n + ".py")
            spec = importlib.util.spec_from_file_location(PKG + "." + n, p)
            m = importlib.util.module_from_spec(spec)
            sys.modules[PKG + "." + n] = m
            setattr(pkg, n, m)
            spec.loader.exec_module(m)
    return [importlib.import_module(PKG + "." + n) for n in ORDER]


AD, MD, HT, TI, HM = _load()
from models_v2.s18 import a_eval_stat as S  # noqa: E402
from models_v2.s18 import w1_eval_cfg as C  # noqa: E402
from models_v2.s18 import w15_eval as E  # noqa: E402

DAY = pd.Timestamp("2022-02-24")
NAMES = (HT.DRE, HT.DRR, HT.W9, "K1", "K2", "K3")
Z90 = 1.6448536269514722


def dates(n_year: int = 16) -> pd.DatetimeIndex:
    d = [pd.bdate_range("%d-01-10" % y, periods=n_year * 15)[::15] for y in range(2018, 2026)]
    d += [pd.bdate_range("2026-01-12", "2026-02-27")[::4], pd.bdate_range("2026-03-02", "2026-11-10")[::15]]
    return pd.DatetimeIndex(sorted(set(t for x in d for t in x) | {DAY}))


def syn(seed: int = 1) -> tuple:
    """(ls, tp, act): DRe лучше K1/K2/K3 заметно, против W9/DRr — слабо; act — произвольная булева маска «активных» дат."""
    tp = dates()
    n, r = len(tp), np.random.default_rng(seed)
    base = r.gamma(3.0, 0.07, n) + 0.05
    ls = {HT.W9: base, HT.DRE: base * (1 - 0.01 + 0.03 * r.standard_normal(n)), HT.DRR: base * (1 + 0.004 + 0.03 * r.standard_normal(n)),
          "K1": base * (1.3 + 0.05 * r.standard_normal(n)), "K2": base * (1.04 + 0.05 * r.standard_normal(n)), "K3": base * (1.05 + 0.05 * r.standard_normal(n))}
    ls = {k: np.abs(v) + 1e-3 for k, v in ls.items()}
    return ls, tp, r.random(n) < 0.6


def nw_var(d) -> tuple:
    """(σ²_LR, lag): Бартлетт, γ_l = Σ u_t u_{t−l} / n; lag = ceil(4 (n/100)^(2/9))."""
    d = np.asarray(d, float)
    n = len(d)
    lag, u = int(math.ceil(4.0 * (n / 100.0) ** (2.0 / 9.0))), d - d.mean()
    s = float((u * u).sum()) / n + 2 * sum((1 - l / (lag + 1)) * float((u[l:] * u[:-l]).sum()) / n for l in range(1, lag + 1))
    return s, lag


def nw_p(lh, lb) -> float:
    """Односторонний p «ряд h лучше базы»: z = mean(lb − lh)/sqrt(σ²/n)."""
    d = np.asarray(lb, float) - np.asarray(lh, float)
    s, _ = nw_var(d)
    return 0.5 * math.erfc(d.mean() / math.sqrt(s / len(d)) / math.sqrt(2))


def holm(p, N=None) -> list:
    N = N or len(p)
    o, run = [0.0] * len(p), 0.0
    for r, i in enumerate(sorted(range(len(p)), key=lambda i: p[i])):
        run = max(run, min(1.0, (N - r) * p[i]))
        o[i] = run
    return o


def fake_ps(tmp: Path) -> "C.Paths":
    ps = C.Paths(root=tmp, wave=E.WAVE)
    ps.ckpt.parent.mkdir(parents=True, exist_ok=True)
    ps.ckpt.write_text('{"S.W15.DR.registered": {"n": 1091}}', encoding="utf-8")
    ps.trials.write_text("id,n\nx,1\n", encoding="utf-8")
    return ps


def build_res(root: Path, seed: int = 9) -> dict:
    """Готовый `res` (как у `compute`) на малой синтетике; читаемые файлы допуска создаются в `root` (для sha шапки)."""
    ls, tp, act = syn(seed)
    for f in AD.FILES:
        (Path(root) / f).parent.mkdir(parents=True, exist_ok=True)
        (Path(root) / f).write_text("заглушка " + f, encoding="utf-8")
    return dict(t1=HT.t1(ls, tp, 1091), t2=HT.t2(ls, tp, act), t3=HT.t3(ls, tp), inputs={"data/a.parquet": "abc", "x/REG.json": "def"},
                ties=["сверка один", "сверка два"], adm=["### Раздел допуска", "- строка допуска"], N=1091, root=Path(root))


def snap(paths) -> dict:
    return {str(p): hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sorted(paths) if Path(p).is_file()}
