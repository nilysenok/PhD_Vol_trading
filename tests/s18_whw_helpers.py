"""W15-HW, тестировщик: общие помощники для `tests/test_s18_whw_*.py` (тестов в этом файле нет). Схема — `tests/s18_wsv_helpers.py`.
- Мутанты — только копии исходников `models_v2/s18/whw_*.py` в tmp_path (`load_copy`); основное дерево не меняется. Якорь, не найденный в исходнике, — RuntimeError
  (не засчитывается как «поймано»). `caught(check, *args)` — True, если проверка упала AssertionError или SystemExit.
- Мутант `whw_model` подключается к копии `whw_walk` как `HM` (`walk_copy(..., model=)`); мутант `whw_walk` — копия с теми же импортами.
- Реальные календарь, W9, маска и φ_d — `D()` (цели NaN; синтетика `whw_syn` с seeds тестов 85400…85499). Реальные цели (энергии групп на t⁺) читаются только
  `frame(targets=True)` в проверке выравнивания строк (без подгонки и потерь). Склад — scratchpad автора (`WD.SCR_STORE`); путь данных `W15/HW` не создаётся;
  боевые FREEZE/ADMIT, CHECKPOINT, ALL_TRIALS не трогаются. Seeds допуска (диапазон 95-тысяч, 4-я сотня) не используются."""
import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s18 import whw_adm as AD  # noqa: E402
from models_v2.s18 import whw_chk as CK  # noqa: E402
from models_v2.s18 import whw_data as WD  # noqa: E402
from models_v2.s18 import whw_model as HM  # noqa: E402
from models_v2.s18 import whw_syn as SY  # noqa: E402
from models_v2.s18 import whw_walk as SW  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / "models_v2/s18"
SEEDS = dict(null=85400, eff=85401, prop=85402, pit=85403, lemma=85404, bars=85405, drop=85406)
HAS_STORE = WD.SCR_STORE.exists()
_C = {}


def caught(check, *args) -> bool:
    try:
        check(*args)
    except (AssertionError, SystemExit):
        return True
    return False


def load_copy(tmp: Path, name: str, pairs, tag: str):
    src = (MOD / (name + ".py")).read_text(encoding="utf-8")
    for old, new in pairs:
        if old not in src:
            raise RuntimeError("якорь мутанта не найден в %s: %r" % (name, old[:70]))
        src = src.replace(old, new, 1)
    f = Path(tmp) / ("%s_%s.py" % (name, tag))
    f.write_text(src, encoding="utf-8")
    full = "models_v2.s18.%s_%s" % (name, tag)
    spec = importlib.util.spec_from_file_location(full, f)
    m = importlib.util.module_from_spec(spec)
    sys.modules[full] = m
    spec.loader.exec_module(m)
    return m


def walk_copy(tmp: Path, pairs=(), model=None, tag="w"):
    """Копия `whw_walk` (с заменой текста) и, при необходимости, подменённой моделью `HM`."""
    m = load_copy(tmp, "whw_walk", pairs, tag)
    if model is not None:
        m.HM = model
    return m


def D() -> dict:
    if "D" not in _C:
        _C["D"] = SW.frame(targets=False)
    return _C["D"]


def world(name: str, seed=None) -> dict:
    key = (name, seed)
    if key not in _C:
        s = SEEDS[name] if seed is None else seed
        _C[key] = SY.with_y(D(), SY.WORLDS[name](D(), s))
    return _C[key]


def run(SWm, Ds: dict, var: str, **kw):
    parts = SWm.walk(Ds, var, **kw)
    return parts, SWm.assemble(Ds, var, parts)


def acts(Dd=None) -> list:
    from models_v2.s16 import x1_ya_walk as YA
    from models_v2.s18 import r_loss as RL
    from models_v2.s18 import r_walk as RW
    Dd = Dd or D()
    return [a for a in YA.month_starts(Dd["x"]["d"]) if len(RL.pool_of("CK", None, Dd["x"], a)) >= RW.MIN_POOL]


def synth_bars(n_days: int = 14, seed: int = SEEDS["bars"], p_zero: float = 0.12, drop: bool = False) -> pd.DataFrame:
    """Синтетические 10-минутные бары (2019, будни, основная сессия 10:00–18:40 = 53 бара); часть баров с r = 0 (close = предыдущему).
    drop=True: в части сессий выброшены бары (не первый), слот остаётся пустым (отсутствующий слот)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-03-04", periods=n_days)
    rows = []
    for k, dd in enumerate(days):
        px = 250.0 * float(np.exp(rng.normal(0, 0.01)))
        gone = set(rng.choice(np.arange(1, 53), size=4 + k % 3, replace=False).tolist()) if drop and k % 2 == 0 else set()
        for i in range(53):
            t = dd + pd.Timedelta(hours=10) + pd.Timedelta(minutes=10 * i)
            c = px if rng.random() < p_zero else px * float(np.exp(rng.normal(0, 0.002)))
            if i not in gone:
                rows.append((t, px, max(px, c), min(px, c), c, 100.0))
            px = c
    return pd.DataFrame(rows, columns=["begin", "open", "high", "low", "close", "volume"])


def vec_energies(x) -> dict:
    """Независимый Хаар вектора 64 (чистый python): энергии уровней и групп в масштабе 1e4."""
    a = [float(v) for v in x]
    e = []
    for _ in range(6):
        nxt, en = [], 0.0
        for p in range(len(a) // 2):
            en += (a[2 * p] - a[2 * p + 1]) ** 2 / 2.0
            nxt.append((a[2 * p] + a[2 * p + 1]) / 2.0 ** 0.5)
        e.append(1e4 * en)
        a = nxt
    e0 = 1e4 * a[0] ** 2
    return dict(es=e[0] + e[1], el=e[2] + e[3] + e[4] + e[5] + e0, e0=e0, e=e)


def oracle_energies(b: pd.DataFrame) -> pd.DataFrame:
    """Независимый расчёт склада энергий групп (чистый python, попарные суммы и разности без `whw_data.haar`): r₁ = ln(c₁/o₁), далее close-к-close среди
    присутствующих баров; слот = (минуты − 600)/10; x — вектор 64, 0 в отсутствующем слоте и дополнении; e_j = Σ (a_{2p} − a_{2p+1})²/2, e₀ = a₀²."""
    out = []
    for dd, g in b.sort_values("begin").groupby(b["begin"].dt.normalize()):
        c, o = g["close"].to_numpy(float), g["open"].to_numpy(float)
        r = np.diff(np.log(c), prepend=np.log(o[0]))
        r[0] = np.log(c[0] / o[0])
        slot = ((g["begin"].dt.hour * 60 + g["begin"].dt.minute).to_numpy() - 600) // 10
        a = [0.0] * 64
        for s, v in zip(slot, r):
            a[int(s)] = float(v)
        e = []
        for _ in range(6):
            nxt, en = [], 0.0
            for p in range(len(a) // 2):
                en += (a[2 * p] - a[2 * p + 1]) ** 2 / 2.0
                nxt.append((a[2 * p] + a[2 * p + 1]) / 2.0 ** 0.5)
            e.append(1e4 * en)
            a = nxt
        e0 = 1e4 * a[0] ** 2
        x = np.zeros(64)
        x[slot] = r
        rv40 = 1e4 * float(np.sum(x.reshape(16, 4).sum(1) ** 2))
        rv = 1e4 * float(np.sum(r * r))
        es, el = e[0] + e[1], e[2] + e[3] + e[4] + e[5] + e0
        out.append(dict(date=dd, rv=rv, es=es, el=el, e0=e0, e1=e[0], e2=e[1], e3=e[2], e4=e[3], e5=e[4], e6=e[5], rv40=rv40, n_bars=len(g), phi=el / rv))
    return pd.DataFrame(out).set_index("date")
