"""W15-SV, тестировщик: общие помощники для `tests/test_s18_wsv_*.py` (тестов в этом файле нет).
- Мутанты — только копии исходников `models_v2/s18/wsv_*.py` в tmp_path (`load_copy`); основное дерево не меняется. Якорь, не найденный в исходнике, — RuntimeError
  (не засчитывается как «поймано»). `caught(check, *args)` — True, если проверка упала AssertionError или SystemExit.
- Мутант `wsv_model` подключается к копии `wsv_walk` как `SV` (`walk_copy(..., model=)`); мутант `wsv_walk` — копия с теми же импортами.
- Реальные календарь, W9, маска и x_d — `D()` (цели NaN; синтетика `wsv_syn` с seeds тестов 85300…85399). Реальные Y читаются только `frame(targets=True)` в проверке выравнивания
  строк (без подгонки и потерь). Склад — scratchpad автора (`WD.SCR_STORE`); путь данных `W15/SV` не создаётся; боевые FREEZE/ADMIT, CHECKPOINT, ALL_TRIALS не трогаются.
- Seeds допуска (диапазон 95-тысяч, 3-я сотня) не используются."""
import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s18 import wsv_adm as AD  # noqa: E402
from models_v2.s18 import wsv_chk as CK  # noqa: E402
from models_v2.s18 import wsv_data as WD  # noqa: E402
from models_v2.s18 import wsv_model as SVM  # noqa: E402
from models_v2.s18 import wsv_syn as SY  # noqa: E402
from models_v2.s18 import wsv_walk as SW  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT / "models_v2/s18"
SEEDS = dict(null=85300, eff=85301, prop=85302, pit=85303, lemma=85304, bars=85305)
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
    """Копия `wsv_walk` (с заменой текста) и, при необходимости, подменённой моделью `SV`."""
    m = load_copy(tmp, "wsv_walk", pairs, tag)
    if model is not None:
        m.SV = model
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


def synth_bars(n_days: int = 14, seed: int = SEEDS["bars"], p_zero: float = 0.12) -> pd.DataFrame:
    """Синтетические 10-минутные бары (2019, будни, основная сессия 10:00–18:40 = 53 бара); часть баров с r = 0 (close = предыдущему)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2019-03-04", periods=n_days)
    rows = []
    for dd in days:
        px = 250.0 * float(np.exp(rng.normal(0, 0.01)))
        for i in range(53):
            t = dd + pd.Timedelta(hours=10) + pd.Timedelta(minutes=10 * i)
            c = px if rng.random() < p_zero else px * float(np.exp(rng.normal(0, 0.002)))
            rows.append((t, px, max(px, c), min(px, c), c, 100.0))
            px = c
    return pd.DataFrame(rows, columns=["begin", "open", "high", "low", "close", "volume"])


def oracle_days(b: pd.DataFrame) -> pd.DataFrame:
    """Независимый расчёт склада на чистом numpy по барам (r₁ = ln(c₁/o₁), далее close-к-close)."""
    out = []
    for dd, g in b.sort_values("begin").groupby(b["begin"].dt.normalize()):
        c, o = g["close"].to_numpy(float), g["open"].to_numpy(float)
        r = np.diff(np.log(c), prepend=np.log(o[0]))
        r[0] = np.log(c[0] / o[0])
        out.append(dict(date=dd, rv=1e4 * float(np.sum(r * r)), yp=1e4 * float(np.sum(r[r > 0] ** 2)), ym=1e4 * float(np.sum(r[r < 0] ** 2)),
                        n_pos=int((r > 0).sum()), n_neg=int((r < 0).sum()), n_zero=int((r == 0).sum()), rho=float(r.sum() / np.sqrt(np.sum(r * r)))))
    return pd.DataFrame(out).set_index("date")
