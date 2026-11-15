"""W1-B, проверяющий (стадия 2): известный ответ под риски механизма аналогов (`docs/otchety/harj_struct/W1/B/RISKS.md`).
Веса, квантиль, зажим считаются здесь независимо (циклы, не код команды). `load(mutant_src)` — копия `wb_core.py` с подложенной ошибкой,
загружается через importlib без записи в `sys.modules` (№ 43/52/110). Каждая мутация обязана ронять свой тест (`test_s18_wb_mut.py`)."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "models_v2/s18/wb_core.py"


def load(replace=None, tmp=None, name="wb_core_probe"):
    text = SRC.read_text()
    if replace:
        old, new = replace
        assert text.count(old) == 1, "мутация не находит место: %r" % old
        text = text.replace(old, new)
        p = Path(tmp) / (name + ".py")
        p.write_text(text)
    else:
        p = SRC
    spec = importlib.util.spec_from_file_location(name, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def oracle_sim(Z, T, q, alpha=0.5):
    ZT = [list(Z[i]) for i in T]
    n = len(ZT)
    sd = []
    for a in range(3):
        col = [r[a] for r in ZT]
        mu = sum(col) / n
        sd.append(math.sqrt(sum((c - mu) ** 2 for c in col) / n))
    dl = [math.sqrt(sum(((r[a] - Z[q][a]) / sd[a]) ** 2 for a in range(3))) for r in ZT]
    h = sorted(dl)[math.ceil(alpha * n) - 1]
    return np.array([(1 - (d / h) ** 3) ** 3 if d < h else 0.0 for d in dl])


@pytest.fixture(scope="module")
def world():
    g = np.random.default_rng(7)
    Z = g.normal(0, 1, (120, 3)) * np.array([1.0, 0.3, 2.0])
    return Z, np.arange(100), 105


def test_sim_weights_known_answer(world):
    Z, T, q = world
    K = load()
    assert np.allclose(K.sim_weights(Z, T, q), oracle_sim(Z, T, q), rtol=0, atol=1e-14)


def test_sim_weights_pit_only_T_and_q(world):
    """Риск 2: σ, h — только по T; значения Z вне T ∪ {q} не влияют."""
    Z, T, q = world
    K = load()
    Z2 = Z.copy()
    Z2[[100, 101, 110, 119]] = 99.0
    assert np.array_equal(K.sim_weights(Z, T, q), K.sim_weights(Z2, T, q))


def test_query_in_memory_refused(world):
    Z, T, q = world
    with pytest.raises(ValueError):
        load().sim_weights(Z, np.append(T, q), q)


def test_perm_is_noninformative_and_rec_is_recency(world):
    """Риск 7–8: B1a — те же веса, но без связи с δ и давностью; B1b — давность. Число w>0 и мультимножество равны."""
    Z, T, q = world
    K = load()
    ws = {k: K.weights(k, Z, T, q, (3, 1, q)) for k in ("sim", "perm", "rec")}
    assert all(np.array_equal(np.sort(ws["sim"]), np.sort(ws[k])) for k in ("perm", "rec"))
    pos = np.arange(len(T))
    assert np.all(np.diff(ws["rec"]) >= 0) and ws["rec"][-1] == ws["sim"].max()
    dl = np.sqrt((((Z[T] - Z[q]) / Z[T].std(axis=0)) ** 2).sum(axis=1))
    r_sim = np.corrcoef(ws["sim"], -dl)[0, 1]
    r_perm = np.corrcoef(ws["perm"], -dl)[0, 1]
    assert r_sim > 0.7 and abs(r_perm) < 0.3
    assert abs(np.corrcoef(ws["perm"], pos)[0, 1]) < 0.3          # перестановка не есть давность
    assert not np.array_equal(ws["perm"], ws["sim"])


def test_perm_depends_on_key_and_is_deterministic(world):
    Z, T, q = world
    K = load()
    a, b = K.weights("perm", Z, T, q, (3, 1, q)), K.weights("perm", Z, T, q, (3, 1, q))
    assert np.array_equal(a, b)
    assert not np.array_equal(a, K.weights("perm", Z, T, q, (3, 2, q)))


def test_wquant_known_answer():
    K = load()
    x = np.array([5.0, 1.0, 2.0, 3.0, 9.0])
    w = np.array([0.0, 2.0, 1.0, 1.0, 0.0])            # точки с w = 0 не участвуют: x = 1, 2, 3; p = 0, 2/3, 1
    assert K.wquant(x, w, 0.99) == pytest.approx(2.0 + (0.99 - 2 / 3) * 3.0, abs=1e-14)
    g = np.random.default_rng(0).lognormal(0, 0.6, 300)
    assert K.wquant(g, np.ones(300), 0.99) == pytest.approx(np.quantile(g, 0.99), rel=1e-14)


def test_clip_stats_weighted_known_answer():
    K = load()
    x0, w = np.array([1.0, 2.0, 3.0, 50.0]), np.array([1.0, 1.0, 1.0, 1.0])
    c, m = K.clip_stats_w(x0, w)
    assert c == pytest.approx(np.quantile(x0, 0.99), rel=1e-14)
    assert m == pytest.approx(np.minimum(x0, c).mean(), rel=1e-14)
    w2 = np.array([3.0, 1.0, 0.0, 0.0])
    c2, m2 = K.clip_stats_w(x0, w2)
    assert c2 == pytest.approx(1.99, rel=1e-14)                   # x = 1, 2; w = 3, 1: p = 0, 1
    assert m2 == pytest.approx((3 * 1.0 + 1 * 1.99) / 4.0, rel=1e-14)


def test_real_pool_is_closed_at_D_and_blocks_are_disjoint_and_earlier():
    """Риск 1, 5: пул t⁺ ≤ D; блок валидации после обучающей части и не пересекается с ней."""
    import pandas as pd
    from models_v2.s18 import r_loss as RL
    from models_v2.s18 import r_walk as W
    from models_v2.s18 import wb_core as K
    from models_v2.s18 import wb_walk as WW
    b = WW.base()
    ctx, tp, xd = b["ctx"], pd.DatetimeIndex(b["x"]["t_plus"]), pd.DatetimeIndex(b["x"]["d"])
    n = 0
    for a, e in W.month_bounds(ctx)[::9]:
        P = np.asarray(RL.pool_of(K.ARCH, ctx.D, ctx.x, a))
        if len(P) < W.MIN_POOL:
            continue
        n += 1
        assert tp[P].max() <= xd[a] and a not in P
        for T, V in W.blocks(P):
            assert not set(T) & set(V) and tp[T].max() < tp[V].min()
    assert n >= 5
