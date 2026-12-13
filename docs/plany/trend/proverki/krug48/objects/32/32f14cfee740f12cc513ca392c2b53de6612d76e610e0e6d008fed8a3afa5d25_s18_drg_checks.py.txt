"""RG, T1: проверки метки/ряда/сдвига, применяемые и к честному модулю, и к мутантам (тестов в этом файле нет). Каждая падает (AssertionError / SystemExit) на нарушении."""
from __future__ import annotations

import numpy as np
import s18_drg_helpers as H


def last(M, rv60: float):
    """62 даты; hist даты i = 61 это rv[0..59] = 0..59 (60 значений), RV_d = rv[60] = rv60."""
    d, tp, rv = H.series(62, lambda i: rv60 if i == 60 else (float(i) if i < 60 else 0.0))
    return M.labels(d, tp, rv)


def check_known(M) -> None:
    """Известный ответ на 72 датах: i = 0 нет пары; i = 60 история 59; i = 61 — 60; строго «>»; NaN / inf → «нет RV_d»; квантиль 2/3 linear."""
    d, tp, rv = H.series(72, lambda i: 1.0 + 0.01 * i)
    L = M.labels(d, tp, rv)
    assert L["lab"][0] == "нет RV_d" and L["k"][0] == -1
    assert L["lab"][60] == "мало истории" and L["n_hist"][60] == 59
    assert all(L["lab"][i] == "верх" for i in range(61, 72)) and L["n_hist"][61] == 60 and L["k"][61] == 60
    assert all(L["lab"][i] == "мало истории" for i in range(1, 61))
    d, tp, rv = H.series(72, lambda i: 2.5)                      # равенство порогу: q = 2.5 точно
    assert all(M.labels(d, tp, rv)["lab"][i] == "не верх" for i in range(61, 72))
    for bad in (np.nan, np.inf, -np.inf):                        # RV_d последней даты (пара 70) — пропуск
        d, tp, rv = H.series(72, lambda i, b=bad: b if i == 70 else 1.0 + 0.01 * i)
        L = M.labels(d, tp, rv)
        assert L["lab"][71] == "нет RV_d" and not L["top"][71] and L["lab"][70] == "верх"
    assert [last(M, v)["lab"][61] for v in (35.0, 39.2, 39.5, 40.0)] == ["не верх", "не верх", "верх", "верх"]   # q = 39.33…: higher 40, nearest 39, 1/2 → 29.5
    q = last(M, 0.0)
    assert abs(q["q"][61] - np.quantile(np.arange(60.0), 2 / 3)) < 1e-12 and q["n_hist"][61] == 60


def check_oracle(M) -> None:
    n_top = 0
    for seed in (42201, 42202, 42203):
        d, tp, rv = H.rand_series(seed)
        L = M.labels(d, tp, rv)
        lab, amb = H.oracle(d, tp, rv)
        assert (L["lab"][~amb] == lab[~amb]).all(), "метка ≠ независимому оракулу, seed %d" % seed
        n_top += int((lab == "верх").sum())
    assert n_top > 100


def vs_f(M, D, f) -> bool:
    """Метки модуля M на реальных массивах D совпадают с признаком f Ж-304 (массив строк) на всех датах."""
    L = M.labels(D["d"], D["tp"], D["rv"])
    return bool(((L["lab"] == "верх") == (f == "RV_d верх")).all() and ((L["lab"] == "мало истории") == (f == "мало истории")).all()
                and ((L["lab"] == "нет RV_d") == (f == "нет RV_d")).all() and ((L["lab"] == "не верх") == np.isin(f, ["RV_d низ", "RV_d сред"])).all())


def rnd_frame(seed: int, n: int = 700):
    """Случайные d, t⁺, rv и три ряда F (W9, DRe, DRr), различающиеся в последнем бите; для build / series_bad."""
    d, tp, rv = H.rand_series(seed, n)
    rng = np.random.default_rng(seed)
    W = 1 + rng.random(n)
    return d, tp, rv, W, W * (1 + rng.random(n) * 0.3), W * (1 + rng.random(n) * 0.2)


def check_build(M) -> None:
    """RG-e, RG-r = побитные копии DRe/DRr при «верх», иначе W9; RG-s — метка i − 252, первые 252 → W9; колонки d, t⁺, rv = входу; series_bad пуст."""
    d, tp, rv, W, E, Rr = rnd_frame(42210)
    fr = M.build(d, tp, rv, W, E, Rr)
    ref = dict(d=d, tp=tp, rv=rv, W9=W, DRe=E, DRr=Rr)
    assert M.series_bad(fr, ref) == []
    top = M.labels(d, tp, rv)["top"]
    assert 20 < top.sum() < len(top)
    sh = np.r_[np.zeros(252, bool), top[:-252]]
    assert sh.sum() > 0
    for i, ex in (("RG-e", np.where(top, E, W)), ("RG-r", np.where(top, Rr, W)), ("RG-s", np.where(sh, E, W))):
        assert np.array_equal(fr[i]["F"].to_numpy().view(np.int64), ex.view(np.int64)), i
        assert np.array_equal(fr[i]["d"].to_numpy(), d) and np.array_equal(fr[i]["t_plus"].to_numpy(), tp) and np.array_equal(fr[i]["rv"].to_numpy().view(np.int64), rv.view(np.int64)), i
    assert (fr["RG-s"]["src"].to_numpy(object)[:252] == "W9").all() and fr["RG-s"]["d_lab"].isna().to_numpy()[:252].all()
    assert (fr["RG-s"]["d_lab"].to_numpy()[252:] == d[:-252]).all()


def check_shift(M) -> None:
    top = np.zeros(300, bool)
    top[[0, 5, 100, 250, 260, 290, 299]] = True
    s, src = M.shift(top)
    ex = np.zeros(300, bool); ex[252:] = top[:-252]
    assert np.array_equal(s, ex) and (src[:252] == -1).all() and np.array_equal(src[252:], np.arange(48)) and s.sum() == top[:48].sum()
    tail = np.zeros(300, bool); tail[290:] = True
    assert not M.shift(tail)[0].any()                            # np.roll перенёс бы хвост в начало
    assert not M.shift(np.ones(252, bool))[0].any() and not M.shift(np.ones(10, bool))[0].any()
    for k, e in ((251, 251), (253, 253)):
        assert M.shift(top, k)[0][:e].sum() == 0 and M.shift(top, k)[0][e:].sum() == top[: 300 - e].sum()
    assert not np.array_equal(M.shift(top, 251)[0], ex) and not np.array_equal(M.shift(top, 253)[0], ex)
