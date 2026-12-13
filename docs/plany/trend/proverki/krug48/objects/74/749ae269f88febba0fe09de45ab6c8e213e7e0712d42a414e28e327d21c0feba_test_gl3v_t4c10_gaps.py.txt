"""Р7-T10: пробелы тестов гибрида C10 — мутанты W2, W3, W6, L1, S1 из VERIFY_C10 (разд. 6), которых не ловили тесты автора.
W2 пул «закрыто + 7 дней»; W3 правило «1 из 3»; W6 итоговая подгонка года на T последнего блока, а не на пуле; L1 HG на офсете ядра K, а не B0; S1 F1 с весами 0,6/0,4.
Мутант — копия модуля с одной заменой строки (те же замены, что в `VERIFY_C10/v10_mut.py`), исполняется как отдельный объект модуля и нигде не регистрируется (`sys.modules` и основное дерево не меняются),
поэтому подмены не утекают в соседние тесты (классы № 43/52/110). Если строка кода изменилась и замена не находится — тест красный, а не молча зелёный. Синтетика; боевых данных, каталогов и реестра не касается."""
from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.t4c10 import feat10 as FE, form10 as F, ser10 as SE, walk10 as WK


def load_mutant(tmp_path: Path, mod, old: str, new: str):
    """Копия модуля `mod` во временном каталоге с заменой ровно одного вхождения `old` -> `new`; возвращает отдельный объект модуля."""
    src = Path(inspect.getsourcefile(mod)).read_text(encoding="utf-8")
    assert src.count(old) == 1, f"мутация не применилась: {old[:60]!r} встречается {src.count(old)} раз"
    p = tmp_path / f"{mod.__name__.rsplit('.', 1)[-1]}_mutant.py"
    mut = src.replace(old, new)
    p.write_text(mut, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"_mutant_{p.stem}", p)
    m = importlib.util.module_from_spec(spec)
    exec(compile(mut, str(p), "exec"), m.__dict__)                          # без кэша байт-кода: два мутанта в одном каталоге в одну секунду не путаются
    assert m is not mod and m.__file__ != mod.__file__
    return m


def synth(h=1, nt=4, seed=5, signal=0.6):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2016-01-04", "2020-12-31")
    n = len(cal)
    parts = []
    for t in range(nt):
        x = rng.normal(size=(n - h, 2))
        off = -8.0 + 0.2 * t + 0.1 * rng.normal(size=n - h)
        y = np.exp(off + signal * x[:, 0]) * rng.gamma(20.0, 1 / 20.0, n - h)
        parts.append(dict(d=cal[: n - h].to_numpy(), tp=cal[h:].to_numpy(), tk=np.full(n - h, t), y=y, off=off, X=x))
    c = {k: np.concatenate([p[k] for p in parts]) for k in ("d", "tp", "tk", "y", "off")} | {"X": np.vstack([p["X"] for p in parts])}
    o = np.lexsort((c["d"], c["tk"]))
    return {k: v[o] for k, v in c.items()}


def walk(mod, s, kind="lin", years=range(2016, 2021), h=1):
    return mod.walk_g(s["d"], s["tp"], s["tk"], s["y"], s["off"], s["X"], h, kind, years)


def year_rows(d, Y):
    return (d >= np.datetime64(f"{Y}-01-01")) & (d < np.datetime64(f"{Y + 1}-01-01"))


# ---------------------------------------------------------------- W2: пул года Y — пары с t⁺ строго раньше 1 января Y

def w2_ok(mod) -> bool:
    """(а) число пар и дат пула в снимке = пары с t⁺ < 1.1.Y; (б) подмена цели у пар с t⁺ ≥ 1.1.Y (в т. ч. первая неделя января) не меняет ряд года Y побитно."""
    s = synth()
    Y = 2018
    eta, sn = walk(mod, s, years=(Y,))
    pool = s["tp"] < np.datetime64(f"{Y}-01-01")
    exact = sn[0]["n_pairs"] == int(pool.sum()) and sn[0]["n_dates"] == len(np.unique(s["d"][pool]))
    t = {k: v.copy() for k, v in s.items()}
    t["y"][~pool] *= 3.0                                                  # цели пар, закрытых в Y и позже, — недоступны переоценке 1 января Y
    new, _ = walk(mod, t, years=(Y,))
    k = year_rows(s["d"], Y)
    return bool(exact and sn[0]["active"] and np.array_equal(eta[k], new[k]) and not np.array_equal(eta[k], s["off"][k]))


def test_w2_pool_is_strictly_before_january_first():
    assert w2_ok(WK)


def test_w2_mutation_pool_plus_week_caught(tmp_path):
    m = load_mutant(tmp_path, WK, 'P = W.closed(tp, np.datetime64(f"{Y}-01-01"))', 'P = W.closed(tp, np.datetime64(f"{Y}-01-08"))')
    assert not w2_ok(m)


# ---------------------------------------------------------------- W3: допуск точки — минимум 2 выигранных блока из 3

def rule_oracle(G: dict, keys: tuple):
    """Независимая запись правила карточки: ≥ 2 блоков с G < 0; из допущенных — наименьшее среднее G; ничья — сильнее сжатие (раньше в `keys`)."""
    ok = [k for k in keys if sum(1 for g in G[k] if g < 0) >= 2]
    return min(ok, key=lambda k: (np.mean(G[k]), keys.index(k))) if ok else 0.0


def w3_state(mod):
    """-> (проход согласован с правилом «2 из 3» на всех снимках, есть год, где единственная точка с 1 выигранным блоком ничего не получает)."""
    s = synth(signal=0.0, seed=4, nt=3)
    _, sn = walk(mod, s)
    keys = F.LAMS
    agrees = all(x["point"] == rule_oracle(x["G"], keys) and (x["point"] == 0.0 or x["won"] >= 2) for x in sn if x["active"])
    teeth = any(x["point"] == 0.0 and any(sum(1 for g in x["G"][k] if g < 0) == 1 for k in keys) for x in sn if x["active"])
    return agrees, teeth


def test_w3_rule_two_of_three_on_noise():
    agrees, teeth = w3_state(WK)
    assert agrees and teeth, "на чистом шуме есть годы, где точка выигрывает один блок из трёх и обязана остаться g ≡ 0"


def test_w3_walk_passes_rule_k_two_to_decide_mean(monkeypatch):
    seen = []
    orig = WK.decide_mean
    monkeypatch.setattr(WK, "decide_mean", lambda G, keys, min_w=2: (seen.append(min_w), orig(G, keys, min_w))[1])
    walk(WK, synth(signal=0.0, seed=4, nt=3), years=(2018,))
    assert seen == [2]


def test_w3_mutation_one_of_three_caught(tmp_path):
    m = load_mutant(tmp_path, WK, 'key, w = decide_mean(snap["G"], keys, W.RSpec().rule_k)', 'key, w = decide_mean(snap["G"], keys, 1)')
    agrees, _ = w3_state(m)
    assert not agrees


# ---------------------------------------------------------------- W6: итоговая подгонка года Y — на всём пуле, а не на T последнего блока

def w6_ok(mod) -> bool:
    """Ряд года Y равен (допуск 1e-9: шум L-BFGS-B/BLAS ≈ 4e-12; различие мутанта на порядки больше) независимой подгонке на всём пуле P (LIN — стандартизация и θ по P; GBM — n деревьев по P) в выбранной точке."""
    s = synth(signal=0.9, seed=11)
    d, tp, tk, y, off, X = (s[k] for k in ("d", "tp", "tk", "y", "off", "X"))
    checked = 0
    for kind, years in (("lin", range(2016, 2021)), ("gbm", (2019,))):
        eta, sn = walk(mod, s, kind=kind, years=years)
        for x in sn:
            if not (x["active"] and x["point"] > 0):
                continue
            P = np.flatnonzero(tp < np.datetime64(f"{x['year']}-01-01"))
            if kind == "lin":
                Z = F.std_apply(X, tk, F.std_fit(X[P], tk[P]))
                exp = off + F.lin_g(Z, F.lin_fit(Z[P], off[P], y[P], F.weights(tk[P]), x["point"]))
            else:
                n = int(x["point"])
                exp = off + F.gbm_g(F.gbm_fit(X[P], y[P], F.weights(tk[P]), off[P], n), X, n)
            te = year_rows(d, x["year"])
            if not np.allclose(eta[te], exp[te], rtol=0, atol=1e-9):
                return False
            checked += 1
    return checked >= 4                                                    # lin: 2017–2020 с точкой, gbm: 2019


def test_w6_final_fit_on_whole_pool():
    assert w6_ok(WK)


def test_w6_mutation_final_fit_on_last_block_train_caught(tmp_path):
    m = load_mutant(tmp_path, WK, "eta[te] = pred(X, tk, off, y, P, (n,))[n][te]", "eta[te] = pred(X, tk, off, y, T, (n,))[n][te]")
    assert not w6_ok(m)


# ---------------------------------------------------------------- L1, S1: опоры и состав F1 в `ser10`

def frame(nt=4, seed=7):
    """Кадр h1: 23 признака INT_COLS, две различающиеся опоры (b0 — база, lk — «ядро» со сдвигом 0,3), цель зависит от r1 и ellL."""
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2016-01-04", "2019-12-30")
    n = len(cal)
    parts = []
    for t in range(nt):
        lat = -8.0 + 0.1 * t + np.cumsum(rng.normal(0, 0.02, n))
        idx = np.arange(n - 1)
        X = rng.normal(size=(len(idx), len(FE.INT_COLS)))
        ly = lat[idx + 1] + 0.5 * X[:, FE.INT_COLS.index("r1")] + 0.3 * X[:, FE.INT_COLS.index("ellL")] + rng.normal(0, 0.2, len(idx))
        parts.append((pd.DataFrame({"date": cal[idx], "ticker": f"T{t}", "tp": cal[idx + 1], "y": np.exp(ly), "b0": lat[idx] + rng.normal(0, 0.05, len(idx)),
                                    "lk": lat[idx] + 0.3 + rng.normal(0, 0.05, len(idx))}), X))
    df = pd.concat([p[0] for p in parts], ignore_index=True)
    X = np.vstack([p[1] for p in parts])
    o = np.lexsort((df["ticker"].to_numpy(), df["date"].to_numpy()))
    df, X = df.iloc[o].reset_index(drop=True), X[o]
    ns = lambda c: df[c].to_numpy("datetime64[ns]")  # noqa: E731
    return dict(h=1, key=df[["date", "ticker", "y", "tp"]].copy(), tk=pd.factorize(df["ticker"], sort=True)[0], d=ns("date"), tp=ns("tp"), y=df["y"].to_numpy(float),
                b0=df["b0"].to_numpy(float), lk=df["lk"].to_numpy(float), X=X, cols=list(FE.INT_COLS), n_in=len(df))


def oracle(fr, off, cols, kind):
    ix = [fr["cols"].index(c) for c in cols]
    return WK.walk_g(fr["d"], fr["tp"], fr["tk"], fr["y"], off, fr["X"][:, ix], 1, kind, range(2017, 2020))[0]


@pytest.fixture(scope="module")
def fr():
    return frame()


@pytest.fixture(scope="module")
def honest(fr):
    return SE.h1_series(fr, want=("F1", "F1l"))[0]


def test_l1_supports_hg_on_b0_int_on_core(fr, honest):
    hg_b0, hg_k = oracle(fr, fr["b0"], FE.HG_COLS, "gbm"), oracle(fr, fr["lk"], FE.HG_COLS, "gbm")
    assert not np.array_equal(hg_b0, hg_k), "кадр без зубов: опоры не различаются"
    assert np.array_equal(honest["HG"], hg_b0)
    assert np.array_equal(honest["INT"], oracle(fr, fr["lk"], FE.INT_COLS, "lin"))
    assert np.array_equal(honest["INTl"], oracle(fr, fr["lk"], FE.ELL, "lin"))


def test_l1_mutation_hg_on_core_caught(tmp_path, fr, honest):
    m = load_mutant(tmp_path, SE, '"HG": ("b0", FE.HG_COLS, "gbm", False),', '"HG": ("k", FE.HG_COLS, "gbm", False),')
    hg = m.h1_series(fr, want=("HG",))[0]["HG"]
    assert not np.array_equal(hg, honest["HG"]) and not np.array_equal(hg, oracle(fr, fr["b0"], FE.HG_COLS, "gbm"))


def test_s1_f1_is_equal_weight_mean_of_logs(honest):
    assert not np.allclose(honest["INT"], honest["HG"]), "ряды слагаемых не различаются"
    assert np.allclose(honest["F1"], 0.5 * (honest["INT"] + honest["HG"]), rtol=0, atol=1e-14)
    assert np.allclose(honest["F1l"], 0.5 * (honest["INTl"] + honest["B0"]), rtol=0, atol=1e-14)


def test_s1_mutation_f1_weights_06_04_caught(tmp_path, fr, honest):
    m = load_mutant(tmp_path, SE, 'ser["F1"] = 0.5 * (ser["INT"] + ser["HG"])', 'ser["F1"] = 0.6 * ser["INT"] + 0.4 * ser["HG"]')
    f1 = m.h1_series(fr, want=("F1",))[0]["F1"]
    assert not np.allclose(f1, 0.5 * (honest["INT"] + honest["HG"]), rtol=0, atol=1e-14)
