"""Самопроверка библиотеки проверяющего (vlib) на синтетике с известным ответом + мутанты самой библиотеки.
Запуск: python3 docs/plany/xgb/proverki/scripts_spec/v_selftest.py  (или v_core.py --selftest). rc 0 — всё прошло."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vlib as V  # noqa: E402

E = math.e
fails: list = []


def ck(cond, msg):
    print(("OK   " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def fr(rows):
    d = pd.DataFrame(rows, columns=["date", "ticker", "rv", "f"])
    d["date"] = pd.to_datetime(d["date"])
    return d


def tp_of(frame, lag_days=1):
    t = frame[["date", "ticker"]].copy()
    t["tp"] = t["date"] + pd.Timedelta(days=lag_days)
    return t


def known_frames():
    """Бумага k: k+2 строк 2019 (потеря e−2 в одной из них, остальные 0) и 3 строки 2020 (потеря 0)."""
    rows = []
    for k in range(17):
        n = k + 2
        for j in range(n):
            rows.append((pd.Timestamp("2019-01-01") + pd.Timedelta(days=j), f"T{k:02d}", 1.0, 1.0 if j < n - 1 else 1.0 / E))
        for j in range(3):
            rows.append((pd.Timestamp("2020-01-01") + pd.Timedelta(days=j), f"T{k:02d}", 1.0, 1.0))
    return fr(rows)


def run(v=V) -> None:
    ck(abs(float(v.qlike(1.0, 1.0 / E)) - (E - 2)) < 1e-15, "QLIKE(rv=1, f=1/e) = e − 2")
    f = known_frames()
    tp = tp_of(f)
    L = v.make_L({"a": [f]}, tp)
    exp_m17_all = (E - 2) / 17 * sum(1.0 / (k + 5) for k in range(17))  # бумага: одна потеря e−2 из (k+2)+3 строк
    ck(abs(v.m17(L, "a", (2019, 2020)) - exp_m17_all) < 1e-12, "М17 = среднее по бумагам от средней потери бумаги (не пул, не среднее годовых)")
    d1 =((E - 2) * 17 / sum(k + 2 for k in range(17)) + 0.0) / 2
    ck(abs(v.d1(L, "a", (2019, 2020)) - d1) < 1e-12 and abs(d1 - exp_m17_all) > 1e-3, "D1 = среднее годовых пулов ≠ М17")
    # зёрна: среднее потерь, а не потеря среднего прогноза
    one = lambda x: fr([(pd.Timestamp("2019-03-01") + pd.Timedelta(days=j), f"T{k:02d}", 1.0, x) for k in range(17) for j in range(2)])  # noqa: E731
    Ls = v.make_L({"a": [one(1.0), one(1.0 / E)]}, tp_of(one(1.0)))
    ck(abs(float(Ls["a"].iloc[0]) - (E - 2) / 2) < 1e-12, "зёрна: среднее ПОТЕРЬ = (e − 2)/2")
    # общие ключи: у второго ряда нет одной строки — она выпадает у обоих; rv ≤ 0 выпадает
    g = f.iloc[1:].copy()
    Lc = v.make_L({"a": [f], "b": [g]}, tp)
    ck(len(Lc) == len(f) - 1, "общие ключи: пересечение рядов")
    # КЛ1: закрытые пары (t⁺ ≤ d), n ≥ 60
    rng = np.random.default_rng(3)
    e = rng.normal(0.0, 0.5, 200)
    base = fr([(pd.Timestamp("2019-01-01") + pd.Timedelta(days=i), "A", float(math.exp(e[i])), 1.0) for i in range(200)])
    cal = v.kl1(base, tp_of(base))
    c = (cal["f"] / base["f"]).to_numpy()
    want = [math.exp(np.var(e[:i], ddof=1) / 2) if i >= 60 else 1.0 for i in range(200)]  # на дне i закрыты пары 0..i−1 (t⁺ = дата + 1 сутки)
    ck(np.allclose(c, want, rtol=0, atol=1e-12), "КЛ1: множитель = exp(s²/2) по закрытым парам, n ≥ 60 иначе 1")
    with_cur = [math.exp(np.var(e[: i + 1], ddof=1) / 2) if i + 1 >= 60 else 1.0 for i in range(200)]
    ck(not np.allclose(c, with_cur, atol=1e-6), "КЛ1: пара самого дня не используется (мутант «с текущим днём» отличим)")
    # Холм
    ck(np.allclose(v.holm([0.01, 0.02, 0.03, 0.04]), [0.04, 0.06, 0.06, 0.06]), "Холм: известный ответ (m = 4)")
    ck(np.allclose(v.holm([0.5, 0.001]), [0.5, 0.002]), "Холм: порядок не важен")
    # DM: a лучше b → DM > 0, p1 малый; обмен ролей — зеркально; сумма D_t = М17_b − М17_a; лаг
    rows_a, rows_b = [], []
    for k in range(17):
        for j in range(120):
            u = 1.0 + 0.3 * math.sin(j + k)
            d = pd.Timestamp("2019-02-01") + pd.Timedelta(days=j)
            rows_a.append((d, f"T{k:02d}", 1.0, 1.0 / (1 + 0.05 * u)))
            rows_b.append((d, f"T{k:02d}", 1.0, 1.0 / (1 + 0.40 * u)))
    Lp = v.make_L({"a": [fr(rows_a)], "b": [fr(rows_b)]}, tp_of(fr(rows_a)))
    r1, r2 = v.dm(Lp, "a", "b", 1), v.dm(Lp, "b", "a", 1)
    ck(r1["dm"] > 0 and r1["p1"] < 0.01 and r1["rel"] < 0, "DM: a лучше → DM > 0, p1 < 0,01, разница % < 0")
    ck(abs(r1["dm"] + r2["dm"]) < 1e-9 and abs(r1["p1"] + r2["p1"] - 1.0) < 1e-12, "DM: обмен ролей зеркален (DM → −DM, p1 → 1 − p1)")
    ck(abs(r1["sum_d"] - (r1["m17_b"] - r1["m17_a"])) < 1e-12, "Σ D_t = М17(b) − М17(a)")
    ck((v.lag_of(2325, 1), v.lag_of(2325, 5), v.lag_of(2325, 22)) == (9, 13, 30), "лаг NW = h − 1 + ⌈4 (T/100)^(2/9)⌉: 9 / 13 / 30 при T = 2325")
    ck(abs(r1["p_rev"] + r1["p1"] - 1.0) < 1e-12 and abs(r1["p2"] - 2 * min(r1["p1"], r1["p_rev"])) < 1e-15, "p обратный = 1 − p1; двусторонний = 2·min")


def main() -> int:
    run(V)
    # мутанты самой библиотеки: каждый обязан уронить хотя бы одну проверку
    import types
    muts = {}
    src = Path(V.__file__).read_text(encoding="utf-8")
    for name, old, new in (("зёрна: среднее прогнозов", "cols[name] = np.mean(np.vstack(ls), axis=0)", "cols[name] = ls[0]"),
                           ("КЛ1 с текущим днём", 'side="right")\n    nn', 'side="right") + 1\n    nn'),
                           ("М17 как пул", "return float(q.mean())", "return float(s[name].mean())"),
                           ("лаг без h − 1", "return h - 1 + math.ceil", "return math.ceil"),
                           ("знак DM", "z = (L[b].to_numpy() - L[a].to_numpy())", "z = (L[a].to_numpy() - L[b].to_numpy())")):
        assert src.count(old) == 1, name
        m = types.ModuleType("vlib_mut")
        m.__dict__["__file__"] = V.__file__
        exec(compile(src.replace(old, new), "vlib_mut", "exec"), m.__dict__)  # noqa: S102
        muts[name] = m
    n0 = len(fails)
    for name, m in muts.items():
        before = len(fails)
        saved = list(fails)
        try:
            run(m)
            caught = len(fails) > before
        except Exception:  # мутант может ломать расчёт исключением — это тоже «поймано»
            caught = True
        del fails[before:]
        fails[:] = saved
        print(("ПОЙМАН  " if caught else "НЕ ПОЙМАН  ") + f"мутант vlib: {name}")
        if not caught:
            fails.append("мутант не пойман: " + name)
    print("ВСЁ ПРОШЛО" if not fails else f"ПРОВАЛЕНО: {len(fails)}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
