"""T1: проверки разработчика (GATES_C1_DEV): реестр, scope, вложения, известные ответы, сдвиг входа, Шепли.
python3 -m models_v2.gl3v.t1.check [--reg] [--scope] [--nest] [--known] [--shift] [--shapley]"""
from __future__ import annotations

import sys
from datetime import datetime

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, evalq, reestr, wf
from models_v2.gl3v.t1 import engine, feat, fit, runner

DOCS = engine.ROOT / "docs/otchety/gl3v/T1/C1"


def reg() -> bool:
    """Каждый ряд в data/regen/gl3v/T1 имеет строку reg (id,h) не позже времени записи файла; дублей нет."""
    rows = [r for r in reestr.read() if r["kind"] == "reg" and r["team"] == "T1"]
    keys = [(r["id"], r["h"]) for r in rows]
    ok = len(keys) == len(set(keys))
    for f in sorted(engine.OUT.glob("T1-C1-*_h*.parquet")):
        id_, h = f.stem.rsplit("_h", 1)
        r = [x for x in rows if x["id"] == id_ and x["h"] == h]
        t = datetime.fromisoformat(r[0]["time"]).timestamp() if r else None
        good = bool(r) and t <= f.stat().st_mtime + 1
        ok &= good
        if not good:
            print("НЕТ регистрации до расчёта:", f.name)
    print(f"reg: рядов T1 {len(keys)}, дублей нет={len(keys) == len(set(keys))}", "ok" if ok else "FAIL")
    return ok


def scope() -> bool:
    ok = True
    for f in sorted(engine.OUT.glob("T1-C1-*_h*.parquet")):
        if f.name.startswith("T1-C1-K0F"):
            continue  # ворота: scope full (режим diss), единственное исключение
        d = pd.read_parquet(f)
        ok &= bool(d["date"].max() <= pd.Timestamp("2021-12-31") and d["t_plus"].max() <= pd.Timestamp("2021-12-31"))
    data.assert_scope(engine.panel("dev"), "dev")
    src = "".join(p.read_text() for p in engine.Path(__file__).parent.glob("*.py") if p.name != "check.py")
    ok &= ("walkforward_" + "2022") not in src
    print("scope: dev-ряды без дат и t⁺ ≥ 2022; K0F — единственный full", "ok" if ok else "FAIL")
    return ok


def _eq(a, b) -> bool:
    return bool(np.array_equal(a, b))


def nest() -> bool:
    """М-19: нейтральное значение параметра ступени воспроизводит предыдущую ступень побайтно."""
    p, h = engine.panel("dev"), 5
    k0 = engine.forecast({}, h)["f"].to_numpy()
    r = {"К4 окно 50 лет = расширяющееся": _eq(engine.forecast({"window": 50}, h)["f"].to_numpy(), k0),
         "К6 блок k0 явно = К0": _eq(engine.forecast({"jump": "k0"}, h)["f"].to_numpy(), k0)}
    X, ok = feat.build(p, {})
    pr = data.pairs(p, h)
    tr = pr.index[pr["date"].dt.year < 2019]
    tk = p["ticker"].to_numpy()
    y = np.log(pr.loc[tr, "y"].to_numpy() + 1e-10)
    pool = fit.predict(fit.fit(X[tr], y, tk[tr], "pool"), X, tk)
    r["К5c при γ=0 = пул"] = _eq(fit.predict(fit.fit(X[tr], y, tk[tr], "eb", gamma_scale=0.0), X, tk), pool)
    orig = fit.eb_gamma
    fit.eb_gamma = lambda pt: (lambda ts, B, g: (ts, B, np.ones_like(g)))(*orig(pt))
    try:
        eb1 = fit.predict(fit.fit(X[tr], y, tk[tr], "eb"), X, tk)
    finally:
        fit.eb_gamma = orig
    r["К5c при γ=1 = К5b"] = bool(np.allclose(eb1, fit.predict(fit.fit(X[tr], y, tk[tr], "tick"), X, tk), rtol=0, atol=1e-9))
    fr = engine.base_forecast({}, h)
    r["К3 при пустом пуле: F=1 (К0 при s²=0)"] = _eq(engine.apply_k3(fr, None)["f"].to_numpy(), np.exp(fr["lnf"].to_numpy()))
    for k, v in r.items():
        print(f"  nest {k}: {v}")
    print("nest:", "ok" if all(r.values()) else "FAIL")
    return all(r.values())


def known() -> bool:
    """Известный ответ: QLIKE, МНК, F = exp(s²/2) на логнормальной синтетике, Duan минимизирует QLIKE, подстановки RV=0."""
    rng = np.random.default_rng(1)
    n, s = 20000, 0.8
    X = rng.normal(size=(n, 3))
    e = rng.normal(0, s, n)
    y = X @ np.array([0.5, -0.3, 0.2]) + 1.0 + e
    c, ic = fit.ols(X, y)
    r = {"QLIKE(2;1) = 1 − ln2": abs(float(evalq.qlike(2.0, 1.0)) - (1 - np.log(2))) < 1e-12,
         "МНК восстанавливает коэффициенты": bool(np.allclose(c, [0.5, -0.3, 0.2], atol=0.02) and abs(ic - 1.0) < 0.02)}
    d =pd.to_datetime("2016-01-01") + pd.to_timedelta(np.arange(1500) % 1400, unit="D")
    fr = pd.DataFrame({"date": d, "ticker": "A", "tp": d + pd.Timedelta(days=1), "y": np.exp(e[:1500]), "lnf": 0.0})
    fr = fr[fr["date"].dt.year >= 2016]
    F = engine.apply_k3(fr, "c")
    f_c = float(F[F["date"].dt.year == 2018]["F"].iloc[0])
    r["К3c: F ≈ exp(s²/2) на синтетике"] = abs(f_c / np.exp(s * s / 2) - 1) < 0.05
    ee = e[:4000]
    grid = np.linspace(0.8, 3, 441)
    ql = [float(evalq.qlike(np.exp(ee), np.exp(0) * g).mean()) for g in grid]
    r["Duan: mean(exp e) минимизирует QLIKE (сетка)"] = abs(grid[int(np.argmin(ql))] - float(np.exp(ee).mean())) < 0.01
    mut = engine.apply_k3(fr.assign(y=fr["y"].where(fr["date"].dt.year < 2018, 100.0)), "c")
    r["PIT К3: будущие цели не меняют F года Y"] = _eq(mut[mut["date"].dt.year == 2018]["F"], F[F["date"].dt.year == 2018]["F"])
    r["М-12: подстановок RV=0 на dev = 0"] = feat.rv_pos(engine.panel("dev"))[1] == 0
    for k, v in r.items():
        print(f"  known {k}: {v}")
    print("known:", "ok" if all(r.values()) else "FAIL")
    return all(r.values())


def shift() -> pd.DataFrame:
    """Д1 для входов К0/К1/C-К1a: корреляция ln входа с ln RV_{t+h} при сдвигах −2…+1; блок, если вход в t свежее RV_t."""
    p = engine.panel("dev")
    rows = []
    for name, tm in (("K0 (d−1)", "dm1"), ("K1 (d0)", "d0"), ("C-K1a (лидер)", "lead"), ("C-K1b (t−2)", "lag2")):
        f = np.log(feat.rv_block(p, tm)[0].clip(lower=1e-10))
        g = pd.DataFrame({"t": p["ticker"], "f": f})
        for h in (1, 5, 22):
            yy = np.log(p.groupby("ticker")["rv"].shift(-h).clip(lower=1e-10))
            c = {s: float(pd.concat([g.groupby("t")["f"].shift(-s), yy], axis=1).corr().iloc[0, 1]) for s in (-2, -1, 0, 1)}
            c0 = float(pd.concat([np.log(p["rv"].clip(lower=1e-10)), yy], axis=1).corr().iloc[0, 1])
            rows.append({"series": name, "h": h, **{f"s={s:+d}": v for s, v in c.items()}, "corr_RV_t": c0,
                         "blocked": bool(c[0] - c0 > 0.01)})
    return pd.DataFrame(rows)


def shapley_ok() -> bool:
    t = pd.read_csv(DOCS / "phaseC_shapley.csv")
    g = t.groupby("h").agg(s=("shapley", "sum"), f=("final_vs_K0", "first"), m=("cells", "first"), n=("stage", "count"))
    ok = bool(((g["s"] - g["f"]).abs() < 1e-9).all() and (g["m"] == 2 ** g["n"]).all())
    print("shapley: Σ вкладов = изм FINAL, ячеек 2^m", "ok" if ok else "FAIL")
    return ok


def main(a: list) -> int:
    res = []
    if "--reg" in a: res.append(reg())
    if "--scope" in a: res.append(scope())
    if "--nest" in a: res.append(nest())
    if "--known" in a: res.append(known())
    if "--shapley" in a: res.append(shapley_ok())
    if "--shift" in a:
        t = shift()
        t.to_csv(DOCS / "controls_shift_d1.csv", index=False)
        print(t.round(4).to_string())
        h1 = t[t["h"] == 1].set_index("series")["blocked"]  # решение по h=1 (вход с утечкой на сутки сильнее всего виден на h=1)
        res.append(bool(h1["C-K1a (лидер)"] and not h1[["K0 (d−1)", "K1 (d0)", "C-K1b (t−2)"]].any()))
        print("shift: утечка заблокирована, K1 пропущен", "ok" if res[-1] else "FAIL")
    return 0 if all(res) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
