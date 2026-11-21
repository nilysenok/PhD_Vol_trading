"""Тестировщик DX (Ж-304): синтетика с известным ответом для `dre_dx_feat` / `dre_dx_tab` и мутанты (копии модулей вне дерева).
Оракулы — на numpy/pandas в самом тесте, без кода под тестом. Мутанты: каталог `DXT_MUT_DIR` (по умолчанию scratchpad/dxt)."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import dre_dx_feat as FE
from models_v2.s18 import dre_dx_tab as TB

ROOT = Path(__file__).resolve().parents[1]
MUT = Path(os.environ.get("DXT_MUT_DIR", "/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/dxt"))


def mutant(name: str, tag: str, old: str, new: str):
    src = (ROOT / "models_v2/s18" / (name + ".py")).read_text(encoding="utf-8")
    assert src.count(old) == 1, (name, tag, src.count(old))
    MUT.mkdir(parents=True, exist_ok=True)
    p = MUT / ("%s__%s.py" % (name, tag))
    p.write_text(src.replace(old, new), encoding="utf-8")
    spec = importlib.util.spec_from_file_location("dxt_%s_%s" % (name, tag), p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def ql(rv, F):
    r = rv / F
    return r - np.log(r) - 1.0


def mk(n=900, seed=1):
    """Даты: d_i = дата выпуска, t⁺_i = следующий торговый (tp[i-1] = d[i])."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-01-02", periods=n + 1)
    F0 = np.exp(rng.normal(0, 0.3, n))
    a, b = rng.normal(0, 0.1, n), rng.normal(0, 0.1, n)
    z0 = rng.random(n) < 0.2
    a[z0] = 0.0
    b[z0] = 0.0                       # как в реальном ряду: DRr неактивна ровно там, где неактивна DRe (c1 «один неактивен» нет)
    rv = F0 * np.exp(rng.normal(0, 0.5, n))
    x = rng.normal(size=n)
    x[[660, 700, 760]] = [9.0, -9.0, 8.0]
    return dict(d=days[:-1].values.astype("datetime64[ns]"), tp=days[1:].values.astype("datetime64[ns]"), rv=rv, F0=F0, Fe=F0 * np.exp(a), Fr=F0 * np.exp(b), x=x)


def mkctx(A):
    return TB.ctx(ql(A["rv"], A["F0"]), ql(A["rv"], A["Fe"]), ql(A["rv"], A["Fr"]), A["rv"], A["F0"], A["Fe"], A["Fr"], A["tp"])


def contrib(A, m, which="e"):
    L0, L = ql(A["rv"], A["F0"]), ql(A["rv"], A["Fe" if which == "e" else "Fr"])
    return 100.0 * float(np.sum((L - L0)[m])) / (len(L0) * float(L0.mean()))


# ---------- известный ответ: T1, T2, T3 ----------
def test_t1_groups_by_sign_of_a_known_answer():
    A = mk()
    c, t = mkctx(A), TB.t1(mkctx(A))
    a = np.log(A["Fe"] / A["F0"])
    for name, m in (("повышение (a>0)", a > 0), ("снижение (a<0)", a < 0), ("неактивно (a=0)", a == 0), ("все", np.ones(len(a), bool))):
        r = t[(t["period"] == "all") & (t["group"] == name)].iloc[0]
        assert r["n"] == m.sum()
        assert r["contrib_dre"] == pytest.approx(contrib(A, m), abs=1e-12)
        assert r["contrib_drr"] == pytest.approx(contrib(A, m, "r"), abs=1e-12)
        assert r["share_d_pos"] == pytest.approx(float((ql(A["rv"], A["F0"])[m] > ql(A["rv"], A["Fe"])[m]).mean()), abs=1e-12)
    assert c["n"] == len(a) and (a == 0).sum() > 0 and (a > 0).sum() > 0 and (a < 0).sum() > 0


def test_t1_contrib_formula_and_sum_equals_delta_pct():
    A = mkctx(mk())
    t = TB.t1(A)
    g = t[(t["period"] == "all") & (t["group"] != "все")]
    L0, Le = A["L0"], A["Le"]
    delta = 100.0 * (Le.mean() - L0.mean()) / L0.mean()
    assert g["contrib_dre"].sum() == pytest.approx(delta, abs=1e-10) and A["dpct"] == pytest.approx(delta, abs=1e-12)
    yrs = t[(t["period"] != "all") & (t["group"] == "все")]
    assert yrs["contrib_dre"].sum() == pytest.approx(delta, abs=1e-10)
    assert max(TB.identity(A, dict(t1=t, t2=TB.t2(A), t3=TB.t3(A), t4=TB.t4(A, FE.features(mk())["lab"]))).values()) < 1e-10


def test_t2_quintiles_of_abs_a_among_active_known_answer():
    A = mk()
    t = TB.t2(mkctx(A))
    a = np.log(A["Fe"] / A["F0"])
    act = a != 0
    pa = 100.0 * np.abs(np.exp(a) - 1.0)
    ed = np.quantile(pa[act], [0.2, 0.4, 0.6, 0.8])
    q = np.searchsorted(ed, pa, side="left") + 1
    tot = 0
    for k in range(1, 6):
        for nm, s in (("повышение (a>0)", a > 0), ("снижение (a<0)", a < 0)):
            m = act & (q == k) & s
            r = t[(t["quintile"] == k) & (t["direction"] == nm)].iloc[0]
            assert r["n"] == m.sum() and r["contrib_dre"] == pytest.approx(contrib(A, m), abs=1e-12)
            tot += r["contrib_dre"]
    n5 = [int((act & (q == k)).sum()) for k in range(1, 6)]
    assert max(n5) - min(n5) <= 2 and sum(n5) == act.sum()           # квинтили — по ~1/5 активных дат
    assert tot == pytest.approx(contrib(A, act), abs=1e-10)


def test_t3_four_cells_known_answer_and_sum():
    A = mk()
    t = TB.t3(mkctx(A))
    a = np.log(A["Fe"] / A["F0"])
    hi = A["rv"] > A["F0"]
    tot = 0.0
    for dn, s in (("повышение (a>0)", a > 0), ("снижение (a<0)", a < 0)):
        for on, o in (("RV выше W9", hi), ("RV ниже W9", ~hi)):
            m = s & o
            r = t[(t["direction"] == dn) & (t["outcome"] == on)].iloc[0]
            assert len(t) == 4 and r["n"] == m.sum() and r["contrib_dre"] == pytest.approx(contrib(A, m), abs=1e-12)
            tot += r["contrib_dre"]
    assert tot == pytest.approx(contrib(A, a != 0), abs=1e-10)


def test_t3_refuses_when_rv_equals_w9():
    A = mk()
    A["rv"][5] = A["F0"][5]
    with pytest.raises(SystemExit):
        TB.t3(mkctx(A))


# ---------- известный ответ: признаки T4 ----------
def oracle(A):
    n, d, rv = len(A["rv"]), A["d"], A["rv"]
    F0, Fe, Fr = A["F0"], A["Fe"], A["Fr"]
    a, b = np.log(Fe / F0), np.log(Fr / F0)
    sa, sb = np.sign(Fe - F0), np.sign(Fr - F0)
    dd = ql(rv, F0) - ql(rv, Fe)
    L, out = FE.LABELS, {k: [] for k in ("a", "b", "c1", "c2", "e", "f", "g", "h", "d")}

    def ter(v, hist, pre, short):
        if len(hist) < 60:
            return short
        q1, q2 = np.quantile(hist, [1 / 3, 2 / 3])
        return pre + ("низ" if v <= q1 else ("сред" if v <= q2 else "верх"))
    for i in range(n):
        out["a"].append(L["a"][0] if sa[i] > 0 else (L["a"][1] if sa[i] < 0 else L["a"][2]))
        h = [abs(a[j]) for j in range(i) if sa[j] != 0]
        out["b"].append(L["b"][3] if sa[i] == 0 else ter(abs(a[i]), h, "|a| ", L["b"][4]))
        out["c1"].append(L["c1"][4] if sa[i] == 0 == sb[i] else (L["c1"][3] if 0 in (sa[i], sb[i]) else (L["c1"][2] if sa[i] != sb[i] else L["c1"][0 if sa[i] > 0 else 1])))
        h = [abs(a[j] - b[j]) for j in range(i) if sa[j] != 0 or sb[j] != 0]
        out["c2"].append(L["c2"][3] if sa[i] == 0 == sb[i] else ter(abs(a[i] - b[i]), h, "|a−b| ", L["c2"][4]))
        if i == 0:
            out["e"].append(L["e"][2]), out["f"].append(L["f"][4])
        else:
            out["e"].append(L["e"][0] if F0[i] > rv[i - 1] else L["e"][1])      # RV сессии d = RV пары i−1 (t⁺ = d)
            out["f"].append(ter(rv[i - 1], rv[: i - 1], "RV_d ", L["f"][3]))   # пороги по t⁺ < d
        s = dd[i - 20:i].sum() if i >= 20 else None                              # пары t⁺ ≤ d: индексы < i
        out["g"].append(L["g"][3] if s is None else (L["g"][0] if s > 0 else (L["g"][1] if s < 0 else L["g"][2])))
        out["h"].append(L["h"][2] if i == 0 else (L["h"][0] if (d[i] - d[i - 1]) / np.timedelta64(1, "D") > 1 else L["h"][1]))
    z = np.full(n, np.nan)
    ym = d.astype("datetime64[M]")
    for s in [0] + [i for i in range(1, n) if ym[i] != ym[i - 1]]:
        e = next((j for j in range(s + 1, n) if ym[j] != ym[s]), n)
        if s >= 630:
            xs = A["x"][:s]                                                      # закрытые пары t⁺ ≤ D: индексы < s
            z[s:e] = np.clip((A["x"][s:e] - xs.mean()) / xs.std(ddof=1), -4, 4)
    out["d"] = [L["d"][2] if np.isnan(v) else (L["d"][0] if abs(v) >= 2 else L["d"][1]) for v in z]
    return {k: np.array(v, object) for k, v in out.items()}, z


def test_features_equal_independent_oracle():
    A = mk()
    lab, z = oracle(A)
    r = FE.features(A)
    for f in lab:
        assert (r["lab"][f] == lab[f]).all(), f
    assert np.allclose(r["z"], z, equal_nan=True, atol=1e-12) and np.nanmax(np.abs(r["z"])) == 4.0   # обрезка ±4 достигнута
    assert set(FE.FEATURES) == {"a", "b", "c1", "c2", "d", "e", "f", "g", "h"}
    assert {"|z̃|≥2", "|z̃|<2"} <= set(lab["d"]) and {"|a| низ", "|a| сред", "|a| верх"} <= set(lab["b"]) and "после разрыва" in set(lab["h"])


def test_t4_covers_every_date_and_sums_to_delta():
    A = mk()
    c, lab = mkctx(A), FE.features(A)["lab"]
    t = TB.t4(c, lab)
    for f in FE.FEATURES:
        g = t[t["feature"] == f]
        assert g["n"].sum() == len(A["rv"]) and g["contrib_dre"].sum() == pytest.approx(c["dpct"], abs=1e-10)
        for _, r in g.iterrows():
            m = lab[f] == r["value"]
            assert r["contrib_dre"] == pytest.approx(contrib(A, m), abs=1e-12) and r["contrib_drr"] == pytest.approx(contrib(A, m, "r"), abs=1e-12)


# ---------- PIT признаков ----------
def corrupt(A, K, s=1.0):
    B = {k: np.array(v) for k, v in A.items()}
    B["rv"][K:] = A["rv"][K:] * (np.linspace(0.2, 6, len(A["rv"]) - K) if s == 1.0 else s)
    for k, f in (("F0", 2.0), ("Fe", 3.0), ("Fr", 5.0)):
        B[k][K + 1:] = A[k][K + 1:] * f
    B["x"][K + 1:] = A["x"][K + 1:] * 10 + 7
    return B


def pit_diff(feat_mod, A, cuts=(120, 200, 300, 450, 640, 700, 760, 800), scales=(1.0, 40.0, 0.02)):
    base = feat_mod.features(A)["lab"]
    bad = set()
    for K in cuts:
        for s in scales:
            cor = feat_mod.features(corrupt(A, K, s))["lab"]
            for f in feat_mod.FEATURES:
                if not (base[f][:K + 1] == cor[f][:K + 1]).all():
                    bad.add(f)
    return bad


def test_pit_honest_features_ignore_future():
    assert pit_diff(FE, mk()) == set()


@pytest.mark.parametrize("tag,old,new,feat", [
    ("b_all", "h = va[:i]", "h = va", "b"),
    ("c2_all", "h = vab[:i]", "h = vab", "c2"),
    ("f_all", "rv[: int(kk[i])]", "rv", "f"),
    ("g_open_pair", 'closed = np.searchsorted(tp, d, side="right")', 'closed = np.searchsorted(tp, d, side="right") + 1', "g"),
    ("z_all", 'P = np.arange(int(np.searchsorted(tp, d[a], side="right")))', "P = np.arange(n)", "d"),
    ("e_target", "rvd[i] = rv[k]", "rvd[i] = rv[i]", "e"),
])
def test_pit_mutant_caught(tag, old, new, feat):
    m = mutant("dre_dx_feat", tag, old, new)
    assert feat in pit_diff(m, mk())


@pytest.mark.parametrize("tag,old,new,feat", [
    ("b_own", "h = va[:i]", "h = va[:i + 1]", "b"),
    ("f_day_d", "rv[: int(kk[i])]", "rv[: int(kk[i]) + 1]", "f"),
    ("g_win21", "dd[c - WIN:c]", "dd[c - WIN - 1:c]", "g"),
])
def test_known_answer_mutant_caught(tag, old, new, feat):
    A = mk()
    lab, _ = oracle(A)
    m = mutant("dre_dx_feat", tag, old, new)
    assert not (m.features(A)["lab"][feat] == lab[feat]).all()


# ---------- знак вклада, честная половина T5 ----------
def test_sign_of_contribution_mutant_caught():
    A = mk()
    m = mutant("dre_dx_tab", "sign", 'L = c["Le"] if which == "e" else c["Lr"]\n    return 100.0 * float(np.sum((L - c["L0"])[m]))', 'L = c["Le"] if which == "e" else c["Lr"]\n    return 100.0 * float(np.sum((c["L0"] - L)[m]))')
    c = mkctx(A)
    t = m.t1(c)
    g = t[(t["period"] == "all") & (t["group"] == "все")].iloc[0]
    assert g["contrib_dre"] != pytest.approx(contrib(A, np.ones(len(A["rv"]), bool)), abs=1e-6)
    assert max(m.identity(c, dict(t1=t, t2=m.t2(c), t3=m.t3(c), t4=m.t4(c, FE.features(A)["lab"]))).values()) > 1e-6


def craft():
    """До 2022: a>0 помогает, a<0 вредит слабо; с 2022: a>0 вредит сильно, a<0 помогает. Полная история: отключается «повышение»; до 2022: «снижение»."""
    days = pd.bdate_range("2021-11-30", periods=100)
    tp, n = days[1:].values.astype("datetime64[ns]"), 99
    late = tp >= np.datetime64("2022-01-01")
    up = np.arange(n) % 2 == 0
    F0, Fe, rv = np.ones(n), np.where(up, 1.2, 0.8), np.empty(n)
    rv[up & ~late], rv[up & late], rv[~up & ~late], rv[~up & late] = 1.2, 0.5, 1.05, 0.8
    return dict(d=days[:-1].values.astype("datetime64[ns]"), tp=tp, rv=rv, F0=F0, Fe=Fe, Fr=F0.copy(), x=np.zeros(n)), late, up


def test_t5_honest_half_selects_groups_only_before_2022():
    A, late, up = craft()
    lab = FE.features(A)["lab"]
    c = mkctx(A)
    r = TB.t5(c, lab).set_index("feature").loc["a"]
    gu, gd = "повышение (a>0)", "снижение (a<0)"
    assert contrib(A, up) > 0 > contrib(A, ~up)                    # вся история: вредит «повышение»
    assert contrib(A, up & ~late) < 0 < contrib(A, ~up & ~late)    # до 2022: вредит «снижение»
    assert r["disabled_all"] == gu and r["disabled_half"] == gd
    assert r["oos_dDelta_off_to_w9"] == pytest.approx(-contrib(A, ~up & late), abs=1e-12)    # выключены группы, выбранные до 2022, эффект на 2022+
    assert r["delta_pct_off_to_w9"] == pytest.approx(c["dpct"] - contrib(A, up), abs=1e-12)


def test_t5_honest_half_mutant_selection_on_whole_sample_caught():
    A, late, up = craft()
    lab = FE.features(A)["lab"]
    m = mutant("dre_dx_tab", "half_all", 'half = [v for v, m in gs if pp(c, m & ~c["late"]) > 0]', "half = [v for v, m in gs if pp(c, m) > 0]")
    r = m.t5(mkctx(A), lab).set_index("feature").loc["a"]
    assert r["disabled_half"] != "снижение (a<0)"
