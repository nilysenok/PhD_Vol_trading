"""AC-CORE-T, тестировщик: проверки (`chk_*`) модуля `ac_world` по контракту S_AC_SPEC разд. 3–5, 9 и GATES_AC W.G1–W.G3. Тестов здесь нет: функции принимают модуль `w` (боевой или мутант) и
роняют AssertionError; их вызывают `test_s18_ac_world.py` (честный модуль — обязан пройти) и `test_s18_ac_world_mut.py` (мутанты AC-M1…M23 — обязаны упасть). Оракул — независимый (`s18_ac_world_helpers`).
Проверочный набор не генерируется. Ничего не пишется в data/, docs/, реестр, CHECKPOINT."""
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import s18_ac_world_helpers as H

KINDS = ("AM", "AMT", "AMP")
FCOLS = ["Hc", "Hp", "sc", "sp", "su", "c", "c_m", "p", "p_m"]
FORBIDDEN = ("am_walk", "x1_w3_core")
_gen: dict = {}
_seq: dict = {}


def kmax(scen: str) -> int:
    return 60 if scen == "mem" else 100          # проба архитектора: 42 / 64 / 47 / 64 итерации


def gen(w, scen: str = "mem", r: int = 0) -> dict:
    k = (str(w.__file__), scen, r)               # путь, не id: мутанты живут в своих tmp-каталогах, id после сборки мусора повторяется
    if k not in _gen:
        _gen[k] = w.generate(H.c_star(scen), H.z_tune(r, H.NOISE[scen]), kmax=kmax(scen))
    return _gen[k]


def seq(scen: str, n: int):
    if (scen, n) not in _seq:
        _seq[(scen, n)] = H.sequential(H.c_star(scen), H.z_tune(0, H.NOISE[scen]), n)
    return _seq[(scen, n)]


def eqd(a, b) -> bool:
    return np.array_equal(np.asarray(a, "datetime64[ns]").astype("int64"), np.asarray(b, "datetime64[ns]").astype("int64"))


def _on():
    x, gap, w5 = H.window()
    return gap == 1


def chk_fixed(w, scen: str = "mem"):
    """W.G1: F* — побитная неподвижная точка рабочих слоёв над C*; Y = F*·Z; π*, β*, refit* — выход тех же слоёв; Z — тот же массив."""
    g, c, z = gen(w, scen), H.c_star(scen), H.z_tune(0, H.NOISE[scen])
    assert 1 <= g["iters"] <= 400 and len(g["F"]) == H.N and np.isfinite(g["F"]).all() and (g["F"] > 0).all()
    L = H.layers(g["Y"], c)
    assert np.array_equal(L["F"].to_numpy(), g["F"]), "layers(F*·Z, C*).F ≠ F*: %d" % int((L["F"].to_numpy() != g["F"]).sum())
    assert np.array_equal(g["Y"], g["F"] * z) and np.array_equal(g["z"], z)
    assert np.array_equal(g["pi"], L["pi"].to_numpy()) and np.array_equal(g["beta"], L["beta_gap"].to_numpy()) and eqd(g["refit"], L["refit_date"].to_numpy())


def chk_seq(w, scen: str = "mem", n: int = 300):
    """Ж-271 п. 3: прямая генерация «день за днём» = Пикар (побитно) на первых n датах; нет круговой зависимости."""
    f, y = seq(scen, n)
    g = gen(w, scen)
    assert np.array_equal(g["F"][:n], f), "Пикар ≠ последовательная генерация: %d из %d" % (int((g["F"][:n] != f).sum()), n)
    assert np.array_equal(g["Y"][:n], y)


def chk_pit(w, scen: str = "mem", pos=(450,), hows=("x7",)):
    """W.G1 PIT: порча Z пар с t⁺ > D не меняет F*, π*, β* дней d ≤ D побитно (и меняет будущее — проверка не пустая)."""
    ref, c, z = gen(w, scen), H.c_star(scen), H.z_tune(0, H.NOISE[scen])
    x = H.window()[0]
    d, tp = x["d"].to_numpy(), x["t_plus"].to_numpy()
    rng = np.random.default_rng(1)
    for p in pos:
        m, fut = d <= d[p], tp > d[p]
        for how in hows:
            z2 = z.copy()
            z2[fut] = z2[fut] * 7.0 if how == "x7" else rng.permutation(z2[fut])
            g = w.generate(c, z2, kmax=100)
            for k in ("F", "pi", "beta"):
                assert np.array_equal(g[k][m], ref[k][m]), "PIT нарушен (%s, D=%s): %s" % (how, d[p], k)
            assert not np.array_equal(g["F"][~m], ref["F"][~m]), "порча будущего ничего не изменила — проверка пустая"


def chk_level0(w):
    """L⁰ (уровень Б): слои над cfg8 по тем же Y (не архивные x1.pi / w5g.beta); PIT: порча Y пар t⁺ > D не меняет π⁰, β⁰ дней ≤ D."""
    g, (x, gap, _) = gen(w), H.window()
    cfg8 = x["C"].to_numpy(float)
    L = H.layers(g["Y"], cfg8)
    lv = w.level0(g["Y"])
    bg = np.where((gap == 1) & ~np.isnat(L["refit_date"].to_numpy()), L["beta_gap"].to_numpy(), 0.0)
    assert np.array_equal(lv.pi, L["pi"].to_numpy()) and np.array_equal(lv.bg, bg) and np.array_equal(lv.lnb, np.log(x["M"].to_numpy(float))) and (lv.has == 1).all()
    assert not np.array_equal(lv.pi, x["pi"].to_numpy(float)), "тест не различает L⁰ и архивные π"
    d, tp = x["d"].to_numpy(), x["t_plus"].to_numpy()
    m, y2 = d <= d[900], g["Y"].copy()
    y2[tp > d[900]] *= 7.0
    lv2 = w.level0(y2)
    assert np.array_equal(lv2.pi[m], lv.pi[m]) and np.array_equal(lv2.bg[m], lv.bg[m]), "L⁰ видит будущие Y (закрыто + 1)"
    assert not np.array_equal(lv2.pi[~m], lv.pi[~m])


def chk_frozen(w):
    """Уровень А: π*, β*·g генератора заморожены; F_A(C) = exp((1 − π*)ln B + π* ln C + β*g) для любого C (не пересчёт слоёв по Y)."""
    g, (x, gap, _) = gen(w), H.window()
    lv = w.level_frozen(g)
    bg = np.where((gap == 1) & ~np.isnat(np.asarray(g["refit"])), g["beta"], 0.0)
    lnb = np.log(x["M"].to_numpy(float))
    assert np.array_equal(lv.pi, g["pi"]) and np.array_equal(lv.bg, bg) and np.array_equal(lv.lnb, lnb) and (lv.has == 1).all()
    c = H.c_star("mem")
    assert np.max(np.abs(w.f_a(g, c) / g["F"] - 1.0)) <= 1e-12
    c2 = c * np.exp(np.random.default_rng(3).normal(0.0, 0.2, H.N))           # C ≠ C*: замороженные π*, β* не должны пересчитываться
    want = np.exp((1.0 - g["pi"]) * lnb + g["pi"] * np.log(c2) + bg)
    assert np.max(np.abs(w.f_a(g, c2) / want - 1.0)) <= 1e-12
    assert np.max(np.abs(H.layers(g["Y"], c2)["F"].to_numpy() / want - 1.0)) > 1e-6, "тест не различает заморозку и пересчёт слоёв"


def _parts(c, ctx):
    from models_v2.s18 import r_walk as RW
    return [(a, b, dict(C=c[a:b], n_train=0, active=False, theta=np.zeros(6), w=(np.nan,) * 3, G=np.full((3, 3), np.nan), lam=np.nan, c=np.nan, m=np.nan)) for a, b in RW.month_bounds(ctx)]


def chk_nest(w, scen: str = "mem"):
    """W.G2: при C = C* уровень Б (`r_walk.assemble`) = F* побитно; уровень А ≤ 1e-12; ctx.lnf0 Б = ln L⁰.F ≤ 1e-12; ctx.lnf0 А = ln F_A(cfg8); null: L⁰.F ≡ F*."""
    from models_v2.s18 import r_walk as RW
    g, c, x = gen(w, scen), H.c_star(scen), H.window()[0]
    cfg8 = x["C"].to_numpy(float)
    cb, ca = w.ctx("AM", "B", g), w.ctx("AM", "A", g)
    assert np.array_equal(RW.assemble("rck", cb, _parts(c, cb))["F"].to_numpy(), g["F"])
    assert np.max(np.abs(w.f_a(g, c) / g["F"] - 1.0)) <= 1e-12
    L0 = H.layers(g["Y"], cfg8)
    assert np.max(np.abs(np.exp(cb.lnf0) / L0["F"].to_numpy() - 1.0)) <= 1e-12 and np.array_equal(cb.lv.pi, L0["pi"].to_numpy())
    assert np.max(np.abs(np.exp(ca.lnf0) / w.f_a(g, cfg8) - 1.0)) <= 1e-12 and np.array_equal(ca.lv.pi, g["pi"])
    if scen == "null":
        assert np.array_equal(L0["F"].to_numpy(), g["F"]), "null: L⁰.F ≠ F*"


def chk_e0(w, scen: str = "mem"):
    """AC-M16: оракул AM идёт через ту же рекурсию — e(F_or,AM) = 0 тождественно (точно, не ≤ допуска)."""
    g, c = gen(w, scen), H.c_star(scen)
    f_or = H.layers(g["Y"], c)["F"].to_numpy()
    assert w.e_of(g["F"], f_or) == 0.0
    assert w.e_of(g["F"], g["F"] * 1.01) > 0.0         # не вырожденная мера


def chk_ctx(w, kind: str = "AMT"):
    """W.G3: rv ctx = Y повтора (AC-M23/M21); метки NaN; признаки — только свой файл `AM/feat_<kind>.parquet` побитно (№ 184)."""
    g = gen(w)
    for lev in ("A", "B"):
        c = w.ctx(kind, lev, g)
        assert np.array_equal(c.rv, g["Y"]) and np.array_equal(c.x["rv"].to_numpy(float), g["Y"]), "ctx.rv ≠ Y повтора"
        assert np.isnan(c.D.labc).all() and np.isnan(c.D.labp).all()
    f = pd.read_parquet(H.ROOT / ("data/regen/harj_struct/AM/feat_%s.parquet" % kind.lower()), columns=FCOLS)
    q = lambda k: f[k].to_numpy(float)[f.index.get_indexer(pd.DatetimeIndex(c.x["d"]))]
    want = dict(Hc=q("Hc"), Hp=q("Hp"), sc=q("sc"), sp=q("sp"), su=q("su"), zc=np.log(q("c") / q("c_m")), zp=np.log(q("p") / q("p_m")))
    assert all(np.array_equal(getattr(c.D, k), v) for k, v in want.items())


def chk_kinds_differ(w):
    g = gen(w)
    ds = {k: w.ctx(k, "B", g).D for k in KINDS}
    for a, b in (("AM", "AMT"), ("AM", "AMP"), ("AMT", "AMP")):
        assert not all(np.array_equal(getattr(ds[a], k), getattr(ds[b], k)) for k in ("Hc", "Hp", "sc", "sp", "su", "zc", "zp")), (a, b)


def chk_bomb(w, mp):
    """AC-M9/M18: ctx не вызывает `am_walk.ctx` (реальная RV t⁺ в синтетике); подмена-бомба на `am_walk` и `x1_w3_core.load`."""
    import types
    boom = types.ModuleType("bomb")
    def _b(*a, **k):
        raise AssertionError("вызван запрещённый вход (реальная RV t⁺)")
    boom.ctx = boom.load = _b
    pkg = sys.modules["models_v2.s18"]
    for n in ("am_walk",):
        mp.setitem(sys.modules, "models_v2.s18." + n, boom)
        mp.setattr(pkg, n, boom, raising=False)
    w.ctx("AM", "B", gen(w))


def chk_scan(w):
    """AC-M9: исходник не импортирует am_walk / x1_w3_core и не берёт `cm_layers.inputs`; сторож `amd_guard` — первой строкой входа (после torch)."""
    t = ast.parse(Path(w.__file__).read_text(encoding="utf-8"))
    names = {a.name.split(".")[-1] for n in ast.walk(t) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names} | {n.module.split(".")[-1] for n in ast.walk(t) if isinstance(n, ast.ImportFrom) and n.module}
    attrs = {n.attr for n in ast.walk(t) if isinstance(n, ast.Attribute)}
    assert not (names & set(FORBIDDEN)) and "inputs" not in attrs, (names & set(FORBIDDEN), "inputs" in attrs)
    body = [s for s in t.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant)) and not (isinstance(s, ast.ImportFrom) and s.module == "__future__")]
    assert isinstance(body[0], ast.Import) and body[0].names[0].name == "torch", "первым не torch"
    assert isinstance(body[1], ast.ImportFrom) and body[1].names[0].name == "amd_guard" and body[1].names[0].asname == "G"
    assert isinstance(body[2], ast.Expr) and ast.unparse(body[2].value) == "G.install()", "сторож не второй строкой входа"
