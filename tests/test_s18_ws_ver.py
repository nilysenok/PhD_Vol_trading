"""W8-S, проверки тестировщика (тесты пишет не автор): закрепление уровня mean_T A = 1 (Ж-284), `models_v2/s18/ws_{model,walk,syn,chk}.py`.
Здесь — проверки `a_*` на честном коде (+ `test_honest_*`); мутанты — `test_s18_ws_mut.py`: каждый — копия модуля в tmp_path с одной подменой текста, проверка обязана упасть.
Только синтетика: реальные календарь, F⁰ (S-RCK) и состояние K; RV_syn = F⁰·e^ε. На реальной RV потерь нет.
SEEDS этого файла (объявлены до запуска): 66500 нуль, 66501 перераспределение, 66502 смещение, 66503 PIT, 66510…66514 допуск на tmp_path. Не 53000…56999.
Поле `rv` склада используется как есть только для сверки d, t⁺, rv ≡ rck в `run` (без QLIKE)."""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from models_v2.s16 import x1_ya_walk as YA
from models_v2.s18 import r_loss as RL
from models_v2.s18 import r_walk as RW
from models_v2.s18 import w1_guard as GU
from models_v2.s18 import wk_data as WKD
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import wk_walk as WK
from models_v2.s18 import wq_model as QM
from models_v2.s18 import wq_walk as QW
from models_v2.s18 import ws_chk as CH
from models_v2.s18 import ws_model as SM
from models_v2.s18 import ws_syn as SS
from models_v2.s18 import ws_walk as SW

ROOT = WKD.ROOT
SD = ROOT / "models_v2/s18"
DOC = ROOT / "docs/otchety/harj_struct/W8/S"
SEEDS = dict(null=66500, red=66501, bias=66502, pit=66503)
KEY = dict(ws1n="main", ws1c="main", ws2n="main", ws1ne="shift")
SRC = {n: (SD / (n + ".py")).read_text(encoding="utf-8") for n in ("ws_model", "ws_walk", "ws_syn", "ws_chk")}
_C: dict = {}


def mutate(tmp_path: Path, name: str, repl) -> object:
    """Копия модуля в tmp_path с точечными подменами текста (каждая обязана найтись ровно один раз) — мутант; боевое дерево не правится."""
    src = SRC[name]
    for old, new in repl:
        assert src.count(old) == 1, "подмена %r найдена %d раз" % (old[:60], src.count(old))
        src = src.replace(old, new)
    p = tmp_path / (name + "_mut.py")
    p.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name + "_mut", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def D() -> dict:
    if "D" not in _C:
        _C["D"] = WK.load(st=WKD.load(WKD.OUT))
    return _C["D"]


def world(kind: str) -> dict:
    if kind not in _C:
        gen = dict(null=KS.null, red=SS.redist, bias=SS.bias)[kind]
        _C[kind] = KS.with_rv(D(), gen(D(), SEEDS[kind]))
    return _C[kind]


def walk(mod, var: str, kind: str, pool=None):
    """Боевой walk; на честном модуле — с кэшем."""
    if mod is SW and pool is None:
        k = ("walk", var, kind)
        if k not in _C:
            _C[k] = SW.walk(world(kind), var)
        return _C[k]
    return mod.walk(world(kind), var, pool) if pool else mod.walk(world(kind), var)


def lnA_of(parts, n: int) -> np.ndarray:
    out = np.zeros(n)
    for a, b, r in parts:
        if r["lnA"] is not None:
            out[a:b] = r["lnA"]
    return out


def months(d: dict, key: str) -> list:
    """Независимая сборка месяцев: T (пул без маски), R (без маски), z̃ по T (ddof 1, ±4), sd_T(z̃²)."""
    if ("mo", key) not in _C:
        x, mask, Z, mo = d["x"], d["masks"][key], d["Z"][key], []
        pos = YA.month_starts(x["d"])
        for a, b in zip(pos, pos[1:] + [len(x)]):
            P = np.asarray(RL.pool_of("CK", None, x, a), int)
            if len(P) < RW.MIN_POOL:
                continue
            T, R = P[~mask[P]], np.arange(a, b)
            R = R[~mask[R]]
            mu, sd = Z[T].mean(0), Z[T].std(0, ddof=1)
            zt, zr = (np.clip((Z[i] - mu) / sd, -4, 4) for i in (T, R))
            mo.append(dict(a=a, T=T, R=R, zt=zt, zr=zr, sq=(zt ** 2).std(0, ddof=1)))
        _C[("mo", key)] = mo
    return _C[("mo", key)]


def own_X(m: dict) -> tuple:
    one = lambda n: np.ones((n, 1))  # noqa: E731
    return (np.hstack([one(len(m["zt"])), m["zt"], m["zt"] ** 2 / m["sq"]]), np.hstack([one(len(m["zr"])), m["zr"], m["zr"] ** 2 / m["sq"]]))


def own_final(m: dict, th: np.ndarray) -> tuple:
    """Независимая конечная функция: clip(h_R; min_T h, max_T h) − ln mean_T e^h."""
    XT, XR = own_X(m)
    h, hr = XT @ th, XR @ th
    c = h.max()
    mT = c + np.log(np.mean(np.exp(h - c)))
    return np.clip(hr, h.min(), h.max()) - mT, mT, np.clip(h, h.min(), h.max()) - mT


def own_obj(b, X1, U, lam) -> float:
    h = X1 @ b
    c = h.max()
    l = h - (c + np.log(np.mean(np.exp(h - c))))  # noqa: E741
    return float(np.mean(U * np.exp(-l) + l) + lam @ (b * b))


def a_final(S) -> None:
    """Известный ответ конечной функции (S — модуль ws_model): уровень (б), обрезка, инвариантность, не (а), не взвешенное, порядок."""
    hT = np.array([0.0, np.log(3.0)])
    lA, m, nc = S.final(hT, hT)
    assert np.allclose(lA, [-np.log(2), np.log(1.5)], atol=1e-14) and abs(m - np.log(2)) < 1e-14 and nc == 0, "m_T = ln mean e^h"
    lA, _, nc = S.final(hT, np.array([-1.0, 5.0]))
    assert np.allclose(lA, [-np.log(2), np.log(3.0) - np.log(2)], atol=1e-14) and nc == 2, "обрезка по [min_T, max_T]"
    assert S.prop(hT) == (0.0, 0) or (abs(S.prop(hT)[0]) < 1e-15 and S.prop(hT)[1] == 0), "prop"
    rng = np.random.default_rng(66510)
    h, hr = rng.normal(0, 0.5, 300), rng.normal(0, 0.7, 40)
    la, m0, _ = S.final(h, hr)
    assert np.allclose(S.final(h + 3.3, hr + 3.3)[0], la, atol=1e-12), "сдвиг уровня h сокращается"
    assert np.allclose(S.final(h[::-1].copy(), hr)[0], la, atol=1e-12), "m_T не зависит от порядка (нет весов по индексу)"
    lT, _, nT = S.final(h, h)
    assert abs(np.mean(np.exp(lT)) - 1.0) <= 1e-12 and nT == 0, "mean_T A = 1 после обрезки"
    assert np.mean(lT) < -1e-4, "mean_T ln A = −J_T < 0 (это (б), не (а))"
    assert abs(S.prop(h)[0]) <= 1e-12 and S.prop(h)[1] == 0


def a_level(SWm, kinds=("red",), vs=("ws1n", "ws1c", "ws2n", "ws1ne")) -> None:
    """Каждый активный месяц, по независимой пересборке: ln A_R, k = −m_T, mean_T A = 1, свойство в `_prop_bad`; 75 месяцев с 2020-08-03."""
    for kind in kinds:
        Ds = world(kind)
        for v in vs:
            parts = walk(SWm, v, kind)
            act, mo = [t for t in parts if t[2]["active"]], months(Ds, KEY[v])
            assert len(act) == len(mo) == 75 and str(pd.Timestamp(Ds["d"][act[0][0]]).date()) == "2020-08-03", "активные месяцы"
            for (a, b, r), m in zip(act, mo):
                assert a == m["a"]
                lnR, mT, hc = own_final(m, r["p"][:7])
                assert abs(np.mean(np.exp(hc)) - 1.0) <= 1e-12, "%s %d: mean_T A ≠ 1 (независимо)" % (v, a)
                assert len(lnR) == 0 or np.abs(r["lnA"][m["R"] - a] - lnR).max() <= 1e-9, "%s: ln A ≠ независимой пересборке" % v
                assert abs(r["k"] + mT) <= 1e-9, "k = −m_T"
            assert not SWm._prop_bad(Ds, parts), "%s: свойство уровня в `_prop_bad`" % v


def a_nest(SWm) -> None:
    """S1n, S2n, S1ne: θ̂ и sha (T, XT, XR) = W6-Q1, Q2, Q1e побитно; ln A отличается постоянной месяца; пустой пул → S-RCK побитно; нетавтологично."""
    n = len(D()["F0"])
    for kind in ("red", "bias"):
        for v, q in (("ws1n", "wq1"), ("ws2n", "wq2"), ("ws1ne", "wq1e")):
            ps, pq = walk(SWm, v, kind), world_q(q, kind)
            assert all(rs["p"].tobytes() == rq["p"].tobytes() and rs["sha"] == rq["sha"] for (_, _, rs), (_, _, rq) in zip(ps, pq)), "%s ≠ %s побитно (%s)" % (v, q, kind)
            for (a, b, rs), (_, _, rq) in zip(ps, pq):
                if rs["active"]:
                    ok = rs["lnA"] != 0
                    assert not ok.any() or np.ptp(rs["lnA"][ok] - rq["lnA"][ok]) <= 1e-12, "%s: не постоянная месяца" % v
    d = np.abs(lnA_of(walk(SWm, "ws1n", "bias"), n) - lnA_of(world_q("wq1", "bias"), n)).max()
    assert d > 1e-3, "нормировка слепа: S1n ≈ W6-Q1 на мире смещения (%.2e)" % d
    Dn = world("null")
    for v in ("ws1n", "ws1c", "ws2n", "ws1ne"):
        df = SWm.assemble(Dn, v, SWm.walk(Dn, v, lambda a: np.array([], int)))
        assert df["F"].to_numpy().tobytes() == Dn["F0"][: len(df)].tobytes(), "%s: пустой пул → F ≠ F⁰ побитно" % v
        assert not df["active"].any()


def world_q(q: str, kind: str):
    if ("q", q, kind) not in _C:
        _C[("q", q, kind)] = QW.walk(world(kind), q)
    return _C[("q", q, kind)]


def a_q2(SWm) -> None:
    """Лемма Q2: ε → ε + c меняет только b₀ на c; на всём пути ws2n прогноз и наклоны не зависят от уровня RV."""
    rng = np.random.default_rng(66511)
    X = np.hstack([np.ones((300, 1)), rng.standard_normal((300, 6))])
    e, lam = rng.standard_normal(300), QM.lam_vec(QM.LAM_L, QM.LAM_Q, 7)
    b0, b1 = QM.fit_ln(X, e, lam), QM.fit_ln(X, e + 0.7, lam)
    assert np.abs(b1 - b0 - 0.7 * np.eye(7)[0]).max() <= 1e-12, "лемма: b(ε + c) = b(ε) + c·e₀"
    Ds, c = world("red"), 0.7
    D2 = KS.with_rv(Ds, Ds["rv"] * np.exp(c))
    p1, p2 = walk(SWm, "ws2n", "red"), SWm.walk(D2, "ws2n")
    n = len(Ds["F0"])
    assert np.abs(lnA_of(p1, n) - lnA_of(p2, n)).max() <= 1e-10, "ws2n: ln A зависит от уровня RV"
    for (_, _, r1), (_, _, r2) in zip(p1, p2):
        if r1["active"]:
            assert np.abs(r1["p"][1:7] - r2["p"][1:7]).max() <= 1e-10 and abs(r2["p"][0] - r1["p"][0] - c) <= 1e-10, "ws2n: наклоны / b₀"


def a_objc(S) -> None:
    """Цель S1c (S — ws_model): значение = независимая формула, градиент (численный по независимой цели), гессиан (по аналитическому градиенту); tie → старт 0."""
    rng = np.random.default_rng(66512)
    X1, U = rng.standard_normal((250, 6)), np.exp(rng.normal(-0.1, 0.5, 250))
    lam, I = np.r_[[0.25] * 3, [0.5] * 3], np.eye(6) * 1e-6
    for _ in range(3):
        b = rng.normal(0, 0.4, 6)
        f, g, H = S.obj_c(b, X1, U, lam)
        assert abs(f - own_obj(b, X1, U, lam)) <= 1e-10, "значение цели"
        gn = np.array([(own_obj(b + I[j], X1, U, lam) - own_obj(b - I[j], X1, U, lam)) / 2e-6 for j in range(6)])
        Hn = np.array([(S.obj_c(b + I[j], X1, U, lam)[1] - S.obj_c(b - I[j], X1, U, lam)[1]) / 2e-6 for j in range(6)])
        assert np.abs(gn - g).max() <= 1e-6 and np.abs(Hn - H).max() <= 1e-5, "градиент / гессиан"
    b0, info = S.fit_c(X1, U, lam, starts=(np.zeros(6), np.zeros(6)))
    assert info["start"] == 0 and info["grad"] <= 1e-10, "равенство целей → старт 0, KKT"
    assert abs(SM.TOL_G - 1e-10) < 1e-20 and S.TOL_G <= 1e-10


def a_s1c(SWm) -> None:
    """S1c на боевом проходе: fit_c получает λ [0,25×3; 0,5×3] и ровно два фиксированных старта (наклоны W6-Q1 месяца, 0); решение = независимый минимум; p0 = 0."""
    Ds, rec = world("red"), []
    orig = SWm.SM.fit_c
    SWm.SM.fit_c = lambda X1, U, lam1, starts: (rec.append((np.array(lam1), [np.array(s) for s in starts])), orig(X1, U, lam1, starts))[1]
    try:
        parts = SWm.walk(Ds, "ws1c")
    finally:
        SWm.SM.fit_c = orig
    act, q1 = [t for t in parts if t[2]["active"]], [t for t in world_q("wq1", "red") if t[2]["active"]]
    assert len(rec) == len(act) == 75 and len(q1) == 75
    for (lam1, st), (a, b, r), (_, _, rq), m in zip(rec, act, q1, months(Ds, "main")):
        assert np.array_equal(lam1, np.r_[[0.25] * 3, [0.5] * 3]), "λ ≠ 0,25 / 0,5"
        assert len(st) == 2 and np.array_equal(st[0], rq["p"][1:7]) and np.array_equal(st[1], np.zeros(6)), "старты не из фиксированного списка"
        X1, U = own_X(m)[0][:, 1:], Ds["rv"][m["T"]] / Ds["F0"][m["T"]]
        beta = r["p"][1:7]
        with np.errstate(all="ignore"):
            best = min((minimize(own_obj, s, args=(X1, U, lam1), method="BFGS", options=dict(gtol=1e-10)) for s in st), key=lambda o: o.fun)
        assert r["p"][0] == 0.0 and own_obj(beta, X1, U, lam1) <= best.fun + 1e-9 and np.abs(beta - best.x).max() <= 1e-4, "решение S1c ≠ независимый минимум"


def a_pit(SWm) -> None:
    """Порча будущего (RV t⁺ > d*, F⁰ и z строк d > d*) не меняет ln A ≤ d* побитно (d* = начало месяца и середина); порча пары пула меняет; «закрыто + 1» отказан."""
    Ds, rng = world("pit") if "pit" in _C else _mk_pit(), np.random.default_rng(66513)
    n, pos = len(Ds["F0"]), YA.month_starts(Ds["x"]["d"])
    base = {v: lnA_of(SWm.walk(Ds, v), n) for v in ("ws1n", "ws2n", "ws1c")}
    for i in (pos[40 + 2], pos[40 + 20] + 7, pos[90]):
        ds = Ds["d"][i]
        C = dict(Ds, rv=Ds["rv"].copy(), F0=Ds["F0"].copy(), Z={k: z.copy() for k, z in Ds["Z"].items()})
        ft, fd = Ds["tp"] > ds, Ds["d"] > ds
        C["rv"][ft] *= np.exp(rng.normal(0, 1.5, ft.sum()))
        C["F0"][fd] *= np.exp(rng.normal(0, 1.0, fd.sum()))
        for z in C["Z"].values():
            z[fd] += rng.normal(0, 2.0, z[fd].shape)
        for v in base if i == pos[40 + 20] + 7 else ("ws1n", "ws2n"):
            assert lnA_of(SWm.walk(C, v), n)[: i + 1].tobytes() == base[v][: i + 1].tobytes(), "%s: порча после d* меняет прогноз ≤ d* (i=%d)" % (v, i)
        a = max(p for p in pos if p <= i)
        P = RL.pool_of("CK", None, Ds["x"], a)
        C2 = dict(Ds, rv=Ds["rv"].copy())
        C2["rv"][int(P[np.argmax(Ds["tp"][P])])] *= 50.0
        for v in ("ws1n", "ws2n"):
            assert lnA_of(SWm.walk(C2, v), n)[a: a + 1].tobytes() != base[v][a: a + 1].tobytes(), "%s: порча пары пула не меняет прогноз" % v
    plus = lambda a: np.append(RL.pool_of("CK", None, Ds["x"], a), a)  # noqa: E731
    for v in ("ws1n", "ws1c", "ws2n"):
        with pytest.raises(SystemExit):
            SWm.walk(Ds, v, plus)


def _mk_pit() -> dict:
    _C["pit"] = KS.with_rv(D(), SS.redist(D(), SEEDS["pit"]))
    return _C["pit"]


def a_shift(SWm, d=None) -> None:
    """Источник S1ne ровно позиция − 252 сессии без переноса; маска 22 / 1 строка; другое состояние, чем у S1n; z = shift."""
    d = d or D()
    lag = np.searchsorted(d["sdates"], d["d"]) - d["src"]
    assert (d["src"] >= 0).all() and (d["src"] < d["pos"]).all() and (d["src"] == d["pos"] - 252).all() and (lag == 252).all() and WK.SHIFT == 252, "сдвиг ровно 252, без переноса"
    assert int(d["masks"]["shift"].sum()) == 22 and int(d["masks"]["main"].sum()) == 1, "маски K1e / K1a"
    v, n = SWm.VARS["ws1ne"], SWm.VARS["ws1n"]
    assert v["z"] == "shift" and v["fit"] == n["fit"] and v["shape"] == n["shape"] and SWm.ZKEY == {"main": "wk1a", "shift": "wk1e"}
    Ds = world("red")
    assert all(a.get("sha") != b.get("sha") for (_, _, a), (_, _, b) in zip(walk(SWm, "ws1ne", "red"), walk(SWm, "ws1n", "red")) if a["active"]), "S1ne на том же состоянии, что S1n"
    for var, nm in (("ws1ne", 22), ("ws1n", 1)):
        df = SWm.assemble(Ds, var, walk(SWm, var, "red"))
        assert int(df["masked"].sum()) == nm and (df["F"][df["masked"]].to_numpy() == Ds["F0"][df["masked"].to_numpy()]).all(), "%s: маска / F=F⁰" % var
    assert sum(r["active"] for _, _, r in walk(SWm, "ws1n", "red")) == 75


def a_run_order(SWm, mp, tmp: Path) -> None:
    """Выход не пишется и склад не читается до регистрации (require первым)."""
    seen, out = [], tmp / "o_order"
    mp.setattr(SWm, "OUT", out)
    mp.setattr(SWm.REG, "require", lambda *a, **k: (_ for _ in ()).throw(SystemExit("нет в реестре")))
    mp.setattr(WK, "load", lambda **k: (seen.append(1), (_ for _ in ()).throw(AssertionError("склад прочитан до регистрации")))[1])
    with pytest.raises(SystemExit):
        SWm.run("ws1n")
    assert not seen and not out.exists(), "до регистрации выход / склад"


def a_run_write(SWm, mp, tmp: Path) -> None:
    """Зарегистрированный синтетический прогон пишет ряд; повторная запись отказана, содержимое не тронуто."""
    out, Ds = tmp / "o_write", world("red")
    mp.setattr(SWm, "OUT", out)
    mp.setattr(SWm.REG, "require", lambda *a, **k: None)
    mp.setattr(WK, "load", lambda **k: Ds)
    df = SWm.run("ws1n")
    f = out / "W8-S1n.parquet"
    assert f.exists() and len(df) == len(pd.read_parquet(f)) and np.isfinite(df["F"]).all()
    f.write_bytes(b"ISHODNOE")
    with pytest.raises(SystemExit):
        SWm.run("ws1n")
    assert f.read_bytes() == b"ISHODNOE", "повторная запись перезаписала выход"


def bad_final(hT, hR):
    m = SM.lme(hT)
    return np.clip(hR, float(np.quantile(hT, 0.02)), float(np.quantile(hT, 0.98))) - m, m, 0


def a_run_gate(SWm, mp, tmp: Path) -> None:
    """При нарушенном свойстве (обрезка внутри T) запись отказана, файла нет."""
    out = tmp / "o_gate"
    mp.setattr(SWm, "OUT", out)
    mp.setattr(SWm.REG, "require", lambda *a, **k: None)
    mp.setattr(WK, "load", lambda **k: world("red"))
    mp.setattr(SWm.SM, "final", bad_final)
    with pytest.raises(SystemExit):
        SWm.run("ws1n")
    assert not (out / "W8-S1n.parquet").exists()


def _tree_sha() -> dict:
    fs = [REG_CKPT(), REG_TRIALS()] + sorted(p for p in DOC.glob("*") if p.is_file())
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in fs if p.exists()}


def REG_CKPT():
    return SW.REG.CKPT


def REG_TRIALS():
    return SW.REG.TRIALS


def a_check_readonly(SWm, mp, tmp: Path) -> None:
    """`--check` (до регистрации) только читает: OUT не создан, документы и реестр те же; код 0; при нарушенном свойстве — отказ."""
    out, h0 = tmp / "o_check", _tree_sha()
    mp.setattr(SWm, "OUT", out)
    assert SWm.main(["--check"]) == 0 and not out.exists() and _tree_sha() == h0, "--check пишет / не проходит"
    mp.setattr(SWm.SM, "final", bad_final)
    assert SWm.main(["--check"]) == 1, "--check не видит нарушение свойства"


def a_admit(CHm, tmp: Path) -> None:
    """Замок до первого расчёта, остаётся после сбоя; повтор и существующий результат — отказ до расчёта; провал условия → admitted False; успех → True."""
    calls, cfg, so, ss, sp = [], dict(null=tuple(range(66510, 66515))), CHm._pre, CHm.snapshot, CHm.syn
    CHm._pre, CHm.snapshot = (lambda: (calls.append(1), (_ for _ in ()).throw(SystemExit("сбой")))[1]), (lambda: {})
    try:
        out, lock = tmp / "A.json", tmp / "A.lock"
        with pytest.raises(SystemExit):
            CHm.admit(cfg, out, lock)
        rec = json.loads(lock.read_text(encoding="utf-8")) if lock.exists() else {}
        assert lock.exists() and not out.exists() and len(calls) == 1 and rec.get("seeds") == {"null": [66510, 66514]} and rec.get("sha256"), "замок не до расчёта / не оставлен"
        with pytest.raises(SystemExit):
            CHm.admit(cfg, out, lock)
        assert len(calls) == 1, "повтор запустил расчёт"
        out2, lock2 = tmp / "B.json", tmp / "B.lock"
        out2.write_text("исходное", encoding="utf-8")
        with pytest.raises(SystemExit):
            CHm.admit(cfg, out2, lock2)
        assert out2.read_text(encoding="utf-8") == "исходное" and not lock2.exists() and len(calls) == 1, "результат переписан"
        CHm._pre = lambda: {}
        for n, (bad, want, rc) in enumerate((([], True, 0), (["A-B8 S1n: 0,6 % > 0,50 %"], False, 1))):
            CHm.syn = lambda c, b=bad: (b, {})
            o3, l3 = tmp / ("C%d.json" % n), tmp / ("C%d.lock" % n)
            assert CHm.admit(cfg, o3, l3) == rc and json.loads(o3.read_text(encoding="utf-8"))["admitted"] is want and l3.exists(), "admitted ≠ %s" % want
    finally:
        CHm._pre, CHm.snapshot, CHm.syn = so, ss, sp


def _cfg(src: str) -> dict:
    node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "CFG")
    return eval(compile(ast.Expression(node.value), "CFG", "eval"), {"__builtins__": {"dict": dict, "tuple": tuple, "range": range}}), node


def a_seeds(srcs: dict) -> None:
    """Seeds допуска 53000…53999 — только в CFG["admit"] (ровно как в SEEDS.md); нигде больше нет чисел 53000…56999; CFG["smoke"] и PRE_* ≥ 61700."""
    cfg, node = _cfg(srcs["ws_chk"])
    assert cfg["admit"] == dict(null=tuple(range(53000, 53050)), red=tuple(range(53100, 53120)), bias=tuple(range(53200, 53210))), "seeds допуска ≠ SEEDS.md"
    pos = lambda n: (n.lineno, n.col_offset)  # noqa: E731
    allowed = {pos(n) for n in ast.walk(next(v for k, v in zip(node.value.keys, node.value.values) if getattr(k, "value", "") == "admit")) if hasattr(n, "lineno")}
    for name, s in srcs.items():
        for n in ast.walk(ast.parse(s)):
            if isinstance(n, ast.Constant) and isinstance(n.value, int) and 52000 <= n.value <= 56999 and not (name == "ws_chk" and pos(n) in allowed):
                raise AssertionError("%s:%d число %d в диапазоне допуска вне CFG[admit]" % (name, n.lineno, n.value))
    assert all(not (52000 <= s <= 56999) for k in cfg["smoke"].values() for s in k), "smoke в диапазоне допуска"


def a_writers(srcs: dict) -> None:
    """Запись на диск — только `ws_walk.run` и `ws_chk.admit` (--check, --pre, --smoke, ws_model, ws_syn не пишут)."""
    names, allow = {"write_text", "write_bytes", "to_parquet", "to_csv", "mkdir", "unlink", "touch", "open"}, {"ws_walk": {"run"}, "ws_chk": {"admit"}}
    for name, s in srcs.items():
        for fn in [n for n in ast.walk(ast.parse(s)) if isinstance(n, ast.FunctionDef)]:
            hit = {c.func.attr if isinstance(c.func, ast.Attribute) else getattr(c.func, "id", "") for c in ast.walk(fn) if isinstance(c, ast.Call)} & names
            assert not hit or fn.name in allow.get(name, set()), "%s.%s пишет на диск: %s" % (name, fn.name, hit)


def a_isolation(srcs: dict) -> None:
    """ws_model — только numpy и scipy; ни один ws_* не импортирует модули других команд (wt_, wu_, wv_); `team_scan("S")` пуст."""
    imp = lambda s: {a.name for n in ast.walk(ast.parse(s)) if isinstance(n, ast.Import) for a in n.names} | {(n.module or "") + "." + a.name for n in ast.walk(ast.parse(s)) if isinstance(n, ast.ImportFrom) for a in n.names}  # noqa: E731
    assert {m.split(".")[0] for m in imp(srcs["ws_model"])} <= {"numpy", "scipy", "__future__"}, imp(srcs["ws_model"])
    for name, s in srcs.items():
        assert not [m for m in imp(s) if any(m.split(".")[-1].startswith(p) for p in ("wt_", "wu_", "wv_"))], name
    assert not GU.team_scan("S")


def a_consts(SWm=SW, S=SM) -> None:
    assert QM.LAM_L == 0.25 and QM.LAM_Q == 0.5 and RW.MIN_POOL == 630 and S.TOL_G == 1e-10 and SWm.TOL_PROP == 1e-12 and SWm.NP == 8
    assert {k: (v["id"], v["z"], v["fit"], v["shape"]) for k, v in SWm.VARS.items()} == dict(ws1n=("W8-S1n", "main", "point", "keep"), ws1c=("W8-S1c", "main", "point", "refit"),
                                                                                                ws2n=("W8-S2n", "main", "ln", "keep"), ws1ne=("W8-S1ne", "shift", "point", "keep"))
    reg = json.loads((DOC / "REG.json").read_text(encoding="utf-8"))["rows"]
    assert [(r["id"], r["role"]) for r in reg] == [("W8-S1n", "main"), ("W8-S1c", "abl"), ("W8-S2n", "var"), ("W8-S1ne", "ctrl")] and len(reg) <= 4


@pytest.mark.parametrize("fn", [a_level, a_nest, a_q2, a_s1c, a_pit, a_shift], ids=lambda f: f.__name__)
def test_honest_walk(fn):
    fn(SW)


def test_honest_final_objc():
    a_final(SM)
    a_objc(SM)


@pytest.mark.parametrize("fn", [a_run_order, a_run_write, a_run_gate], ids=lambda f: f.__name__)
def test_honest_run(monkeypatch, tmp_path, fn):
    fn(SW, monkeypatch, tmp_path)


def test_honest_level_more_worlds():
    a_level(SW, kinds=("null", "bias"), vs=("ws1n", "ws2n"))


def test_honest_check_readonly(monkeypatch, tmp_path):
    a_check_readonly(SW, monkeypatch, tmp_path)


def test_honest_admit(tmp_path):
    a_admit(CH, tmp_path)


def test_honest_static():
    a_seeds(SRC)
    a_writers(SRC)
    a_isolation(SRC)
    a_consts()
    assert all(not (52000 <= s <= 56999) for s in (SS.PRE_NULL, SS.PRE_RED, SS.PRE_PIT, SS.PRE_BIAS)) and min(SS.PRE_NULL, SS.PRE_RED, SS.PRE_PIT, SS.PRE_BIAS) >= 61700


def test_real_admit_refused_and_unchanged():
    if not CH.ADMIT.exists():
        pytest.skip("ADMIT.json нет")
    h = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (CH.ADMIT, CH.LOCK)]
    with pytest.raises(SystemExit):
        CH.admit(CH.CFG["admit"], CH.ADMIT, CH.LOCK)
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in (CH.ADMIT, CH.LOCK)] == h
