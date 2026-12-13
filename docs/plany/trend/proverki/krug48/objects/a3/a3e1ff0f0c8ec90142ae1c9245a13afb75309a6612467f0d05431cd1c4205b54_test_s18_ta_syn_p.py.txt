"""TA-SYN, тестировщик: предикаты проверки (возвращают список замечаний; пусто = всё верно) и построитель мутантов в памяти (копия исходника с точечной заменой,
число вхождений проверяется — устаревший мутант падает сам). Честные тесты требуют пустой список на коде автора; мутационные — непустой на мутанте. Ничего не пишет на диск (№ 145)."""
import ast
import inspect
import json
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import test_s18_ta_syn_h as H

SYN, ROWS, CHK = (H.ROOT / "models_v2/s18" / n for n in ("ta_syn.py", "ta_syn_rows.py", "ta_syn_chk.py"))
SERIES = ("TA1", "TA", "TAC", "TAX", "TAP")


def mutant(path, repl, name):
    """Модуль-копия path с заменами (old, new, число вхождений); исполняется в памяти; PROCS = 1."""
    src = Path(path).read_text(encoding="utf-8")
    for old, new, cnt in repl:
        assert src.count(old) == cnt, "мутант устарел: %r встречается %d раз, ожидалось %d" % (old[:50], src.count(old), cnt)
        src = src.replace(old, new)
    m = types.ModuleType(name)
    m.__file__, m.__src__ = str(path), src
    exec(compile(src, str(path), "exec"), m.__dict__)
    if hasattr(m, "PROCS"):
        m.PROCS = 1
    return m


def src_of(m):
    return getattr(m, "__src__", None) or Path(m.__file__).read_text(encoding="utf-8")


def boom(*a, **k):
    raise RuntimeError("вызвана запрещённая функция")


def bad_truth(S):
    """Y.G4 / TA-M17: истина = эталон; e(F*) = 0, e ≥ 0 и известный ответ; F с α* = F* побитно; g_1, g_C = эталон; «нулевой»: g_1 = 0 точно; e(F) ≥ 0 у всех рядов."""
    out, X = [], S.inp()
    M, C = S.experts(X, 4)
    Z = H.noise(0)
    Y, Fs = S.truth(Z, M, C, X, "TA")
    out += [] if np.allclose(Fs, H.truth_own(Z, M, C, X, "TA")[1], rtol=1e-11, atol=0) else ["истина ≠ эталону"]
    r = float(np.exp(0.1))
    out += [] if (S.e_of(Fs, Fs) == 0.0 and abs(S.e_of(np.array([r]), np.array([1.0])) - (r - 0.1 - 1.0)) < 1e-14) else ["e(F*) ≠ 0 или e ≠ r − ln r − 1"]
    out += [] if np.array_equal(S.fixed_F(Y, M, C, X, "TA"), Fs) else ["F с α* на Y ≠ F* побитно"]
    gd = S.gaps((4, 0))
    g1, gc = gd["g1"], gd["gC"]
    own = H.gaps_own(4, 0, X)
    out += [] if (np.isclose(g1, own[0], rtol=1e-9, atol=0) and np.isclose(gc, own[1], rtol=1e-9, atol=0) and own[0] > 0) else ["разрыв g ≠ эталону при α*"]
    z, o = S.one(("zero", 4, 0)), S.one(("speed", 4, 0))
    out += [] if z["g1"] == 0.0 and z["e_star"] == 0.0 else ["«нулевой»: g_1 ≠ 0 или e(F*) ≠ 0"]
    out += [] if min(o["e"].values()) >= -1e-12 else ["e(F) < 0"]
    return out


def bad_z(S):
    """Z = iv_syn.noise(default_rng(SeedSequence([20261114, 269, r])), 2198, 'cal'), один вызов на повтор, одни Z для всех сценариев и k."""
    from models_v2.s18 import iv_syn as IS
    out, rec, orig = [], [], IS.noise
    with pytest.MonkeyPatch.context() as m:
        m.setattr(IS, "noise", lambda rng, n, kind="cal": (rec.append((json.dumps(rng.bit_generator.state), n, kind)), orig(rng, n, kind))[1])
        S.noise_of(3)
        S.one(("speed", 1, 1))
        S.one(("zero", 4, 1))
    want = lambda r: (json.dumps(np.random.default_rng(np.random.SeedSequence([20261114, 269, r])).bit_generator.state), 2198, "cal")   # noqa: E731
    out += [] if rec == [want(3), want(1), want(1)] else ["Z не из iv_syn.noise с SeedSequence([20261114, 269, r]) или не один вызов на повтор"]
    return out


def bad_boevoj(S):
    """№ 182 в: повтор идёт через `ta_core.series` для пяти видов; на вход потерь — Y = F*·Z и эксперты M̃, C̃."""
    rec, T = [], S.T
    orig = T.series
    with pytest.MonkeyPatch.context() as m:
        m.setattr(T, "series", lambda kind, rv, M=None, C=None, inp=None: (rec.append((kind, np.array(rv), np.array(M), np.array(C))), orig(kind, rv, M, C, inp))[1])
        S.one(("speed", 4, 0))
    X = H.inp()
    Mt, Ct = H.tilde(X, 4)
    Yo = H.truth_own(H.noise(0), Mt, Ct, X, "TA")[0]
    if [c[0] for c in rec] != list(SERIES):
        return ["повтор не вызывает ta_core.series для пяти видов: %s" % [c[0] for c in rec]]
    return [] if all(np.allclose(c[1], Yo, rtol=1e-11, atol=0) and np.allclose(c[2], Mt) and np.allclose(c[3], Ct) for c in rec) else ["на вход рекурсии идёт не Y = F*·Z / не M̃, C̃"]


def ast_bad(m):
    out = []
    for node in ast.walk(ast.parse(src_of(m))):
        if isinstance(node, ast.Constant) and node.value == "rv":
            out.append("в коде строка 'rv'")
        if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) == "inputs" and (node.args or node.keywords):
            out.append("inputs() с аргументом (реальная RV)")
    return out


def bad_iso(S):
    """Y.G3 / TA-M8: AST — нет колонки 'rv' и `inputs(<arg>)`; перехват read_parquet — 'rv' не выбирается, колонки заданы; отравленная X['rv'] не меняет повтор."""
    out = ast_bad(S)
    calls, orig = [], pd.read_parquet
    base = S.one(("speed", 4, 0))
    with pytest.MonkeyPatch.context() as m:
        m.setattr(pd, "read_parquet", lambda p, *a, columns=None, **k: (calls.append((str(p), columns)), orig(p, *a, columns=columns, **k))[1])
        m.setattr(S, "_w", {})
        X = S.inp()
    out += ["read_parquet без columns: %s" % c[0] for c in calls if c[1] is None] + ["read_parquet читает rv: %s" % c[0] for c in calls if c[1] and "rv" in c[1]]
    with pytest.MonkeyPatch.context() as m:
        m.setattr(S, "_w", {"x": dict(X, rv=np.full(S.N, np.nan))})
        try:
            got = S.one(("speed", 4, 0))
        except Exception as e:      # noqa: BLE001  — мутант, читающий отравленную RV, может упасть: это и есть обнаружение
            return out + ["повтор читает X['rv'] (отравленную): %s" % type(e).__name__]
    return out + ([] if got["e"] == base["e"] and got["Q"] == base["Q"] else ["повтор зависит от X['rv']"])


def bad_rules(S, RW):
    """Y.G2 / TA-M14, M18: литералы и R = 200; k до процедуры (plan не вызывает one/run/series); известные ответы choose и admission; admit идёт через `run`."""
    out = []
    out += [] if (S.SHARE_MIN, S.NULL_MIN, S.THR, S.ASTAR, S.REPS, S.KGRID) == (0.15, -0.15, 0.005, 0.05, 200, (1, 2, 3, 4)) else ["константы ≠ спецификации"]
    out += [] if all(inspect.signature(f).parameters["reps"].default == 200 for f in (S.run, S.admit, S.plan)) else ["R по умолчанию ≠ 200"]
    ch = lambda gc, q=1.0: S.choose(q, dict(zip((1, 2, 3, 4), gc)))   # noqa: E731
    ok = (ch((.001, .004, .005, .01)) == (3, False) and ch((.005, 0, 0, 0)) == (1, False) and ch((.0049,) * 4) == (4, True) and ch((.0049, .0049, .0049, .005)) == (4, False)
          and ch((.0049, .0050, 0, 0), 1.0) == (2, False) and ch((.0049, .0050, 0, 0), 2.0) == (4, True))
    out += [] if ok else ["choose: k не по правилу g_C ≥ 0,5 % Q_or (наименьший; нет — 4 и k_bound)"]
    with pytest.MonkeyPatch.context() as m:
        for nm in ("one", "run"):
            m.setattr(S, nm, boom)
        m.setattr(S.T, "series", boom)
        try:
            pl = S.plan(reps=1)
            out += [] if pl["k"] in (1, 2, 3, 4) and set(pl) >= {"g_1", "g_C", "Q_or", "k", "k_bound"} else ["plan: ключи"]
        except Exception as e:     # noqa: BLE001
            out.append("k выбран по выходу процедуры (plan вызвал one/run/series): %s" % e)
    out += adm_bad(RW)
    calls = []
    from models_v2.s18 import ta_syn_rows as RWreal       # admit импортирует именно его
    with pytest.MonkeyPatch.context() as m:
        m.setattr(S, "plan", lambda reps=200: dict(k=4, k_bound=True, g_1={}, g_C={}, Q_or=1.0))
        m.setattr(S, "run", lambda scen, k, reps=200: (calls.append((scen, k, reps)), [])[1])
        m.setattr(S, "one", lambda a: {})
        m.setattr(RWreal, "build", lambda pl, runs: [("x", 1.0, "допуск")])
        m.setattr(RWreal, "admission", lambda v: {})
        S.admit()
    want = {("speed", 4, 200), ("zero", 4, 200), ("mean", 4, 200), ("speed", 1, 200), ("zero", 1, 200)}
    return out + ([] if len(calls) == 5 and set(calls) == want else ["admit не вызывает ta_syn.run пять раз с R = 200: %s" % calls])


def adm_bad(RW):
    keys = RW.ADM_KEYS
    good = {k: 0.0 for k in keys}
    good.update({"S.speed.share_1.mean": 0.5, "S.speed.share_C.mean": 0.5, "S.speed.de.TA_TAP.mean": -0.1})
    out = [] if RW.admission(good)["admitted"] is True else ["admission: честный набор не допущен"]
    for key in ("S.speed.share_1.mean", "S.speed.share_C.mean"):
        r = [RW.admission({**good, key: v})["a"] for v in (0.15, 0.1499, 0.14)]
        out += [] if r == [True, False, False] else ["порог доли 0,15: %s %s" % (key, r)]
    r = [RW.admission({**good, "S.speed.de.TA_TAP.mean": v})["a"] for v in (0.0, -1e-9)]
    out += [] if r == [False, True] else ["Δe(TA − TAP) < 0 строго: %s" % r]
    for key, part in [(k, "b") for k in keys if k.startswith("S.mean")] + [(k, "c") for k in keys if k.startswith("S.zero")]:
        r = [RW.admission({**good, key: v})[part] for v in (-0.14, -0.15, -0.1501)]
        out += [] if r == [True, True, False] else ["порог −0,15 %%: %s %s" % (key, r)]
    return out


