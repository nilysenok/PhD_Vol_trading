"""W10-Y, проверки скрипта допуска `wy_chk` (честный модуль или мутантная копия): `a_*(ch, ...)` падают AssertionError / SystemExit.
Seeds тестировщика: 71710…71719 нулевые прогоны условий, 71720…71722 миры условий, 71730…71734 замок. Диапазон допуска 58000…58999 в тестах не используется.
`--admit` / `--lock-test` боевые не вызываются: `admit(cfg, out, lock, pre)` — на путях tmp_path; `snapshot`, `syn`, `_shas` подменены там, где проверяется логика замка. Реальной RV нет."""
from __future__ import annotations

import ast
import json
import types

import numpy as np
import pandas as pd

import test_s18_wy_ver as V
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import ws_syn as SS
from models_v2.s18 import wy_syn as YS
from test_s18_wy_ver import _expect_refuse

LOCKCFG = dict(null=(71730, 71731), p1=(71732,), p2=(71733,), lin=(71734,))
NULL10, WSEED = tuple(range(71710, 71720)), (71720, 71721, 71722)
ADM = dict(null=tuple(range(58000, 58050)), p1=tuple(range(58100, 58120)), p2=tuple(range(58200, 58220)), lin=tuple(range(58300, 58310)))
ROWS = ("wy1", "wy1l", "wy1e", "y1q", "y1f")


def a_seeds(ch):
    assert all(tuple(ch.CFG["admit"][k]) == ADM[k] for k in ADM) and ch.N_B8 == 5, "seeds допуска ≠ объявленным (SEEDS.md)"
    for k in ("smoke", "lock"):
        assert all(71000 <= s <= 71999 for lst in ch.CFG[k].values() for s in lst), "seeds режима %s вне 71000…71999" % k
    assert all(71000 <= s <= 71999 for s in (ch.PRE_NULL, ch.PRE_P1, ch.PRE_PIT, ch.PRE_P2, ch.PRE_LIN)), "seeds --pre вне 71000…71999"


def a_ast_seeds(src: str):
    """Целые 58000…58999 в исходнике — только внутри CFG["admit"]."""
    t, ok = ast.parse(src), set()
    for n in ast.walk(t):
        if isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "CFG" for x in n.targets):
            for k, v in zip(n.value.keys, n.value.values):
                if k.value == "admit":
                    ok = {id(c) for c in ast.walk(v)}
    bad = [c.value for c in ast.walk(t) if isinstance(c, ast.Constant) and type(c.value) is int and 58000 <= c.value <= 58999 and id(c) not in ok]
    assert not bad, "seeds допуска вне CFG[admit]: %s" % bad


def a_thresholds(ch):
    assert (ch.B8_MAX, ch.OR_MIN, ch.SH_MIN, ch.SD_MIN, ch.P1_DELTA) == (0.50, 0.40, 0.50, 0.25, 0.10), "пороги допуска ≠ CARD.md разд. 8"
    assert ch.MAIN_ROWS == ("wy1", "wy1l", "wy1e"), "A-B8 / A-B8w не для каждого из трёх рядов"


def stub(mp, ch, shas=True):
    mp.setattr(ch, "snapshot", lambda *a, **k: {})
    mp.setattr(ch, "syn", lambda cfg: ([], {"null_wy1": {}}))
    if shas:
        mp.setattr(ch, "_shas", lambda: {"files": {}, "closure": {}})


def a_admit_order(ch, mp, d):
    stub(mp, ch)
    out, lock, seen = d / "A.json", d / "A.lock", []
    rc = ch.admit(LOCKCFG, out, lock, pre=lambda: seen.append(lock.exists()) or {})
    assert rc == 0 and seen == [True], "замок не существовал к началу расчёта: %s" % seen
    lk, rec = json.loads(lock.read_text(encoding="utf-8")), json.loads(out.read_text(encoding="utf-8"))
    assert lk["v"] == "wy-lock-1" and lk["seeds"]["null"] == [71730, 71731] and rec["v"] == "wy-admit-1" and rec["admitted"] is True
    assert lock.stat().st_mtime_ns <= out.stat().st_mtime_ns


def a_admit_refuse(ch, mp, d):
    stub(mp, ch)
    for i, (lk, rs) in enumerate(((1, 1), (1, 0), (0, 1))):
        out, lock, calls = d / ("o%d.json" % i), d / ("o%d.lock" % i), []
        lk and lock.write_text("L", encoding="utf-8")
        rs and out.write_text("R", encoding="utf-8")
        _expect_refuse(lambda: ch.admit(LOCKCFG, out, lock, pre=lambda: calls.append(1) or {}), "повторный допуск (замок %d, результат %d)" % (lk, rs))
        assert not calls, "расчёт начат при существующем замке/результате"
        assert (not lk or lock.read_text(encoding="utf-8") == "L") and (not rs or out.read_text(encoding="utf-8") == "R") and lock.exists() == bool(lk) and out.exists() == bool(rs)


def a_admit_exception(ch, mp, d):
    stub(mp, ch)
    out, lock = d / "E.json", d / "E.lock"

    def boom():
        raise RuntimeError("подложено")
    try:
        ch.admit(LOCKCFG, out, lock, pre=boom)
    except RuntimeError:
        pass
    assert lock.exists() and not out.exists(), "после исключения замок снят или записан результат"
    _expect_refuse(lambda: ch.admit(LOCKCFG, out, lock, pre=lambda: (_ for _ in ()).throw(RuntimeError("расчёт после исключения"))), "повтор после исключения")


def a_admit_unconnected(ch, mp, d):
    """Без подключения W10 (команда Y) допуск отказан до расчёта, замок не пишется."""
    stub(mp, ch)
    mp.setattr(ch, "connected", lambda: False)
    mp.setattr(ch, "_pre", lambda: (_ for _ in ()).throw(RuntimeError("расчёт начат без подключения W10")))
    out, lock = d / "U.json", d / "U.lock"
    _expect_refuse(lambda: ch.admit(LOCKCFG, out, lock), "допуск без подключения W10")
    assert not lock.exists() and not out.exists()


def a_admit_failure_is_recorded(ch, mp, d):
    stub(mp, ch)
    rc = ch.admit(LOCKCFG, d / "F.json", d / "F.lock", pre=lambda: {"x": ["провал"]})
    rec = json.loads((d / "F.json").read_text(encoding="utf-8"))
    assert rc == 1 and rec["admitted"] is False and rec["fail"] == {"x": ["провал"]}


def a_lock_content(ch, mp, d):
    """Замок несёт sha 10 файлов команды (код и документы) и замыкания импортов (wy_*, wx_walk, wu_walk, ws_model, wq_model, wk_model) и данных (склад, rck, W1-A1, W6-Q2)."""
    stub(mp, ch, shas=False)
    out, lock = d / "C.json", d / "C.lock"
    ch.admit(LOCKCFG, out, lock, pre=lambda: {})
    s = json.loads(lock.read_text(encoding="utf-8"))["sha256"]
    f, c = s["files"], s["closure"]
    assert len(f) == 10 and all(len(v) == 64 for v in f.values()) and any(k.endswith("GATES.md") for k in f) and any(k.endswith("wy_chk.py") for k in f), "sha файлов неполон: %s" % sorted(f)
    for need in ("wy_walk", "wy_model", "wy_syn", "wx_walk", "wu_walk", "ws_model", "wq_model", "wk_model"):
        assert len(c.get("models_v2/s18/%s.py" % need, "")) == 64, "замыкание без %s" % need
    for p in (V.YW.WKD.OUT, V.YW.WFD.RCK, V.YW.UW.A_PATH, V.YW.UW.Q2_PATH):
        r = str(p.relative_to(V.ROOT)) if p.exists() else None
        assert r and len(c.get(r, "")) == 64, "замыкание без данных %s" % p.name


def a_readonly_main(ch, mp, d):
    w = d / "watch"
    w.mkdir()
    mp.setattr(ch, "snapshot", lambda *a, **k: {p.name: p.read_bytes() for p in sorted(w.iterdir())})
    mp.setattr(ch, "CHECKS", {"x": lambda: (w / "f").write_text("1") and []})
    assert ch.main(["--pre"]) == 1, "--pre записал файл, а rc 0"
    (w / "f").unlink()
    mp.setattr(ch, "CHECKS", {"x": lambda: []})
    assert ch.main(["--pre"]) == 0
    mp.setattr(ch, "syn", lambda cfg: ([], {"null_wy1": {}}))
    mp.setattr(ch, "_shas", lambda: {"files": {}, "closure": {}})
    mp.setattr(ch, "connected", lambda: True)
    mp.setattr(ch, "_pre", lambda: {"w": (w / "g").write_text("1") and []})
    assert ch.admit(LOCKCFG, d / "R.json", d / "R.lock") == 1, "допуск записал файл, а rc 0"
    assert json.loads((d / "R.json").read_text(encoding="utf-8"))["read_only"] is False


def a_reg(ch):
    """Черновик ролей REG.json (main W10-Y1, abl W10-Y1l retrain, ctrl W10-Y1e retrain vs [W10-Y1]) принимается; пустой список замечаний."""
    assert ch.k_reg() == [], "k_reg: %s" % ch.k_reg()


def a_cost(ch):
    """Цена к базе F_A (не S-RCK) на активных датах вне маски."""
    Ds = V.world("null")
    df = V.run_df(V.YW, Ds, "wy1")
    c, fin, a = ch._cost(Ds, df)
    ref = (df["active"] & ~df["masked"]).to_numpy()
    q = KS.qlike
    assert (a == ref).all() and fin, "маска активных строк"
    assert abs(c - 100 * (q(Ds["rv"][ref], df["F"].to_numpy()[ref]) / q(Ds["rv"][ref], Ds["F0"][ref]) - 1)) < 1e-9, "цена не к F_A на активных датах вне маски"
    assert not np.allclose(Ds["F0"], Ds["FR"]), "стенд: F_A и S-RCK не различимы"


def a_null_conditions(ch, mp):
    """Нуль-мир (подложенная цена): B8 — среднее по первым 5, B8w — по всем 10; обе — для КАЖДОГО из W10-Y1, W10-Y1l, W10-Y1e; справочные y1q, y1f — не условия;
    группы по 5 и отдельные реализации > 0,50 — разброс (не условие); не конечный F — A-F."""
    mp.setattr(ch, "_run", lambda *a, **k: None)

    def prices(f, fin=None):
        k = {"i": 0}

        def cost(Ds, df):
            i = k["i"]
            k["i"] += 1
            return f(i // 5, i % 5), (True if fin is None else fin(i)), None
        mp.setattr(ch, "_cost", cost)
    cfg = dict(null=NULL10)

    def run(f, fin=None):
        prices(f, fin)
        res = {}
        return ch._null(cfg, res), res
    b, res = run(lambda s, r: 0.1 if s < 5 else 0.8)           # B8 0,1; среднее 0,45; группа 0,8 — только разброс
    assert b == [], "группа > 0,50 при чистых B8 и B8w — не условие: %s" % b
    r = res["null_wy1"]
    assert r["groups_over"] == 1 and r["groups"] == 2 and abs(r["b8"] - 0.1) < 1e-12 and r["b8_seeds"] == list(NULL10[:5]) and abs(r["mean_all"] - 0.45) < 1e-12
    b, res = run(lambda s, r: 0.6 if (s == 0 and r == 0) else 0.1)    # одна из первых 5 реализаций > 0,50 — разброс, не условие (решение координатора 12:29)
    assert b == [] and res["null_wy1"]["first5_over"] == 1, "отдельная реализация > 0,50 принята за условие: %s" % b
    for ri, name in ((0, "W10-Y1"), (1, "W10-Y1l"), (2, "W10-Y1e")):
        b, _ = run(lambda s, r, ri=ri: 0.55 if r == ri else 0.1)
        assert any(x.startswith("A-B8 %s" % name) for x in b) and any(x.startswith("A-B8w %s" % name) for x in b) and len(b) == 2, "%s: цена 0,55 %%: %s" % (name, b)
        b, _ = run(lambda s, r, ri=ri: (0.1 if s < 5 else 2.0) if r == ri else 0.1)
        assert [x.split(":")[0] for x in b] == ["A-B8w %s" % name], "%s: B8 по первым 5, B8w по всем: %s" % (name, b)
    b, _ = run(lambda s, r: 5.0 if r >= 3 else 0.1)
    assert b == [], "справочные ряды y1q, y1f попали в условия: %s" % b
    b, _ = run(lambda s, r: 0.45)
    assert b == [], "цена 0,45 %% ниже порога: %s" % b
    b, _ = run(lambda s, r: 0.1, fin=lambda i: i != 7)
    assert any("не конечен" in x for x in b), "F не конечен — A-F не сработало"


def _fake(ch, mp, fn):
    """`YW` подменён: walk — один активный месяц, assemble — кадр с ln A = fn(Ds, ряд) и F = F_A·exp(ln A); D кадра — настоящий (rv — синтетика мира)."""
    D = ch._D()
    n = len(D["F0"])
    walk = lambda Ds, v, *a, **k: [(0, 1, dict(active=True, sd_h=1.0, sd_hN=0.5, lam_n=0.6))]  # noqa: E731

    def assemble(Ds, v, parts):
        ln = fn(Ds, v)
        return pd.DataFrame(dict(active=True, masked=D["mask"], lnA=ln, F=Ds["F0"] * np.exp(ln)))
    mp.setattr(ch, "YW", types.SimpleNamespace(VARS=ch.YW.VARS, walk=walk, assemble=assemble))
    assert n > 1000


def a_world_conditions(ch, mp, wn, gen, gfun, scen):
    """scen — {ряд: коэффициент α или функция(индекс seed) → α}: ln A = α·ln A* (+ смещение уровня c). -> (замечания, res)."""
    D = ch._D()
    lo = gfun(D)
    seeds = {}

    def fn(Ds, v):
        k = seeds.setdefault(Ds["rv"].tobytes(), len(seeds))
        a = scen.get(v, 0.0)
        a, c = (a(k) if callable(a) else a), 0.0
        if isinstance(a, tuple):
            a, c = a
        return a * lo + c
    _fake(ch, mp, fn)
    res = {}
    seeds.clear()
    return ch._world(dict(**{wn: WSEED}), wn, gen, gfun, res), res


def a_p1_conditions(ch, mp):
    """A-P1: точный оракул Y1 — проходит; обнуление поправки — провал; Y1 хуже пути U1n на > 0,10 доли — провал только по этому пункту; ≤ 0,10 — проходит;
    R²_shape < 0,50 при доле ≥ 0,40 и sd ≥ 0,25 — провал; min sd-доля < 0,25 при средних R², доле ≥ — провал; смещение уровня (R² = 1, доля < 0,40) — провал."""
    P1 = (SS.redist, SS.g_red)
    one = dict(wy1=1.0, y1q=1.0, wy1l=0.0, y1f=1.0)
    b, res = a_world_conditions(ch, mp, "p1", *P1, one)
    assert b == [] and res["p1_wy1"]["share_oracle"] > 0.99, "точный оракул не проходит A-P1: %s" % b
    b, _ = a_world_conditions(ch, mp, "p1", *P1, dict(one, wy1=0.0))
    assert any(x.startswith("A-P1 W10-Y1") for x in b), "обнуление поправки не провалило A-P1: %s" % b
    b, res = a_world_conditions(ch, mp, "p1", *P1, dict(one, wy1=0.6))
    r = res["p1_wy1"]
    assert r["share_oracle"] >= 0.4 and r["r2_shape"] >= 0.5 and res["p1_y1q"]["share_oracle"] - r["share_oracle"] > 0.10, "стенд: изолировать пункт «доля ≥ U1n − 0,10» не удалось"
    assert any(x.startswith("A-P1 W10-Y1") for x in b), "Y1 хуже U1n на > 0,10 доли не провалило A-P1: %s" % b
    b, res = a_world_conditions(ch, mp, "p1", *P1, dict(one, wy1=0.8))
    assert res["p1_y1q"]["share_oracle"] - res["p1_wy1"]["share_oracle"] < 0.10 and b == [], "Y1 хуже U1n на < 0,10 доли отвергнут: %s" % b
    b, res = a_world_conditions(ch, mp, "p1", *P1, dict(one, wy1=0.28, y1q=0.28))
    r = res["p1_wy1"]
    assert r["share_oracle"] >= 0.4 and r["sd_ratio_min"] >= 0.25 and r["r2_shape"] < 0.5, "стенд: изолировать R²_shape не удалось (%s)" % r
    assert any(x.startswith("A-P1") for x in b), "R²_shape < 0,50 не провалил A-P1: %s" % b
    mix = lambda k: 0.2 if k == 2 else 1.0  # noqa: E731                   # у Y1 и у U1n одинаково: пункт «доля ≥ U1n − 0,10» выполнен
    b, res = a_world_conditions(ch, mp, "p1", *P1, dict(one, wy1=mix, y1q=mix))
    r = res["p1_wy1"]
    assert r["share_oracle"] >= 0.4 and r["r2_shape"] >= 0.5 and r["sd_ratio_min"] < 0.25 <= r["sd_ratio_mean"], "стенд: изолировать min sd-долю не удалось (%s)" % r
    assert any(x.startswith("A-P1") for x in b), "min sd-доля < 0,25 не провалила A-P1: %s" % b
    lvl = next(c for c in np.arange(0.02, 0.4, 0.005) if 0.05 < a_world_conditions(ch, mp, "p1", *P1, dict(one, wy1=(1.0, float(c))))[1]["p1_wy1"]["share_oracle"] < 0.35)
    b, res = a_world_conditions(ch, mp, "p1", *P1, dict(one, wy1=(1.0, float(lvl)), y1q=(1.0, float(lvl))))
    assert res["p1_wy1"]["r2_shape"] > 0.99 and res["p1_wy1"]["q"] < res["p1_wy1"]["q_FA"] and any(x.startswith("A-P1") for x in b), "доля < 0,40 при R² = 1 не провалила A-P1: %s" % b


def a_p2_conditions(ch, mp):
    """A-P2: Y1 строго лучше U1n по доле — проходит; равна U1n — провал (строго); хуже — провал; обнуление — провал."""
    P2 = (YS.formw, YS.g_form)
    b, res = a_world_conditions(ch, mp, "p2", *P2, dict(wy1=1.0, y1q=0.5, wy1l=0.0, y1f=1.0))
    assert b == [] and res["p2_wy1"]["share_oracle"] > res["p2_y1q"]["share_oracle"], "A-P2: Y1 лучше U1n, замечания: %s" % b
    b, res = a_world_conditions(ch, mp, "p2", *P2, dict(wy1=1.0, y1q=1.0))
    assert res["p2_wy1"]["share_oracle"] == res["p2_y1q"]["share_oracle"] and any(x.startswith("A-P2 W10-Y1") for x in b), "A-P2 не строгое: %s" % b
    b, _ = a_world_conditions(ch, mp, "p2", *P2, dict(wy1=0.7, y1q=1.0))
    assert any(x.startswith("A-P2 W10-Y1") for x in b), "Y1 хуже U1n — A-P2 не провален: %s" % b
    b, _ = a_world_conditions(ch, mp, "p2", *P2, dict(wy1=0.0, y1q=0.0))
    assert any(x.startswith("A-P2 W10-Y1") for x in b), "обнуление поправки не провалило A-P2: %s" % b


def a_lin_reference(ch, mp):
    """Линейный мир — справочно: даже при провальном Y1 условий нет; печатается цена Y1 против Y1l."""
    b, res = a_world_conditions(ch, mp, "lin", YS.linw, YS.g_lin, dict(wy1=0.0, y1q=0.0, wy1l=1.0, y1f=0.0))
    assert b == [] and "lin_y1_vs_y1l_pct" in res and res["lin_y1_vs_y1l_pct"] > 0.0, "линейный мир дал условие или нет разности Y1 − Y1l: %s" % b
