"""W11-Z, проверки скрипта допуска `wz_chk` (честный модуль или мутантная копия): `a_*(ch, ...)` падают AssertionError / SystemExit.
Seeds тестировщика: 72910…72919 малые нулевые прогоны условий, 72920…72922 миры условий, 72930…72934 замок. Диапазон допуска 59000…59999 в тестах не используется.
`--admit` / `--lock-test` боевые не вызываются: `admit(cfg, out, lock, pre)` — на путях tmp_path; `snapshot`, `syn`, `_shas` подменены там, где проверяется логика замка. Реальной RV нет."""
from __future__ import annotations

import ast
import json

import numpy as np
import pandas as pd

import test_s18_wz_ver as V
from models_v2.s18 import wk_syn as KS
from models_v2.s18 import ws_syn as SS
from test_s18_wz_ver import _expect_refuse

LOCKCFG = dict(null=(72930, 72931), red=(72932,), bias=(72933, 72934))
NULL10, WSEED = tuple(range(72910, 72920)), (72920, 72921, 72922)
ADM = dict(null=tuple(range(59000, 59050)), red=tuple(range(59100, 59120)), bias=tuple(range(59200, 59210)))
ROLES = [("W11-S1cA", "main", None, None), ("W11-S1cAe", "abl", "retrain", None)]


def a_seeds(ch):
    assert all(tuple(ch.CFG["admit"][k]) == ADM[k] for k in ADM) and ch.N_B8 == 5, "seeds допуска ≠ объявленным (SEEDS.md)"
    for k in ("smoke", "lock"):
        assert all(72300 <= s <= 72899 for lst in ch.CFG[k].values() for s in lst), "seeds режима %s вне 72300…72899" % k
    assert all(72300 <= s <= 72305 for s in (ch.PRE_NULL, ch.PRE_RED, ch.PRE_PIT, ch.PRE_BIAS, ch.PRE_START, ch.PRE_SCALE)), "seeds --pre вне 72300…72305"


def a_ast_seeds(src: str):
    """Целые 59000…59999 в исходнике — только внутри CFG["admit"]."""
    t, ok = ast.parse(src), set()
    for n in ast.walk(t):
        if isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "CFG" for x in n.targets):
            for k, v in zip(n.value.keys, n.value.values):
                if k.value == "admit":
                    ok = {id(c) for c in ast.walk(v)}
    bad = [c.value for c in ast.walk(t) if isinstance(c, ast.Constant) and type(c.value) is int and 59000 <= c.value <= 59999 and id(c) not in ok]
    assert not bad, "seeds допуска вне CFG[admit]: %s" % bad


def a_thresholds(ch):
    assert (ch.B8_MAX, ch.NZ_MIN, ch.SH_MIN, ch.SD_MIN) == (0.50, 0.40, 0.50, 0.25), "пороги допуска ≠ CARD.md разд. 8"
    assert ch.ROWS == ("wz1", "wz1e") and ch.N_B8 == 5, "A-B8 / A-B8w не для каждого из двух рядов"


def a_roles(ch):
    """Роли REG (решение координатора 13:40): main W11-S1cA; W11-S1cAe — abl · retrain; без vs ни у одной; REG.json принят `k_reg`."""
    assert [(k, *v) for k, v in ch.ROLES.items()] == ROLES, "ROLES ≠ main + abl·retrain без vs: %s" % ch.ROLES
    rows = json.loads((V.ROOT / "docs/otchety/harj_struct/W11/Z/REG.json").read_text(encoding="utf-8"))["rows"]
    assert [(x["id"], x.get("role", "main"), x.get("kind"), x.get("vs")) for x in rows] == ROLES, "REG.json ≠ решению координатора"
    assert ch.k_reg() == [], "k_reg: %s" % ch.k_reg()


def stub(mp, ch, shas=True):
    mp.setattr(ch, "snapshot", lambda *a, **k: {})
    mp.setattr(ch, "syn", lambda cfg: ([], {"null_wz1": {}}))
    if shas:
        mp.setattr(ch, "_shas", lambda: {"files": {}, "closure": {}})


def a_admit_order(ch, mp, d):
    stub(mp, ch)
    out, lock, seen = d / "A.json", d / "A.lock", []
    rc = ch.admit(LOCKCFG, out, lock, pre=lambda: seen.append(lock.exists()) or {})
    assert rc == 0 and seen == [True], "замок не существовал к началу расчёта: %s" % seen
    lk, rec = json.loads(lock.read_text(encoding="utf-8")), json.loads(out.read_text(encoding="utf-8"))
    assert lk["v"] == "wz-lock-1" and lk["seeds"]["null"] == [72930, 72931] and rec["v"] == "wz-admit-1" and rec["admitted"] is True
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
    """Без подключения W11 (команда Z) допуск отказан до расчёта, замок не пишется."""
    stub(mp, ch)
    mp.setattr(ch, "connected", lambda: False)
    mp.setattr(ch, "_pre", lambda: (_ for _ in ()).throw(RuntimeError("расчёт начат без подключения W11")))
    out, lock = d / "U.json", d / "U.lock"
    _expect_refuse(lambda: ch.admit(LOCKCFG, out, lock), "допуск без подключения W11")
    assert not lock.exists() and not out.exists()


def a_admit_failure_is_recorded(ch, mp, d):
    stub(mp, ch)
    rc = ch.admit(LOCKCFG, d / "F.json", d / "F.lock", pre=lambda: {"x": ["провал"]})
    rec = json.loads((d / "F.json").read_text(encoding="utf-8"))
    assert rc == 1 and rec["admitted"] is False and rec["fail"] == {"x": ["провал"]}


def a_lock_content(ch, mp, d):
    """Замок несёт sha 8 файлов команды (код и документы) и отдельно замыкание импортов (wz_walk, ws_walk, ws_model, wq_model, wu_walk, wx_walk, wk_model) и данных (склад, rck, W1-A1, W6-Q2)."""
    stub(mp, ch, shas=False)
    out, lock = d / "C.json", d / "C.lock"
    ch.admit(LOCKCFG, out, lock, pre=lambda: {})
    s = json.loads(lock.read_text(encoding="utf-8"))["sha256"]
    f, c = s["files"], s["closure"]
    assert set(s) == {"files", "closure"} and len(f) == 8 and all(len(v) == 64 for v in f.values()) and any(k.endswith("GATES.md") for k in f) and any(k.endswith("wz_chk.py") for k in f), "sha файлов неполон: %s" % sorted(f)
    for need in ("wz_walk", "ws_walk", "ws_model", "wq_model", "wu_walk", "wx_walk", "wk_model"):
        assert len(c.get("models_v2/s18/%s.py" % need, "")) == 64, "замыкание без %s" % need
    for p in (V.ZW.WKD.OUT, V.ZW.WFD.RCK, V.ZW.UW.A_PATH, V.ZW.UW.Q2_PATH):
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
    mp.setattr(ch, "syn", lambda cfg: ([], {"null_wz1": {}}))
    mp.setattr(ch, "_shas", lambda: {"files": {}, "closure": {}})
    mp.setattr(ch, "connected", lambda: True)
    mp.setattr(ch, "_pre", lambda: {"w": (w / "g").write_text("1") and []})
    assert ch.admit(LOCKCFG, d / "R.json", d / "R.lock") == 1, "допуск записал файл, а rc 0"
    assert json.loads((d / "R.json").read_text(encoding="utf-8"))["read_only"] is False


def a_cost(ch):
    """Цена к базе F_A (не S-RCK) на активных датах вне маски."""
    Ds = V.world("null")
    df = V.run_df(V.ZW, Ds, "wz1")
    c, fin, a = ch._cost(Ds, df)
    ref = (df["active"] & ~df["masked"]).to_numpy()
    q = KS.qlike
    assert (a == ref).all() and fin, "маска активных строк"
    assert abs(c - 100 * (q(Ds["rv"][ref], df["F"].to_numpy()[ref]) / q(Ds["rv"][ref], Ds["F0"][ref]) - 1)) < 1e-9, "цена не к F_A на активных датах вне маски"
    assert not np.allclose(Ds["F0"], Ds["FR"]), "стенд: F_A и S-RCK не различимы"


def a_null_conditions(ch, mp):
    """Нуль-мир (подложенная цена): B8 — среднее по первым 5, B8w — по всем 10; обе — для КАЖДОГО из W11-S1cA и W11-S1cAe; справочный u1n — не условие;
    группы по 5 и отдельные реализации > 0,50 — разброс (не условие); не конечный F — A-F. Порядок рядов в цикле: wz1, wz1e, u1n."""
    mp.setattr(ch, "_series", lambda *a, **k: None)

    def run(f, fin=None):
        k = {"i": 0}

        def cost(Ds, df):
            i = k["i"]
            k["i"] += 1
            return f(i // 3, i % 3), (True if fin is None else fin(i)), None
        mp.setattr(ch, "_cost", cost)
        res = {}
        return ch._null(dict(null=NULL10), res), res
    b, res = run(lambda s, r: 0.1 if s < 5 else 0.8)
    assert b == [], "группа > 0,50 при чистых B8 и B8w — не условие: %s" % b
    r = res["null_wz1"]
    assert r["groups_over"] == 1 and r["groups"] == 2 and abs(r["b8"] - 0.1) < 1e-12 and r["b8_seeds"] == list(NULL10[:5]) and abs(r["mean_all"] - 0.45) < 1e-12
    b, res = run(lambda s, r: 0.6 if (s == 0 and r == 0) else 0.1)
    assert b == [] and res["null_wz1"]["first5_over"] == 1, "отдельная реализация > 0,50 принята за условие: %s" % b
    for ri, name in ((0, "W11-S1cA"), (1, "W11-S1cAe")):
        b, _ = run(lambda s, r, ri=ri: 0.55 if r == ri else 0.1)
        assert any(x.startswith("A-B8 %s" % name) for x in b) and any(x.startswith("A-B8w %s" % name) for x in b) and len(b) == 2, "%s: цена 0,55 %%: %s" % (name, b)
        b, _ = run(lambda s, r, ri=ri: (0.1 if s < 5 else 2.0) if r == ri else 0.1)
        assert [x.split(":")[0] for x in b] == ["A-B8w %s" % name], "%s: B8 по первым 5, B8w по всем: %s" % (name, b)
    b, _ = run(lambda s, r: 5.0 if r == 2 else 0.1)
    assert b == [], "справочный путь u1n попал в условия: %s" % b
    b, _ = run(lambda s, r: 0.5)
    assert b == [], "цена ровно на пороге 0,50 — допустима (≤): %s" % b
    b, _ = run(lambda s, r: 0.1, fin=lambda i: i != 7)
    assert any("не конечен" in x for x in b), "F не конечен — A-F не сработало"


def _fake(ch, mp, fn):
    """`_series` подменён: кадр с ln A = fn(Ds, ряд) и F = F_A·exp(ln A); активные строки — main-маска; D — настоящий (rv мира — синтетика)."""
    D = ch._D()

    def series(Ds, v):
        ln = fn(Ds, v)
        return pd.DataFrame(dict(active=True, masked=D["mask"], lnA=ln, F=Ds["F0"] * np.exp(ln)))
    mp.setattr(ch, "_series", series)


def a_world_conditions(ch, mp, wn, gen, delta, scen):
    """scen — {ряд: α | функция(индекс seed) → α | (α, c)}: ln A = α·ln A* + c. -> (замечания, res)."""
    lo = np.log(SS.oracle(ch._D(), delta) / ch._D()["F0"])
    seeds = {}

    def fn(Ds, v):
        k = seeds.setdefault(Ds["rv"].tobytes(), len(seeds))
        a, c = scen.get(v, 0.0), 0.0
        a = a(k) if callable(a) else a
        a, c = a if isinstance(a, tuple) else (a, c)
        return a * lo + c
    _fake(ch, mp, fn)
    res = {}
    return ch._world(dict(**{wn: WSEED}), wn, gen, delta, res), res


def a_world(ch, mp):
    """A-NZ / A-SH только для W11-S1cA в мире перераспределения: точный оракул — проходит; обнуление поправки — провал (NZ и SH); доля < 0,40 при R² = 1 — провал NZ;
    R²_shape < 0,50 при доле ≥ 0,40 — провал SH; min sd-доля < 0,25 при среднем ≥ — провал SH; контроль и u1n с нулевой поправкой, мир смещения — не условия."""
    R, one = (SS.redist, 0.0), dict(wz1=1.0, u1n=1.0, wz1e=0.0)
    b, res = a_world_conditions(ch, mp, "red", *R, one)
    assert b == [] and res["red_wz1"]["share_oracle"] > 0.99, "точный оракул не проходит A-NZ/A-SH, контроль с нулём — не условие: %s" % b
    b, _ = a_world_conditions(ch, mp, "red", *R, dict(one, wz1=0.0))
    assert any(x.startswith("A-NZ") for x in b) and any(x.startswith("A-SH") for x in b), "обнуление поправки не провалило A-NZ и A-SH: %s" % b
    b, _ = a_world_conditions(ch, mp, "red", *R, dict(one, u1n=0.0, wz1e=1.0))
    assert b == [], "u1n / контроль с иной поправкой попали в условия: %s" % b
    lvl = next(c for c in np.arange(0.02, 0.6, 0.005) if 0.05 < a_world_conditions(ch, mp, "red", *R, dict(one, wz1=(1.0, float(c))))[1]["red_wz1"]["share_oracle"] < 0.35)
    b, res = a_world_conditions(ch, mp, "red", *R, dict(one, wz1=(1.0, float(lvl))))
    r = res["red_wz1"]
    assert r["r2_shape"] > 0.99 and r["share_oracle"] < 0.40 and r["q"] < r["q_FA"] and [x[:4] for x in b] == ["A-NZ"], "доля < 0,40 при R² = 1 не провалила только A-NZ: %s" % b
    b, res = a_world_conditions(ch, mp, "red", *R, dict(one, wz1=0.28))
    r = res["red_wz1"]
    assert r["share_oracle"] >= 0.4 and r["sd_ratio_min"] >= 0.25 and r["r2_shape"] < 0.5 and [x[:4] for x in b] == ["A-SH"], "R²_shape < 0,50 не провалил только A-SH (%s): %s" % (r, b)
    mix = lambda k: 0.2 if k == 2 else 1.0  # noqa: E731
    b, res = a_world_conditions(ch, mp, "red", *R, dict(one, wz1=mix))
    r = res["red_wz1"]
    assert r["share_oracle"] >= 0.4 and r["r2_shape"] >= 0.5 and r["sd_ratio_min"] < 0.25 <= r["sd_ratio_mean"] and [x[:4] for x in b] == ["A-SH"], "min sd-доля < 0,25 не провалила только A-SH (%s): %s" % (r, b)
    b, _ = a_world_conditions(ch, mp, "bias", SS.bias, SS.DELTA, dict(wz1=0.0, u1n=0.0, wz1e=0.0))
    assert b == [], "мир смещения (справочно) дал условие: %s" % b


def a_world_finite(ch, mp):
    D = ch._D()
    lo = np.log(SS.oracle(D, 0.0) / D["F0"])

    def series(Ds, v):
        F = Ds["F0"] * np.exp(lo)
        F = F.copy()
        F[-1] = np.nan if v == "wz1" else F[-1]
        return pd.DataFrame(dict(active=True, masked=D["mask"], lnA=lo, F=F))
    mp.setattr(ch, "_series", series)
    b = ch._world(dict(red=WSEED), "red", SS.redist, 0.0, {})
    assert any("не конечен" in x for x in b), "A-F в мире перераспределения не сработало: %s" % b
