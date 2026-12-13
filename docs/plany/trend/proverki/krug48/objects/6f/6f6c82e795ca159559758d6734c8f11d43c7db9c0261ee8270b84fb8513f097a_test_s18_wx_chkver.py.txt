"""W9-X, проверки скрипта допуска `wx_chk` (честный модуль или мутантная копия): `a_*(ch, ...)` падают AssertionError / SystemExit.
Seeds тестировщика (≥ 69600; вне 53000…57999): 69610…69616 нуль, 69620…69621 перераспределение, 69630 смещение, 69640…69643 замок.
`--admit` / `--lock-test` боевые не вызываются: `admit(cfg, out, lock, pre)` — на путях tmp_path; `snapshot`, `syn`, `_shas` подменены там, где проверяется логика замка.
Условия допуска проверяются на подложенных `_run` / `_cost` (быстро, без счёта 50 миров). Реальных RV нет."""
from __future__ import annotations

import ast
import json

import numpy as np

import test_s18_wx_ver as V
from test_s18_wx_ver import SS, XW, KS, _expect_refuse

LOCKCFG = dict(null=(69640, 69641), red=(69642,), bias=(69643,))
NULL10, RED3 = tuple(range(69610, 69620)), (69620, 69621, 69622)
A = dict(admit=dict(null=tuple(range(57000, 57050)), red=tuple(range(57100, 57120)), bias=tuple(range(57200, 57210))))


def a_seeds(ch):
    a = ch.CFG["admit"]
    assert all(tuple(a[k]) == A["admit"][k] for k in A["admit"]) and ch.N_B8 == 5, "seeds допуска ≠ объявленным"
    for k in ("smoke", "lock"):
        assert not any(53000 <= s <= 57999 for lst in ch.CFG[k].values() for s in lst), "seeds режима %s в запретном диапазоне" % k
    assert not any(53000 <= s <= 57999 for s in (ch.PRE_NULL, ch.PRE_RED, ch.PRE_PIT, ch.PRE_BIAS)), "seeds --pre в запретном диапазоне"


def a_ast_seeds(src: str):
    """Целые 53000…57999 в исходнике — только внутри CFG["admit"]."""
    t, ok = ast.parse(src), set()
    for n in ast.walk(t):
        if isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "CFG" for x in n.targets):
            for k, v in zip(n.value.keys, n.value.values):
                if k.value == "admit":
                    ok = {id(c) for c in ast.walk(v)}
    bad = [c.value for c in ast.walk(t) if isinstance(c, ast.Constant) and type(c.value) is int and 53000 <= c.value <= 57999 and id(c) not in ok]
    assert not bad, "seeds допуска вне CFG[admit]: %s" % bad


def a_thresholds(ch):
    assert (ch.B8_MAX, ch.NZ_MIN, ch.SH_MIN, ch.SD_MIN) == (0.50, 0.40, 0.50, 0.25), "пороги допуска ≠ CARD.md / GATES.md"


def stub(mp, ch, shas=True):
    mp.setattr(ch, "snapshot", lambda *a, **k: {})
    mp.setattr(ch, "syn", lambda cfg: ([], {"null_wx1n": {}}))
    if shas:
        mp.setattr(ch, "_shas", lambda: {"files": {}, "closure": {}})


def a_admit_order(ch, mp, d):
    stub(mp, ch)
    out, lock, seen = d / "A.json", d / "A.lock", []
    rc = ch.admit(LOCKCFG, out, lock, pre=lambda: seen.append(lock.exists()) or {})
    lk, rec = json.loads(lock.read_text(encoding="utf-8")), json.loads(out.read_text(encoding="utf-8"))
    assert rc == 0 and seen == [True], "замок не существовал к началу расчёта: %s" % seen
    assert lk["v"] == "wx-lock-1" and lk["seeds"]["null"] == [69640, 69641] and rec["v"] == "wx-admit-1" and rec["admitted"] is True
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
    """Без подключения W9 в таблице волн допуск отказан до расчёта, замок не пишется."""
    stub(mp, ch)
    mp.setattr(ch, "connected", lambda: False)
    mp.setattr(ch, "_pre", lambda: (_ for _ in ()).throw(RuntimeError("расчёт начат без подключения W9")))
    out, lock = d / "U.json", d / "U.lock"
    _expect_refuse(lambda: ch.admit(LOCKCFG, out, lock), "допуск без подключения W9")
    assert not lock.exists() and not out.exists()


def a_admit_failure_is_recorded(ch, mp, d):
    """Невыполненная проверка (`pre` вернула замечание) ⇒ rc 1, admitted False, замечание в записи."""
    stub(mp, ch)
    rc = ch.admit(LOCKCFG, d / "F.json", d / "F.lock", pre=lambda: {"x": ["провал"]})
    rec = json.loads((d / "F.json").read_text(encoding="utf-8"))
    assert rc == 1 and rec["admitted"] is False and rec["fail"] == {"x": ["провал"]}


def a_lock_content(ch, mp, d):
    """Замок несёт sha 8 документов/кода команды и замыкания импортов (wx_walk, ws_model, wu_walk, wk_model) и данных (склад, rck, W1-A1, W6-Q2, W8-U1, W8-U1e)."""
    stub(mp, ch, shas=False)
    out, lock = d / "C.json", d / "C.lock"
    ch.admit(LOCKCFG, out, lock, pre=lambda: {})
    s = json.loads(lock.read_text(encoding="utf-8"))["sha256"]
    f, c = s["files"], s["closure"]
    assert len(f) == 8 and all(len(v) == 64 for v in f.values()) and any(k.endswith("GATES.md") for k in f), "sha документов неполон: %s" % sorted(f)
    for need in ("models_v2/s18/wx_walk.py", "models_v2/s18/ws_model.py", "models_v2/s18/wu_walk.py", "models_v2/s18/wk_model.py"):
        assert len(c.get(need, "")) == 64, "замыкание без %s" % need
    for p in (V.UW.WKD.OUT, V.UW.WFD.RCK, V.UW.A_PATH, V.UW.Q2_PATH) + tuple(x for x, _ in XW.SRC.values()):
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
    mp.setattr(ch, "syn", lambda cfg: ([], {"null_wx1n": {}}))
    mp.setattr(ch, "_shas", lambda: {"files": {}, "closure": {}})
    mp.setattr(ch, "connected", lambda: True)
    mp.setattr(ch, "_pre", lambda: {"w": (w / "g").write_text("1") and []})
    assert ch.admit(LOCKCFG, d / "R.json", d / "R.lock") == 1, "допуск записал файл, а rc 0"
    assert json.loads((d / "R.json").read_text(encoding="utf-8"))["read_only"] is False


def _frame_stub(mp, ch, fn):
    """`_run` подложен: кадр активных/маски честный (один раз), ln A и F заданы функцией fn(Ds, seed_index, var)."""
    D = ch._D()
    cache = {}
    calls = {"i": 0}

    def run(Ds, var, pool=None, src=None):
        if "df" not in cache:
            cache["df"] = XW.assemble(D, var, XW.walk(D, var, src=V.src_of("null", var)))
        df = cache["df"].copy()
        lnA = fn(Ds, var)
        df["lnA"], df["F"] = lnA, Ds["F0"][: len(df)] * np.exp(lnA)
        return df
    mp.setattr(ch, "_run", run)
    return calls


def a_world_conditions(ch, mp):
    """Мир перераспределения (подложенные ряды): точный оракул — условия проходят; обнуление поправки — A-NZ и A-SH; смесь 2 точных + 1 нулевая — только sd-условие A-SH."""
    D = ch._D()
    lo = np.log(SS.oracle(D, 0.0) / D["F0"])
    cfg = dict(red=RED3)
    state = {"zero": set()}
    seeds = {}

    def lnA(Ds, var):
        rv_key = Ds["rv"].tobytes()
        k = seeds.setdefault(rv_key, len(seeds))
        return np.zeros_like(lo) if (var == "wx1n" and k in state["zero"]) else lo
    _frame_stub(mp, ch, lnA)
    res = {}
    seeds.clear()
    b = ch._world(cfg, "red", SS.redist, 0.0, res)
    assert b == [], "точный оракул не проходит условия: %s" % b
    state["zero"] = {0, 1, 2}
    seeds.clear()
    b0 = ch._world(cfg, "red", SS.redist, 0.0, {})
    assert any(x.startswith("A-NZ") for x in b0) and any(x.startswith("A-SH") for x in b0), "обнуление поправки не провалило A-NZ и A-SH: %s" % b0
    state["zero"] = {2}
    seeds.clear()
    b1 = ch._world(cfg, "red", SS.redist, 0.0, {})
    assert any(x.startswith("A-SH") for x in b1) and not any(x.startswith("A-NZ") for x in b1), "смесь (2 точных + 1 нулевая): ждём только A-SH по sd-доле: %s" % b1
    assert res["red_wx1n"]["share_oracle"] > 0.99 and res["red_wx1n"]["sd_ratio_min"] > 0.99


def a_null_conditions(ch, mp):
    """Нуль-мир (подложенная цена): B8 — по первым 5 seeds; B8w — по всем; группы по 5 — только разброс (не условие); не конечный F — A-F; цена > 0,50 — A-B8, A-B8w."""
    D = ch._D()
    mp.setattr(ch, "_run", lambda *a, **k: None)

    def cost_seq(vals, fin=None):
        k = {"i": 0}

        def f(Ds, df):
            i = k["i"]
            k["i"] += 1
            return (vals[i // 2] if i % 2 == 0 else 0.1), (True if fin is None else fin(i)), None
        mp.setattr(ch, "_cost", f)
    cfg = dict(null=NULL10)
    cost_seq([0.1] * 5 + [0.8] * 5)                                # B8 = 0,1; среднее 0,45; вторая группа 0,8 > 0,50
    res = {}
    b = ch._null(cfg, res)
    r = res["null_wx1n"]
    assert b == [], "группа > 0,50 при чистых B8 и B8w — не условие, а замечание есть: %s" % b
    assert r["groups_over"] == 1 and r["groups"] == 2 and abs(r["b8"] - 0.1) < 1e-12 and r["b8_seeds"] == list(NULL10[:5]) and abs(r["mean_all"] - 0.45) < 1e-12
    cost_seq([0.1] * 5 + [2.0] * 5)                                # B8 = 0,1 ✓; среднее 1,05 > 0,50: только A-B8w
    b = ch._null(cfg, {})
    assert any(x.startswith("A-B8w") for x in b) and not any(x.startswith("A-B8 ") for x in b), "B8 по первым 5 seeds, B8w по всем: %s" % b
    cost_seq([0.55] * 10)                                          # обе выше порога
    b = ch._null(cfg, {})
    assert any(x.startswith("A-B8 ") for x in b) and any(x.startswith("A-B8w") for x in b), "цена 0,55 %% не провалила A-B8 / A-B8w: %s" % b
    cost_seq([0.45] * 10)
    assert ch._null(cfg, {}) == [], "цена 0,45 % ниже порога — не должно быть замечаний"
    cost_seq([0.1] * 10, fin=lambda i: i != 3)
    assert any("не конечен" in x for x in ch._null(cfg, {})), "F не конечен — A-F не сработало"
    assert D is not None


def a_cost(ch):
    """Цена к базе F_A (не S-RCK) на активных датах вне маски."""
    Ds = V.world("null")
    df = V.run_df(XW, Ds, "wx1n", src=V.src_of("null", "wx1n"))
    c, fin, a = ch._cost(Ds, df)
    ref = (df["active"] & ~df["masked"]).to_numpy()
    q = KS.qlike
    assert (a == ref).all() and fin, "маска активных строк"
    assert abs(c - 100 * (q(Ds["rv"][ref], df["F"].to_numpy()[ref]) / q(Ds["rv"][ref], Ds["F0"][ref]) - 1)) < 1e-9, "цена не к F_A на активных датах вне маски"
    assert not np.allclose(Ds["F0"], Ds["FR"]), "стенд: F_A и S-RCK не различимы"


def a_q2dup_flags_penalised_intercept(ch, mp):
    """`k_q2dup` честный — []; при штрафе на свободный член (лемма не выполнена) — замечание."""
    assert ch.k_q2dup() == []
    real = ch.QM.lam_vec
    mp.setattr(ch.QM, "lam_vec", lambda *a, **k: real(*a, **k) + np.r_[0.25, np.zeros(len(real(*a, **k)) - 1)])
    assert ch.k_q2dup(), "k_q2dup не видит штрафа на свободный член"


def a_shift_check_flags(ch, mp, Dm):
    """`k_shift` на подложенном кадре (сдвиг с переносом / ≠ 252) — замечание."""
    mp.setitem(ch._C, "D", Dm)
    assert ch.k_shift(), "k_shift не видит неверного источника сдвига"


