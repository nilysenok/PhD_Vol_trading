"""W8-U, проверки скрипта допуска `wu_chk` (честный модуль или мутантная копия): `a_*(ch, ...)` падают AssertionError.
Seeds тестировщика (≥ 68100, вне 53000…56999; 68981 обойдён): 68110…68116 нуль, 68120…68121 квадратичный мир (малый прогон условий допуска), 68101/68102 — замок и содержимое.
`--admit`/`--run` боевые не вызываются: `admit(cfg, out, lock, pre)` — на путях tmp_path, `snapshot`, `syn`, `_shas` подменены там, где проверяется только логика замка. Реальных RV нет (мир RV_syn)."""
from __future__ import annotations

import ast
import json

import numpy as np

import test_s18_wu_ver as V
from test_s18_wu_ver import _expect_refuse

TINY = dict(null=tuple(range(68110, 68117)), quad=(68120, 68121))      # 7 нуль-seeds: B8 — по первым 5, «последние 5» отличимы
LOCKCFG = dict(null=(68101, 68102), quad=(68120,))


def a_seeds(ch):
    A = ch.CFG["admit"]
    assert tuple(A["null"]) == tuple(range(55000, 55050)) and tuple(A["quad"]) == tuple(range(55100, 55120)) and ch.N_B8 == 5, "seeds допуска ≠ объявленным"
    for k in ("smoke", "lock"):
        assert not any(53000 <= s <= 56999 for lst in ch.CFG[k].values() for s in lst), "seeds режима %s в запретном диапазоне" % k
    assert not any(53000 <= s <= 56999 for s in (ch.PRE_NULL, ch.PRE_QUAD, ch.PRE_PIT)), "seeds --pre в запретном диапазоне"


def a_ast_seeds(src: str):
    """Целые 53000…56999 в исходнике — только внутри CFG["admit"]."""
    t, ok = ast.parse(src), set()
    for n in ast.walk(t):
        if isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "CFG" for x in n.targets):
            for k, v in zip(n.value.keys, n.value.values):
                if k.value == "admit":
                    ok = {id(c) for c in ast.walk(v)}
    bad = [c.value for c in ast.walk(t) if isinstance(c, ast.Constant) and type(c.value) is int and 53000 <= c.value <= 56999 and id(c) not in ok]
    assert not bad, "seeds допуска вне CFG[admit]: %s" % bad


def a_thresholds(ch):
    assert (ch.B8_MAX, ch.NZ_MIN, ch.OR_MIN, ch.FORM_MIN) == (0.50, 0.40, 0.50, 0.70), "пороги допуска ≠ CARD.md"


def stub(mp, ch, shas=True):
    mp.setattr(ch, "snapshot", lambda *a, **k: {})
    mp.setattr(ch, "syn", lambda cfg: ([], {"null_U1": {}}))
    if shas:
        mp.setattr(ch, "_shas", lambda: {"files": {}, "closure": {}})


def a_admit_order(ch, mp, d):
    """Замок существует к началу расчёта; содержимое замка и результата; замок записан раньше результата."""
    stub(mp, ch)
    out, lock, seen = d / "A.json", d / "A.lock", []
    rc = ch.admit(LOCKCFG, out, lock, pre=lambda: seen.append(lock.exists()) or {})
    lk, rec = json.loads(lock.read_text(encoding="utf-8")), json.loads(out.read_text(encoding="utf-8"))
    assert rc == 0 and seen == [True], "замок не существовал к началу расчёта: %s" % seen
    assert lk["v"] == "wu-lock-1" and lk["seeds"]["null"] == [68101, 68102] and rec["v"] == "wu-admit-1" and rec["admitted"] is True
    assert lock.stat().st_mtime_ns <= out.stat().st_mtime_ns


def a_admit_refuse(ch, mp, d):
    """Повторный допуск отказан до расчёта при любом из: замок и результат / только замок / только результат; файлы не тронуты."""
    stub(mp, ch)
    for i, (lk, rs) in enumerate(((1, 1), (1, 0), (0, 1))):
        out, lock, calls = d / ("o%d.json" % i), d / ("o%d.lock" % i), []
        lk and lock.write_text("L", encoding="utf-8")
        rs and out.write_text("R", encoding="utf-8")
        _expect_refuse(lambda: ch.admit(LOCKCFG, out, lock, pre=lambda: calls.append(1) or {}), "повторный допуск (замок %d, результат %d)" % (lk, rs))
        assert not calls, "расчёт начат при существующем замке/результате"
        assert (not lk or lock.read_text(encoding="utf-8") == "L") and (not rs or out.read_text(encoding="utf-8") == "R") and lock.exists() == bool(lk) and out.exists() == bool(rs)


def a_admit_exception(ch, mp, d):
    """Исключение в середине допуска: замок остался, результата нет, повтор отказан до расчёта."""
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


def a_lock_content(ch, mp, d):
    """Замок несёт sha документов (7 файлов) и замыкания импортов (wu_walk, wq_model, wk_model) и данных (склад, rck, W1-A1, W6-Q2)."""
    stub(mp, ch, shas=False)
    out, lock = d / "C.json", d / "C.lock"
    ch.admit(LOCKCFG, out, lock, pre=lambda: {})
    s = json.loads(lock.read_text(encoding="utf-8"))["sha256"]
    f, c = s["files"], s["closure"]
    assert len(f) == 7 and all(len(v) == 64 for v in f.values()) and any(k.endswith("GATES.md") for k in f), "sha документов неполон: %s" % sorted(f)
    for need in ("models_v2/s18/wu_walk.py", "models_v2/s18/wq_model.py", "models_v2/s18/wk_model.py"):
        assert len(c.get(need, "")) == 64, "замыкание без %s" % need
    for p in (V.WKD.OUT, V.UW.WFD.RCK, V.UW.A_PATH, V.UW.Q2_PATH):
        r = str(p.relative_to(V.ROOT)) if p.exists() else None
        assert r and len(c.get(r, "")) == 64, "замыкание без данных %s" % p.name


def a_readonly_main(ch, mp, d):
    """`--pre` и сам допуск: запись в охраняемый каталог = FAIL (rc 1); без записи = ok (rc 0)."""
    w = d / "watch"
    w.mkdir()
    mp.setattr(ch, "snapshot", lambda *a, **k: {p.name: p.read_bytes() for p in sorted(w.iterdir())})
    mp.setattr(ch, "CHECKS", {"x": lambda: (w / "f").write_text("1") and []})
    assert ch.main(["--pre"]) == 1, "--pre записал файл, а rc 0"
    (w / "f").unlink()
    mp.setattr(ch, "CHECKS", {"x": lambda: []})
    assert ch.main(["--pre"]) == 0
    mp.setattr(ch, "syn", lambda cfg: ([], {"null_U1": {}}))
    mp.setattr(ch, "_shas", lambda: {"files": {}, "closure": {}})
    mp.setattr(ch, "_pre", lambda: {"w": (w / "g").write_text("1") and []})
    assert ch.admit(LOCKCFG, d / "R.json", d / "R.lock") == 1, "допуск записал файл, а rc 0"
    assert json.loads((d / "R.json").read_text(encoding="utf-8"))["read_only"] is False


def a_syn_conditions(ch, mp):
    """Малый прогон условий допуска на мире RV_syn: нуль-мир считается по первым 5 seeds; обнуление поправки U1 — провал A-OR, A-NZ, A-FORM; цена выше порога — A-B8, A-B8w."""
    bad, res = ch.syn(TINY)
    r = res["null_U1"]
    assert r["b8_seeds"] == list(TINY["null"][:5]) and abs(r["b8"] - float(np.mean(r["per_seed"][:5]))) < 1e-5, "B8 не по первым 5 seeds"
    assert not [b for b in bad if b.startswith(("A-OR", "A-NZ", "A-FORM"))], "честный U1 в квадратичном мире не прошёл: %s" % bad
    orig = ch._run

    def zero(D, var, pool=None):
        df = orig(D, var, pool).copy()
        if var == "wu1":
            df["F"], df["lnA"] = D["F0"][: len(df)], 0.0
        return df
    mp.setattr(ch, "_run", zero)
    b0, _ = ch.syn(TINY)
    for need in ("A-OR", "A-NZ", "A-FORM"):
        assert any(x.startswith(need) for x in b0), "обнуление поправки не провалило %s: %s" % (need, b0)
    mp.setattr(ch, "_run", orig)
    oc = ch._cost
    mp.setattr(ch, "_cost", lambda Ds, df: (lambda c, f, a: (c + 1.0, f, a))(*oc(Ds, df)))
    b1, _ = ch.syn(TINY)
    assert any(x.startswith("A-B8 ") for x in b1) and any(x.startswith("A-B8w") for x in b1), "цена выше 0,50 %% не провалила A-B8 / A-B8w: %s" % b1


def a_cost(ch):
    """Цена к базе F_A (не S-RCK) на активных датах вне маски."""
    Ds = V.world("null", V.SEED_NULL)
    df = V.run_df(V.UW, Ds, "wu1")
    c, fin, a = ch._cost(Ds, df)
    ref = (df["active"] & ~df["masked"]).to_numpy()
    q = V.KS.qlike
    assert (a == ref).all() and fin, "маска активных строк"
    assert abs(c - 100 * (q(Ds["rv"][ref], df["F"].to_numpy()[ref]) / q(Ds["rv"][ref], Ds["F0"][ref]) - 1)) < 1e-9, "цена не к F_A на активных датах вне маски"
