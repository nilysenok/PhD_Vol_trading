"""W12-AG, скрипт допуска `wag_chk` (честный модуль или мутантная копия): `a_*(ch, …)` падают AssertionError / SystemExit.
Условия допуска сверяются с таблицей CARD.md разд. 10 (обязательные A-B8, A-B8w, A-B8L, A-NZ, A-SH0, A-F; A-SH и прочие — диагностика, решение координатора 18:24).
Боевые `ADMIT.*` не создаются: `admit(cfg, out, lock, pre)` — только на путях tmp_path; `snapshot`, `syn`, `_shas` подменены там, где проверяется логика замка. Реальная RV не читается.
Seeds тестов: 80600…80699 стабы условий, 80700…80704 замок; 63000…63999 в тестах не используются (кроме сверки объявленного диапазона CFG["admit"])."""
from __future__ import annotations

import ast
import json
import re

import numpy as np
import pandas as pd
import pytest

import test_s18_wag_ver as V
from models_v2.s18 import wag_chk as CH
from models_v2.s18 import wag_syn as SY
from test_s18_wag_ver import ROOT, CAUGHT

CARD = ROOT / "docs/otchety/harj_struct/W12/AG/CARD.md"
LOCKCFG = dict(null=(80700, 80701), pos=(80702,), simple=(80703,), stress=(80704,))
NULL20, POS5 = tuple(range(80600, 80620)), tuple(range(80620, 80625))
ADM = dict(null=tuple(range(63000, 63020)), pos=tuple(range(63100, 63110)), simple=tuple(range(63200, 63205)), stress=tuple(range(63300, 63305)))
MANDATORY = {"A-B8", "A-B8w", "A-B8L", "A-NZ", "A-SH0", "A-F"}
START = pd.Timestamp("2020-08-03")


def expect_refuse(fn, what):
    try:
        fn()
    except SystemExit:
        return
    except Exception as e:  # noqa: BLE001
        raise AssertionError("%s: не отказ, а %r" % (what, e))
    raise AssertionError("%s: не отказано" % what)


def a_card_table(ch):
    """Таблица CARD разд. 10: обязательные = {A-B8, A-B8w, A-B8L, A-NZ, A-SH0, A-F}; пороги и seeds допуска = кода; A-SH — диагностика."""
    rows = {}
    for ln in CARD.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*(A-[A-Za-z0-9]+|`--pre`[^|]*|доля F[^|]*)\s*\|(.*)", ln)
        if m:
            c = [x.strip() for x in ln.strip().strip("|").split("|")]
            rows[c[0]] = c
    mand = {k for k, c in rows.items() if k.startswith("A-") and c[2].startswith("обязательная")}
    assert mand == MANDATORY, "обязательные условия CARD ≠ ожидаемым: %s" % sorted(mand)
    assert "диагностическая" in rows["A-SH"][2] and "диагностическая" in rows["A-MECH"][2]
    assert (ch.B8_MAX, ch.NZ_MIN, ch.SD_MIN, ch.N_B8) == (0.50, 0.40, 0.25, 5), "пороги допуска ≠ CARD"
    assert "0,50" in rows["A-B8"][1] and "0,50" in rows["A-B8w"][1] and "0,50" in rows["A-B8L"][1] and "0,40" in rows["A-NZ"][1] and "0,25" in rows["A-SH0"][1]
    assert ch.SH_MIN == 0.50 and "0,50" in rows["A-SH"][1]
    assert all(tuple(ch.CFG["admit"][k]) == ADM[k] for k in ADM), "seeds допуска ≠ объявленным (63000…63304)"
    assert ch.TOL <= 1e-12, "допуск тождеств ослаблен: TOL = %g" % ch.TOL
    for k in ("smoke", "lock"):
        assert all(73100 <= s <= 73999 or 73500 <= s <= 73530 for lst in ch.CFG[k].values() for s in lst), "seeds режима %s вне seeds разработки" % k


def a_ast_seeds(src: str):
    """Целые 63000…63999 (допуск) — только внутри CFG["admit"]."""
    t, ok = ast.parse(src), set()
    for n in ast.walk(t):
        if isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "CFG" for x in n.targets):
            for k, v in zip(n.value.keys, n.value.values):
                if k.value == "admit":
                    ok = {id(c) for c in ast.walk(v)}
    bad = [c.value for c in ast.walk(t) if isinstance(c, ast.Constant) and type(c.value) is int and 63000 <= c.value <= 63999 and id(c) not in ok]
    assert not bad, "seeds допуска вне CFG[admit]: %s" % bad


def a_roles_reg(ch):
    m = json.loads((ROOT / "docs/otchety/harj_struct/W12/AG/REG.json").read_text(encoding="utf-8"))
    rows = [(r["id"], r.get("role", "main"), r.get("kind")) for r in m["rows"]]
    assert rows == [("W12-AG1", "main", None), ("W12-AGe", "abl", "retrain"), ("W12-AGp", "ctrl", None), ("W12-AGo", "ctrl", None)], "роли REG.json: %s" % rows
    assert "= S-RCK побитно" in m["rows"][1]["formula"] and "S-RCK побитно" in m["rows"][1]["formula"], "AGe без пометки «= S-RCK побитно»"
    assert ch.k_reg() == [], "k_reg: %s" % ch.k_reg()


def stub(mp, ch, shas=True):
    mp.setattr(ch, "snapshot", lambda *a, **k: {})
    mp.setattr(ch, "syn", lambda cfg: ([], {"null": {}}))
    if shas:
        mp.setattr(ch, "_shas", lambda: {"files": {}, "closure": {}})


def a_admit_order(ch, mp, d):
    stub(mp, ch)
    out, lock, seen = d / "A.json", d / "A.lock", []
    rc = ch.admit(LOCKCFG, out, lock, pre=lambda: seen.append(lock.exists()) or {})
    assert rc == 0 and seen == [True], "замок не существовал к началу расчёта: %s" % seen
    lk, rec = json.loads(lock.read_text(encoding="utf-8")), json.loads(out.read_text(encoding="utf-8"))
    assert lk["v"] == "wag-lock-1" and lk["seeds"]["null"] == [80700, 80701] and rec["v"] == "wag-admit-1" and rec["admitted"] is True
    assert lock.stat().st_mtime_ns <= out.stat().st_mtime_ns and not ch.ADMIT.exists() and not ch.LOCK.exists(), "боевые ADMIT.* появились"


def a_admit_refuse(ch, mp, d):
    stub(mp, ch)
    for i, (lk, rs) in enumerate(((1, 1), (1, 0), (0, 1))):
        out, lock, calls = d / ("o%d.json" % i), d / ("o%d.lock" % i), []
        lk and lock.write_text("L", encoding="utf-8")
        rs and out.write_text("R", encoding="utf-8")
        expect_refuse(lambda: ch.admit(LOCKCFG, out, lock, pre=lambda: calls.append(1) or {}), "повторный допуск (замок %d, результат %d)" % (lk, rs))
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
    expect_refuse(lambda: ch.admit(LOCKCFG, out, lock, pre=lambda: (_ for _ in ()).throw(RuntimeError("расчёт после исключения"))), "повтор после исключения")


def a_admit_unconnected(ch, mp, d):
    stub(mp, ch)
    mp.setattr(ch, "connected", lambda: False)
    mp.setattr(ch, "_pre", lambda: (_ for _ in ()).throw(RuntimeError("расчёт начат без подключения W12/AG")))
    out, lock = d / "U.json", d / "U.lock"
    expect_refuse(lambda: ch.admit(LOCKCFG, out, lock), "допуск без подключения W12/AG")
    assert not lock.exists() and not out.exists()


def a_admit_failure_recorded(ch, mp, d):
    stub(mp, ch)
    rc = ch.admit(LOCKCFG, d / "F.json", d / "F.lock", pre=lambda: {"x": ["провал"]})
    rec = json.loads((d / "F.json").read_text(encoding="utf-8"))
    assert rc == 1 and rec["admitted"] is False and rec["fail"] == {"x": ["провал"]}


def a_lock_content(ch, mp, d):
    """Замок несёт sha 11 файлов (5 модулей + 6 документов) и замыкание импортов + данных (S-RCK, K1, бары)."""
    stub(mp, ch, shas=False)
    out, lock = d / "C.json", d / "C.lock"
    ch.admit(LOCKCFG, out, lock, pre=lambda: {})
    s = json.loads(lock.read_text(encoding="utf-8"))["sha256"]
    f, c = s["files"], s["closure"]
    assert set(s) == {"files", "closure"} and len(f) == 11 and all(len(v) == 64 for v in f.values()) and any(k.endswith("GATES.md") for k in f) and any(k.endswith("wag_chk.py") for k in f)
    for need in ("wag_walk", "wag_model", "wag_data", "wag_syn", "r_walk", "cm_layers"):
        assert len(c.get("models_v2/s18/%s.py" % need, "")) == 64, "замыкание без %s" % need
    for p in (ch.W.RCK, *ch.W.K1_SRC):
        assert len(c.get(str(p.relative_to(ROOT)), "")) == 64, "замыкание без данных %s" % p.name


def a_readonly_main(ch, mp, d):
    w = d / "watch"
    w.mkdir()
    mp.setattr(ch, "snapshot", lambda *a, **k: {p.name: p.read_bytes() for p in sorted(w.iterdir())})
    mp.setattr(ch, "CHECKS", {"x": lambda: (w / "f").write_text("1") and []})
    assert ch.main(["--pre"]) == 1, "--pre записал файл, а rc 0"
    (w / "f").unlink()
    mp.setattr(ch, "CHECKS", {"x": lambda: []})
    assert ch.main(["--pre"]) == 0
    mp.setattr(ch, "syn", lambda cfg: ([], {"null": {}}))
    mp.setattr(ch, "_shas", lambda: {"files": {}, "closure": {}})
    mp.setattr(ch, "connected", lambda: True)
    mp.setattr(ch, "_pre", lambda: {"w": (w / "g").write_text("1") and []})
    assert ch.admit(LOCKCFG, d / "R.json", d / "R.lock") == 1, "допуск записал файл, а rc 0"
    assert json.loads((d / "R.json").read_text(encoding="utf-8"))["read_only"] is False


# ---------------------------------------------------------------- условия A-B8*, A-NZ, A-SH0, A-F на подложенных прогонах


def _stub_null(ch, mp, f_fr, f_l, nan_at=None):
    Fr0 = ch.W.frame()
    act = (pd.DatetimeIndex(Fr0["d"]) >= START)
    good = pd.DataFrame(dict(active=act, F_fr=Fr0["F0"], F=Fr0["F0"], lam=0.01, refit_AG=pd.Timestamp("2021-01-04")))
    badf = good.assign(F=np.nan)
    k = {"run": 0, "q": 0}

    def run_world(Y, var, layers=True):
        i = k["run"]
        k["run"] += 1
        return Fr0, (badf if nan_at == i else good)

    def qlike(Y, F):
        i, pos = divmod(k["q"], 4)
        k["q"] += 1
        return 1.0 + (f_fr(i) if pos == 0 else f_l(i) if pos == 2 else 0.0) / 100.0
    mp.setattr(ch, "run_world", run_world)
    mp.setattr(ch.SY, "qlike", qlike)
    mp.setattr(ch.CL, "layers", lambda x, C, gap: pd.DataFrame({"F": Fr0["F0"]}))


def a_null_conditions(ch, mp):
    """A-B8 — среднее по первым 5 ≤ 0,50 %; A-B8w — по всем 20 ≤ 0,50 %; A-B8L — по всем 20 сопоставимой версии ≤ 0,50 %; граница включена; отдельная реализация > 0,50 — не условие; не конечный F — A-F."""
    lo, hi = 0.1, 0.9

    def run(f_fr, f_l=lambda i: 0.1, nan_at=None):
        _stub_null(ch, mp, f_fr, f_l, nan_at)
        res = {}
        return ch._null(dict(null=NULL20), res), res
    b, res = run(lambda i: lo)
    assert b == [] and abs(res["null"]["b8"] - lo) < 1e-9 and abs(res["null"]["b8L"] - lo) < 1e-9 and res["null"]["n_all"] == 20 and res["null"]["b8_seeds"] == list(NULL20[:5])
    b, _ = run(lambda i: 0.6 if i < 5 else 0.1)
    assert [x.split(":")[0] for x in b] == ["A-B8"], "A-B8 по первым 5 (0,6 %%): %s" % b
    b, _ = run(lambda i: 0.1 if i < 5 else hi)
    assert [x.split(":")[0] for x in b] == ["A-B8w"], "A-B8w по всем 20: %s" % b
    b, _ = run(lambda i: lo, lambda i: 0.6)
    assert [x.split(":")[0] for x in b] == ["A-B8L"], "A-B8L (сопоставимая версия): %s" % b
    b, _ = run(lambda i: 0.4999, lambda i: 0.4999)
    assert b == [], "цена 0,4999 %% допустима: %s" % b
    b, _ = run(lambda i: 0.5001, lambda i: 0.5001)
    assert sorted(x.split(":")[0] for x in b) == ["A-B8", "A-B8L", "A-B8w"], "цена 0,5001 %% — три провала: %s" % b
    mp.setattr(ch, "B8_MAX", 25.0)               # граница ровно на пороге (25,0 представимо точно): допустима (≤)
    b, _ = run(lambda i: 25.0, lambda i: 25.0)
    assert b == [], "цена ровно на пороге допустима (≤): %s" % b
    mp.setattr(ch, "B8_MAX", 0.50)
    b, _ = run(lambda i: 5.0 if i == 17 else 0.0)
    assert b == [], "одна реализация 5 %% при среднем 0,25 %% — не условие: %s" % b
    b, _ = run(lambda i: lo, nan_at=7)
    assert any("не конечен" in x for x in b), "A-F: не конечный F принят"


def _stub_world(ch, mp, scen):
    """run_world подменён: F_fr = F⁰·exp(α·g* + c) для активных дат; scen — {ряд: α | функция(индекс seed) | (α, c)}."""
    Fr0 = ch.W.frame()
    act = (pd.DatetimeIndex(Fr0["d"]) >= START)
    gs = {}
    seeds = {}

    def run_world(Y, var, layers=True):
        k = seeds.setdefault(Y.tobytes(), len(seeds))
        al = scen.get(var, 0.0)
        al = al(k) if callable(al) else al
        al, c = al if isinstance(al, tuple) else (al, 0.0)
        g = gs["g"]
        F = Fr0["F0"] * np.exp(al * g + c)
        if isinstance(scen.get("nan"), str) and scen["nan"] == var:
            F = F.copy()
            F[-1] = np.nan
        return Fr0, pd.DataFrame(dict(active=act, F_fr=F, F=F, lam=0.01, refit_AG=pd.Timestamp("2021-01-04")))
    mp.setattr(ch, "run_world", run_world)
    return gs


def a_world(ch, mp, scen, wn="pos", gen=SY.positive, a_true=SY.A_POS, vars_=("ag1", "agp", "ago"), cond=True):
    gs = _stub_world(ch, mp, scen)
    gs["g"] = SY.truth(ch.W.frame(), a_true)
    res = {}
    seeds = POS5 if wn == "pos" else (80630, 80631)
    return ch._world({wn: seeds}, wn, gen, a_true, vars_, res, cond), res


def a_nz_sh(ch, mp):
    """A-NZ (доля ≥ 0,40 и лучше F⁰) и A-SH0 (min sd-доля ≥ 0,25) — обязательные; A-SH (R²_shape < 0,50) — диагностика; контроли AGp/AGo — не условия; обнуление не проходит."""
    one = dict(ag1=1.0, agp=1.0, ago=1.0)
    b, res = a_world(ch, mp, one)
    assert b == [] and res["pos"]["share_ag1"] > 0.99, "точный оракул не проходит: %s" % b
    b, res = a_world(ch, mp, dict(one, ag1=0.0))
    assert {x.split(":")[0] for x in b} == {"A-NZ", "A-SH0"}, "обнуление механизма (α = 0) не провалило A-NZ и A-SH0: %s" % b
    b, _ = a_world(ch, mp, dict(ag1=1.0, agp=0.0, ago=0.0))
    assert b == [], "нулевые контроли AGp/AGo попали в условия: %s" % b
    lvl = next(c for c in np.linspace(0.01, 0.4, 14) if 0.05 < a_world(ch, mp, dict(one, ag1=(1.0, float(c))))[1]["pos"]["share_ag1"] < 0.35)
    b, res = a_world(ch, mp, dict(one, ag1=(1.0, float(lvl))))
    assert [x.split(":")[0] for x in b] == ["A-NZ"] and res["pos"]["share_ag1"] < 0.40 and res["pos"]["sd_ratio_min"] > 0.99, "доля < 0,40 при sd-доле 1: %s" % b
    b, res = a_world(ch, mp, dict(one, ag1=0.28))
    r = res["pos"]
    assert b == [] and r["share_ag1"] >= 0.4 and r["sd_ratio_min"] >= 0.25 and r["r2_shape"] < 0.5, "R²_shape < 0,50 при доле ≥ 0,40 — диагностика, не условие (%s): %s" % (r, b)
    b, res = a_world(ch, mp, dict(one, ag1=lambda k: 0.2 if k == 2 else 1.0))
    r = res["pos"]
    assert [x.split(":")[0] for x in b] == ["A-SH0"] and r["share_ag1"] >= 0.4 and r["sd_ratio_min"] < 0.25, "min sd-доля < 0,25 не провалила только A-SH0 (%s): %s" % (r, b)


def a_simple_and_finite(ch, mp):
    """Позиционный мир — только диагностика; не конечный F в мире положительного эффекта — A-F."""
    b, res = a_world(ch, mp, dict(ag1=0.0, agp=0.0), "simple", SY.simple, SY.A_SIMPLE, ("ag1", "agp"), False)
    assert b == [] and "simple" in res, "позиционный мир дал условие: %s" % b
    b, _ = a_world(ch, mp, dict(ag1=1.0, agp=1.0, ago=1.0, nan="ag1"))
    assert any("не конечен" in x for x in b), "A-F в положительном мире не сработало: %s" % b


# ---------------------------------------------------------------- честные тесты


def test_card_table_thresholds_seeds_tol():
    a_card_table(CH)
    a_ast_seeds((ROOT / "models_v2/s18/wag_chk.py").read_text(encoding="utf-8"))


def test_ast_catches_admit_seed_outside_cfg():
    with pytest.raises(AssertionError):
        a_ast_seeds((ROOT / "models_v2/s18/wag_chk.py").read_text(encoding="utf-8") + "\nX = 63123\n")


def test_roles_and_reg_ok():
    a_roles_reg(CH)


@pytest.mark.parametrize("f", [a_admit_order, a_admit_refuse, a_admit_exception, a_admit_unconnected, a_admit_failure_recorded, a_lock_content, a_readonly_main], ids=lambda f: f.__name__)
def test_admit_honest(monkeypatch, tmp_path, f):
    f(CH, monkeypatch, tmp_path)


def test_null_conditions_honest(monkeypatch):
    a_null_conditions(CH, monkeypatch)


def test_world_conditions_honest(monkeypatch):
    a_nz_sh(CH, monkeypatch)


def test_simple_world_and_finite_honest(monkeypatch):
    a_simple_and_finite(CH, monkeypatch)


def test_reg_mode_reads_only_and_ok(capsys):
    """`--reg` — проверка читает: rc 0, снимок sha охраняемых файлов до и после равен, боевых выходов нет."""
    before = CH.snapshot()
    assert CH.main(["--reg"]) == 0
    assert CH.snapshot() == before and not CH.ADMIT.exists() and not CH.LOCK.exists() and not CH.W.OUT.exists()
    assert "только чтение" in capsys.readouterr().out
