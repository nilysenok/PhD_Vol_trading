"""W12-RK, скрипт допуска `wrk_chk`: условия допуска = таблица CARD разд. 9, замок до расчёта и единственность (только на путях tmp_path; боевые `ADMIT.json` / `ADMIT.lock` не создаются),
мутанты скрипта (копии исходника), механизм-ноль не проходит A-NZm на боевом проходе, собственные проверки `--pre` автора (слепые места — xfail strict).
Seeds: 82510…82515 (мини-допуск реальным проходом), остальное — подстановка результатов (`fab`, без счёта). Реальной RV нет."""
from __future__ import annotations

import ast
import json
import re

import numpy as np
import pytest

import test_s18_wrk_ver as V
from models_v2.s18 import wrk_chk as CH
from models_v2.s18 import wrk_walk as WW

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")
SRC = (V.ROOT / "models_v2/s18/wrk_chk.py").read_text(encoding="utf-8")
CARD = (V.ROOT / "docs/otchety/harj_struct/W12/RK/CARD.md").read_text(encoding="utf-8")
BATTLE = [V.ROOT / "docs/otchety/harj_struct/W12/RK/ADMIT.json", V.ROOT / "docs/otchety/harj_struct/W12/RK/ADMIT.lock"]
LOCKCFG = dict(null=(82520, 82521), pos=(82522,), simple=(82523,), stress=(82524,))
ADM = dict(null=tuple(range(79000, 79050)), pos=tuple(range(79100, 79120)), simple=tuple(range(79200, 79210)), stress=tuple(range(79300, 79310)))


def card_rows() -> dict:
    return {ln.split("|")[1].strip(): ln for ln in CARD.splitlines() if re.match(r"\| A-[A-Z0-9a-z]+ \|", ln)}


def nums(row: str) -> list:
    return [float(x.replace(",", ".")) for x in re.findall(r"[≤≥] (\d,\d+)", row)]


def a_thresholds(ch):
    r = card_rows()
    assert set(r) >= {"A-B8", "A-B8w", "A-NZ", "A-NZm", "A-SH", "A-SM", "A-JS", "A-F"}
    for k in ("A-B8", "A-B8w", "A-NZ", "A-NZm", "A-SH", "A-SM", "A-F"):
        assert "обязательная" in r[k], "CARD: %s не обязательная" % k
    assert "диагностика" in r["A-JS"]
    got = dict(b8=ch.B8_MAX, nz=ch.NZ_MIN, sh=ch.SH_MIN, sd=ch.SD_MIN, sm=ch.SM_MAX)
    want = dict(b8=nums(r["A-B8"])[0], nz=nums(r["A-NZ"])[0], sh=nums(r["A-SH"])[0], sd=nums(r["A-SH"])[1], sm=nums(r["A-SM"])[0])
    assert nums(r["A-B8w"])[0] == want["b8"] and nums(r["A-NZm"])[0] == want["nz"]
    assert got == want, "порог допуска ≠ CARD разд. 9: %s ≠ %s" % (got, want)
    assert ch.N_B8 == 5 and all(tuple(ch.CFG["admit"][k]) == ADM[k] for k in ADM), "seeds или N_B8 допуска ≠ объявленным (CARD, SEEDS.md)"


# ---------- замок и единственность ----------

def stub(mp, ch, same=True):
    cnt = iter(range(100))
    mp.setattr(ch, "snapshot", (lambda *a, **k: {}) if same else (lambda *a, **k: {"n": next(cnt)}))
    mp.setattr(ch, "syn", lambda cfg, jobs=4: ([], {"null_rk1": {}}))
    mp.setattr(ch, "_shas", lambda: {"files": {}, "closure": {}})


def a_admit_order(ch, mp, d):
    stub(mp, ch)
    out, lock, seen = d / "A.json", d / "A.lock", []
    rc = ch.admit(LOCKCFG, out, lock, pre=lambda: seen.append(lock.exists()) or {})
    assert rc == 0 and seen == [True], "замок не существовал к началу расчёта: %s" % seen
    lk, rec = json.loads(lock.read_text(encoding="utf-8")), json.loads(out.read_text(encoding="utf-8"))
    assert lk["v"] == "wrk-lock-1" and lk["seeds"]["null"] == [82520, 82521] and rec["v"] == "wrk-admit-1" and rec["admitted"] is True and lock.stat().st_mtime_ns <= out.stat().st_mtime_ns


def a_admit_refuse(ch, mp, d):
    stub(mp, ch)
    for i, (lk, rs) in enumerate(((1, 1), (1, 0), (0, 1))):
        out, lock, calls = d / ("o%d.json" % i), d / ("o%d.lock" % i), []
        lk and lock.write_text("L", encoding="utf-8")
        rs and out.write_text("R", encoding="utf-8")
        V.expect_refuse(lambda: ch.admit(LOCKCFG, out, lock, pre=lambda: calls.append(1) or {}), "повторный допуск (замок %d, результат %d)" % (lk, rs))
        assert not calls, "расчёт начат при существующем замке / результате"
        assert (not lk or lock.read_text(encoding="utf-8") == "L") and (not rs or out.read_text(encoding="utf-8") == "R") and lock.exists() == bool(lk) and out.exists() == bool(rs)


def a_admit_exception(ch, mp, d):
    stub(mp, ch)
    out, lock = d / "E.json", d / "E.lock"

    def boom():
        raise RuntimeError("исключение в середине допуска (подложено)")
    with pytest.raises(RuntimeError):
        ch.admit(LOCKCFG, out, lock, pre=boom)
    assert lock.exists() and not out.exists(), "исключение в середине: замок снят или записан результат"
    V.expect_refuse(lambda: ch.admit(LOCKCFG, out, lock, pre=lambda: {}), "повтор после исключения не отказан")


def a_admit_unconnected(ch, mp, d):
    stub(mp, ch)
    mp.setattr(ch, "connected", lambda: False)
    mp.setattr(ch, "_pre", lambda: (_ for _ in ()).throw(AssertionError("расчёт начат без подключения W12/RK")))
    out, lock = d / "U.json", d / "U.lock"
    V.expect_refuse(lambda: ch.admit(LOCKCFG, out, lock), "допуск без подключения не отказан")
    assert not lock.exists() and not out.exists(), "без подключения записан замок или результат"


def a_admit_readonly(ch, mp, d):
    stub(mp, ch, same=False)
    out, lock = d / "R.json", d / "R.lock"
    rc = ch.admit(LOCKCFG, out, lock, pre=lambda: {})
    assert rc == 1 and json.loads(out.read_text(encoding="utf-8"))["admitted"] is False, "выходы изменились за время допуска, а допуск выдан"


def a_admit_fail_recorded(ch, mp, d):
    stub(mp, ch)
    mp.setattr(ch, "syn", lambda cfg, jobs=4: (["A-NZ: проваленное условие"], {}))
    out, lock = d / "F.json", d / "F.lock"
    rc = ch.admit(LOCKCFG, out, lock, pre=lambda: {})
    rec = json.loads(out.read_text(encoding="utf-8"))
    assert rc == 1 and rec["admitted"] is False and rec["fail"].get("syn"), "провал условия не записан / допуск выдан"


ADMITS = (a_admit_order, a_admit_refuse, a_admit_exception, a_admit_unconnected, a_admit_readonly, a_admit_fail_recorded)


def test_admit_honest(tmp_path, monkeypatch):
    a_thresholds(CH)
    for i, f in enumerate(ADMITS):
        monkeypatch.undo()
        (tmp_path / str(i)).mkdir()
        f(CH, monkeypatch, tmp_path / str(i))
    assert not any(p.exists() for p in BATTLE), "боевой ADMIT.* существует"


def test_main_admit_refuses_before_any_calculation_on_existing_lock(tmp_path, monkeypatch):
    """`--admit` (main) на путях tmp: замок есть → отказ до расчёта; ни `_pre`, ни `syn`, ни `snapshot` не вызываются; боевые ADMIT.* не создаются."""
    for name in ("ADMIT", "LOCK"):
        monkeypatch.setattr(CH, name, tmp_path / ("a.json" if name == "ADMIT" else "a.lock"))
    (tmp_path / "a.lock").write_text("L", encoding="utf-8")
    bomb = lambda *a, **k: (_ for _ in ()).throw(AssertionError("расчёт начат"))  # noqa: E731
    for n in ("_pre", "syn", "snapshot"):
        monkeypatch.setattr(CH, n, bomb)
    V.expect_refuse(lambda: CH.main(["--admit"]), "main --admit при существующем замке")
    assert (tmp_path / "a.lock").read_text(encoding="utf-8") == "L" and not (tmp_path / "a.json").exists() and not any(p.exists() for p in BATTLE)


def test_seeds_outside_forbidden_ranges_and_only_cfg_admit_has_79xxx():
    t, ok = ast.parse(SRC), set()
    for n in ast.walk(t):
        if isinstance(n, ast.Assign) and any(isinstance(x, ast.Name) and x.id == "CFG" for x in n.targets):
            for k, v in zip(n.value.keys, n.value.values):
                if k.value == "admit":
                    ok = {id(c) for c in ast.walk(v)}
    ints = [(c.value, id(c) in ok) for c in ast.walk(t) if isinstance(c, ast.Constant) and type(c.value) is int]
    assert not [v for v, inside in ints if 79000 <= v <= 79999 and not inside], "seeds допуска вне CFG[admit]"
    assert not [v for v, _ in ints if 82500 <= v <= 82999], "в wrk_chk использован seed аудит-диапазона (82500…82999)"
    for k in ("smoke", "lock"):
        assert all(75000 <= s <= 75999 for lst in CH.CFG[k].values() for s in lst), "seeds режима %s вне 75000…75999" % k
    assert all(75000 <= s <= 75999 for s in CH.PRE.values())


# ---------- условия допуска ----------

def fab(**ov):
    """Подстановка результатов реализаций (без счёта): базовый набор проходит все условия (A-JS — печать)."""
    o = dict(n5=0.30, nrest=0.20, qFA=1.0, qO=0.80, qOc=0.85, q1=0.90, qa=0.93, r2=0.80, r2_list=None, sdr=0.60, sdr_one=None, simple=0.20, stress=3.0, fin_bad=None)
    o.update(ov)

    def many(world, seeds, jobs):
        out = []
        for i, s in enumerate(seeds):
            fin = not (o["fin_bad"] == world and i == 0)
            if world == "null":
                p = 1 + (o["n5"] if i < 5 else o["nrest"]) / 100
                out.append(dict(seed=s, q=dict(rk1=p, rk1a=p), q_FA=1.0, fin=fin, not_conv=0))
            elif world == "pos":
                out.append(dict(seed=s, q=dict(rk1=o["q1"], rk1a=o["qa"], rk1c=0.95, rk1d=0.91), q_FA=o["qFA"], fin=fin, not_conv=0, q_O=o["qO"], q_Oc=o["qOc"],
                                r2=o["r2_list"][i] if o["r2_list"] else o["r2"], sdr=o["sdr_one"] if (o["sdr_one"] is not None and i == 0) else o["sdr"],
                                sd_d=0.02, small=0.1, gain=0.01, pen=1e-5, alt_start=0.0, alt_estart=0.0))
            elif world == "simple":
                out.append(dict(seed=s, q=dict(rk1=1 + o["simple"] / 100, rk1a=1.0), q_FA=1.0, fin=fin, not_conv=0))
            else:
                out.append(dict(seed=s, q=dict(rk1=1 + o["stress"] / 100, rk1a=1.0), q_FA=1.0, fin=fin, not_conv=0, w_jump=dict(rk1=0.3, rk1a=0.5), w_other=dict(rk1=0.7, rk1a=0.7), n_jump=3))
        return out
    return many


def bad_of(ch, mp, **ov) -> str:
    mp.setattr(ch, "_many", fab(**ov))
    return " | ".join(ch.syn(ch.CFG["admit"], 1)[0])


def a_conditions(ch, mp):
    assert bad_of(ch, mp) == "", "базовый набор не проходит: %s" % bad_of(ch, mp)
    b = bad_of(ch, mp, n5=0.55, nrest=0.0)
    assert "A-B8:" in b and "A-B8w:" not in b, "A-B8: среднее по первым 5 = 0,55 процента не отказано (или отказ A-B8w): %s" % b
    assert bad_of(ch, mp, n5=0.45, nrest=0.0) == "", "A-B8: 0,45 % отказано"
    b = bad_of(ch, mp, n5=0.0, nrest=0.60)
    assert "A-B8w:" in b and "A-B8:" not in b, "A-B8w: среднее по 50 = 0,54 процента не отказано: %s" % b
    b = bad_of(ch, mp, q1=0.93, qa=0.96)
    assert "A-NZ:" in b, "A-NZ: доля 0,35 не отказана"
    b = bad_of(ch, mp, q1=0.90, qa=0.9175)
    assert "A-NZm:" in b and "A-NZ:" not in b, "A-NZm: доля механизма 0,35 не отказана"
    assert "A-NZm:" in bad_of(ch, mp, q1=0.90, qa=0.90), "обнуление механизма (main ≡ abl) проходит A-NZm"
    assert "A-SH:" in bad_of(ch, mp, r2=0.45), "A-SH: R² 0,45 не отказан"
    assert "A-SH:" in bad_of(ch, mp, sdr=0.20), "A-SH: sd-доля 0,20 не отказана"
    assert "A-SH:" not in bad_of(ch, mp, r2_list=[0.1] + [0.8] * 19), "A-SH: R² — среднее по реализациям (одна низкая не отказывает)"
    assert "A-SH:" in bad_of(ch, mp, sdr_one=0.10), "A-SH: sd-доля — минимум по реализациям (одна низкая отказывает)"
    assert "A-SM:" in bad_of(ch, mp, simple=0.55), "A-SM: 0,55 % не отказано"
    assert bad_of(ch, mp, simple=0.45) == "", "A-SM: 0,45 % отказано"
    assert "A-JS" not in bad_of(ch, mp, stress=3.0) and bad_of(ch, mp, stress=3.0) == "", "A-JS — диагностика: не отказ"
    for w in ("null", "pos", "simple", "stress"):
        assert "F не конечен" in bad_of(ch, mp, fin_bad=w), "A-F: %s" % w


def test_conditions_honest(monkeypatch):
    a_conditions(CH, monkeypatch)


MUT = {
    "RK-c01_zamok_posle_rascheta": ([('lock.write_text(json.dumps({"v": "wrk-lock-1"', '(lambda s, **k: None)(json.dumps({"v": "wrk-lock-1"'), ("    bad = (pre or _pre)()", '    bad = (pre or _pre)()\n    lock.write_text("x")')], a_admit_order, "замок"),
    "RK-c02_otkaz_snyat": ([("if out.exists() or lock.exists():", "if False:")], a_admit_refuse, "не отказан"),
    "RK-c03_otkaz_tolko_po_zamku": ([("if out.exists() or lock.exists():", "if lock.exists():")], a_admit_refuse, "не отказан"),
    "RK-c04_bez_podklyucheniya_dopusk_idyot": ([("if pre is None and not connected():", "if False:")], a_admit_unconnected, "не отказан"),
    "RK-c05_zamok_snimaetsya_pri_isklyuchenii": ([("    bad = (pre or _pre)()", "    try:\n        bad = (pre or _pre)()\n    except Exception:\n        lock.unlink()\n        raise")], a_admit_exception, "замок снят"),
    "RK-c06_chtenie_ne_kontroliruetsya": ([("ro = snapshot(out.parent, (out.name, lock.name)) == before", "ro = True")], a_admit_readonly, "допуск выдан"),
    "RK-c07_provaly_ne_blokiruyut_dopusk": ([("ok = ro and not any(bad.values())", "ok = ro")], a_admit_fail_recorded, "допуск выдан"),
    "RK-c08_porog_B8_090": ([("B8_MAX, NZ_MIN, SH_MIN, SD_MIN, SM_MAX, JS_MAX = 0.50,", "B8_MAX, NZ_MIN, SH_MIN, SD_MIN, SM_MAX, JS_MAX = 0.90,")], a_thresholds, "порог"),
    "RK-c09_porog_NZ_030": ([("= 0.50, 0.40, 0.50, 0.25, 0.50, 0.50", "= 0.50, 0.30, 0.50, 0.25, 0.50, 0.50")], a_thresholds, "порог"),
    "RK-c10_porog_SM_090": ([("= 0.50, 0.40, 0.50, 0.25, 0.50, 0.50", "= 0.50, 0.40, 0.50, 0.25, 0.90, 0.50")], a_thresholds, "порог"),
    "RK-c11_B8w_ne_uslovie": ([('bad += [] if rr["mean_all"] <= B8_MAX else ["A-B8w: %.3f %% > %.2f %%" % (rr["mean_all"], B8_MAX)]', "pass")], a_conditions, "A-B8w"),
    "RK-c12_B8_snyato": ([('bad += [] if rr["b8"] <= B8_MAX else ["A-B8: %.3f %% > %.2f %%" % (rr["b8"], B8_MAX)]', "pass")], a_conditions, "A-B8"),
    "RK-c13_B8_po_vsem_50": ([("b8=float(c[:nb].mean())", "b8=float(c.mean())")], a_conditions, "A-B8"),
    "RK-c15_NZ_nestrogoe_porog_net": ([("sh >= NZ_MIN and m[\"rk1\"] < mF", "sh > 0.0 and m[\"rk1\"] < mF")], a_conditions, "A-NZ"),
    "RK-c16_NZm_snyato": ([('bad += [] if shm >= NZ_MIN else ["A-NZm: доля механизма %.3f < %.2f" % (shm, NZ_MIN)]', "pass")], a_conditions, "A-NZm"),
    "RK-c17_NZm_chislitel_ot_FA": ([('(m["rk1a"] - m["rk1"]) / (mOc - mO)', '(mF - m["rk1"]) / (mOc - mO)')], a_conditions, "A-NZm"),
    "RK-c18_SH_R2_po_minimumu": ([('r2, sdr = float(np.mean([r["r2"] for r in P])),', 'r2, sdr = float(np.min([r["r2"] for r in P])),')], a_conditions, "A-SH"),
    "RK-c19_SH_sd_po_srednemu": ([('float(np.min([r["sdr"] for r in P]))', 'float(np.mean([r["sdr"] for r in P]))')], a_conditions, "A-SH"),
    "RK-c20_SH_bez_sd_doli": ([("r2 >= SH_MIN and sdr >= SD_MIN", "r2 >= SH_MIN")], a_conditions, "A-SH"),
    "RK-c21_SM_ne_uslovie": ([('        if w == "simple":           # A-JS', '        if False:           # A-JS')], a_conditions, "A-SM"),
    "RK-c22_JS_obyazatelnoe": ([('        if w == "simple":           # A-JS', '        if True:           # A-JS')], a_conditions, "A-JS"),
    "RK-c23_AF_ne_uslovie": ([('bad += ["F не конечен или ≤ 0 (%s, seed %d)" % (w, r["seed"]) for w, rs in R.items() for r in rs if not r["fin"]]', "pass")], a_conditions, "F не конечен"),
}


@pytest.mark.parametrize("k", list(MUT), ids=list(MUT))
def test_chk_mutant_caught(tmp_path, monkeypatch, k):
    pairs, chk, why = MUT[k]
    ch = V.mutant(tmp_path, "wrk_chk", pairs)
    (tmp_path / "d").mkdir()
    with pytest.raises(AssertionError) as ei:
        chk(ch, monkeypatch, tmp_path / "d") if chk in ADMITS else (chk(ch) if chk is a_thresholds else chk(ch, monkeypatch))
    assert why in str(ei.value), "поймана не по своей причине: %s" % str(ei.value)[:140]


def test_chk_control_copy_clean(tmp_path, monkeypatch):
    ch = V.mutant(tmp_path, "wrk_chk", [], "ctl")
    a_thresholds(ch)
    a_conditions(ch, monkeypatch)
    for i, f in enumerate(ADMITS):
        monkeypatch.undo()
        (tmp_path / str(i)).mkdir()
        f(ch, monkeypatch, tmp_path / str(i))


# ---------- боевой проход в допуске: механизм-ноль ----------

MINI = dict(null=(82510, 82511), pos=(82512, 82513), simple=(82514,), stress=(82515,))


def mini_syn(mp, km=None):
    mp.setattr(CH, "_C", {"F": V.F0()})
    V.restrict(mp, WW, V.sel(30, 31))
    if km is not None:
        mp.setattr(WW, "KM", km)
    return CH.syn(MINI, 1)


def test_mechanism_zeroed_fails_NZm_on_real_walk(tmp_path, monkeypatch):
    """Обнуление механизма (Σ-подгонка возвращает точку abl) на боевом проходе: main ≡ abl побитно, доля механизма ровно 0, A-NZm отказывает; без обнуления доля ≠ 0."""
    bad_h, res_h = mini_syn(monkeypatch)
    monkeypatch.undo()
    km = V.mutant(tmp_path, "wrk_model", [("x, v, j, vals, ok = _best(fun, starts, bounds + [W_BOUND] * (len(s0) - nl))", "x, v, j, vals, ok = s0, fun(s0), 0, [fun(s0)], [True]")])
    bad_m, res_m = mini_syn(monkeypatch, km)
    assert res_m["pos"]["share_mech"] == 0.0 and any("A-NZm:" in b for b in bad_m), "механизм-ноль: доля механизма %r, отказ A-NZm: %s" % (res_m["pos"]["share_mech"], bad_m)
    assert res_h["pos"]["share_mech"] != 0.0, "честный main ≡ abl: проверка слепа"


# ---------- собственные проверки --pre автора ----------

def test_pre_grad_sees_detached_autodiff(tmp_path):
    pytest.importorskip("torch")
    for old, new in (("Kg = P0 * (Hv @ Si)", "Kg = (P0 * (Hv @ Si)).detach()"), ("m, P = m0 + P0 / S * e1, P0 - P0 * P0 / S", "m, P = m0 + (P0 / S).detach() * e1, P0 - P0 * P0 / S"),
                     ("(KM.LAM_W * (w ** 2).sum() if which == \"sig\" else 0.0)", "(KM.LAM_W * (w.detach() ** 2).sum() if which == \"sig\" else 0.0)")):
        ch = V.mutant(tmp_path, "wrk_chk", [(old, new)], "d")
        ch._C["F"] = V.F0()
        assert ch.k_grad(), "k_grad не видит detach (%s)" % old[:30]


def test_pre_kf_sees_filter_mutants(tmp_path, monkeypatch):
    monkeypatch.setattr(CH, "_C", {"F": V.F0()})
    assert CH.k_kf() == []
    for old, new in (("if i == 0 or brk[i]:", "if i == 0:"), ("m0 = c + al * m_prev + ga * s_prev", "m0 = c + al * m_prev - ga * s_prev"), ("P_ = al * al * P_prev + q", "P_ = al * P_prev + q")):
        monkeypatch.setattr(CH, "KM", V.mutant(tmp_path, "wrk_model", [(old, new)], "k"))
        assert CH.k_kf(), "k_kf не видит мутант фильтра %s" % old
        monkeypatch.undo()
        monkeypatch.setattr(CH, "_C", {"F": V.F0()})


@pytest.mark.xfail(strict=True, reason="слепое место --pre (классы № 195–197): φ дня t⁺ из склада K (`wrk_walk.phi_of`) нигде не сверяется с независимой формулой — `k_inputs` проверяет только конечность φ, "
                   "`k_pit` портит уже готовый `Ds['phi']`, `k_nest` / `k_known` берут φ генератора. Мутант «среднее z2 за 4 сессии вместо 5» (и «лаг на сессию») проходит весь `--pre`; "
                   "ловится только known-answer тестами тестировщика `test_s18_wrk_known.py::test_phi_of_known_answer_and_no_future`")
def test_pre_inputs_blind_to_phi_window(tmp_path, monkeypatch):
    monkeypatch.setattr(CH, "_C", {"F": V.F0()})
    assert SRC.count("phi_of(") == 1, "phi_of вызывается в wrk_chk не только в k_inputs — проверить аргумент слепоты заново"
    monkeypatch.setattr(CH, "WW", V.mutant(tmp_path, "wrk_walk", [("for j in range(NZ5)]", "for j in range(NZ5 - 1)]")], "phi"))
    assert CH.k_inputs(), "собственные проверки --pre не видят мутант окна φ"


@pytest.mark.xfail(strict=True, reason="слепое место --pre (класс № 195): диагностические колонки `w_rv`, `k_common`, `m_prior`, `P_prior` (разрез разд. 9а карточки, печать A-JS) не сверяются никаким шагом `--pre`: "
                   "k_nest / k_pit читают только F, lnF, Pp. Мутант «w_rv ↔ k_common перепутаны в assemble» проходит k_nest; ловится только `test_s18_wrk_run.py::test_walk_mutant_caught[RK-w16…]`")
def test_pre_nest_blind_to_diagnostic_columns(tmp_path, monkeypatch):
    monkeypatch.setattr(CH, "_C", {"F": V.F0()})
    wm = V.mutant(tmp_path, "wrk_walk", [('= r["mp"], r["Pp"], r["wrv"], r["kc"]', '= r["mp"], r["Pp"], r["kc"], r["wrv"]')], "cols")
    V.restrict(monkeypatch, wm, V.sel(0, 1, 2))
    monkeypatch.setattr(CH, "WW", wm)
    assert CH.k_nest(), "собственные проверки --pre не видят перепутанные диагностические колонки"
