"""AC-TUNE-T, тестировщик: мутанты правила Н.3 (AC-M7: R или порог выбраны не по объявленному правилу; N.G1) — копии `ac_tune.py` с точечной правкой (`s18_ac_syn_helpers.mutant`, в tmp).
Каждый мутант ловится двумя способами: (1) `derive` на построенных долях даёт ответ, отличный от честного; (2) проверка `ac_tune_chk.check_rules` на боевых таблицах (CSV и ключ листа, чтение) возвращает ошибки.
Мутанты: ddof = 0; знаменатель 1 / ḡ_A вместо ḡ_full; R по прохождению (всегда 16); порог 0,1 / z = 1,96; в ŝd — старая процедура, уровень А, F_fr, S-weak′ (AC-M26); S-null′ в ŝd.
Боевые файлы только читаются (sha до/после проверяются в `test_s18_ac_tune_out.py`)."""
import json

import pytest

import s18_ac_syn_helpers as H
import test_s18_ac_tune_rules as TR

SD = 'for r in rs], ddof=1)) for s in ("mem", "int")}'
SH = 'share(F, gd, s, r, "new") for r in rs]'
MUT = {
    "ddof0": [(SD, 'for r in rs], ddof=0)) for s in ("mem", "int")}', 1)],
    "denom_one": [("/ gd[(scen, lv)]", "/ 1.0", 1)],
    "denom_gA": [("/ gd[(scen, lv)]", '/ gd[(scen, "A")]', 1)],
    "R_by_pass": [("R, flag = pick_R(sh)", "R, flag = 16, False", 1)],
    "thr_0_1": [("pick_R = AT.pick_R", "pick_R = lambda sd, **k: AT.pick_R(sd, **dict(k, thr=0.1))", 1)],
    "z_1_96": [("pick_R = AT.pick_R", "pick_R = lambda sd, **k: AT.pick_R(sd, **dict(k, z=1.96))", 1)],
    "old_proc": [(SH, 'share(F, gd, s, r, "old") for r in rs]', 1)],
    "level_A": [(SH, 'share(F, gd, s, r, "new", "A") for r in rs]', 1)],
    "Ffr": [(SH, 'share(F, gd, s, r, "new", "B", "efr") for r in rs]', 1)],
    "weak_in_sd": [(SD, 'for r in rs], ddof=1)) for s in ("mem", "int", "weak")}', 1)],
    "max_to_min": [("sh = max(sds.values())", "sh = min(sds.values())", 1)],
}
CASES = [(0.1, 0.12), (0.2, 0.1), (0.1, 0.3), (0.3, 0.4), (0.5, 0.45), (0.2, 0.4468), (0.35, 0.05)]


@pytest.fixture(scope="module", autouse=True)
def _env():
    yield
    H.restore()


def case_F(A, B):
    F, _ = TR.build(A, B, noise=0.4)                      # отвлекающие меры имеют большой разброс: мутанты «не та мера» меняют ответ
    uw = H.unit(16, 2)
    for r in range(16):                                    # S-weak′ в данных: честный код его не читает
        F[("weak", r)] = {k: v * (1.0 + 2.0 * uw[r]) for k, v in F[("mem", r)].items()}
    gd = dict(H.GD)
    gd[("weak", "B")] = gd[("weak", "A")] = 0.002
    return F, gd


def answer(mod, A, B):
    F, gd = case_F(A, B)
    t = H.table(mod.derive(F, gd))
    return (round(t["N3.sd_hat"], 12), t["N3.R"], t["N3.flag_high_spread"])


@pytest.mark.parametrize("name", list(MUT))
def test_mutant_changes_derive_answer_on_some_case(name, tmp_path):
    m = H.mutant("ac_tune", MUT[name], tmp_path)
    T = H.tune()
    diff = [c for c in CASES if answer(m, *c) != answer(T, *c)]
    assert diff, "мутант %s не отличим от честного ни на одном случае (№ 184)" % name


def real_inputs():
    T = H.tune()
    import pandas as pd
    df = pd.read_csv(H.CSV_TUNE, dtype=str)
    rows = [(k, float(v), s) for k, v, s in df.itertuples(index=False)]
    cp = json.loads(H.CKPT.read_text(encoding="utf-8"))
    return T.flat_of(rows), T.denoms(cp), cp[T.KEY], {k: v for k, v, _ in rows}


def test_honest_check_rules_passes_on_real_outputs():
    F, gd, key, csv = real_inputs()
    assert H.tune_chk().check_rules(F, gd, key, csv) == []


@pytest.mark.parametrize("name", list(MUT))
def test_check_rules_catches_mutant_on_real_outputs(name, tmp_path, monkeypatch):
    chk = H.tune_chk()
    F, gd, key, csv = real_inputs()
    m = H.mutant("ac_tune", MUT[name], tmp_path)
    if name == "weak_in_sd":
        pytest.skip("S-weak′ нет в боевом CSV (честно): мутант ловится в данных с weak — см. test_mutant_changes_derive_answer_on_some_case")
    monkeypatch.setattr(chk, "T", m)
    bad = chk.check_rules(F, gd, key, csv)
    if name in ("R_by_pass", "thr_0_1", "z_1_96"):
        # боевой ŝd = 0,4305: R = 96 при любом из этих искажений НЕ меняется на реальных данных — ловит их только встроенный известный ответ pick_R (sds), не сверка с CSV
        assert any("pick_R" in b or "мутант" in b or "ŝd" in b for b in bad), bad
    assert bad, "check_rules не поймал мутант %s на боевых выходах" % name


def test_check_rules_catches_tampered_csv_and_key():
    chk = H.tune_chk()
    F, gd, key, csv = real_inputs()
    c2 = dict(csv)
    c2["N3.sd_hat"] = c2["N3.sd_hat"] * 1.01
    assert chk.check_rules(F, gd, key, c2)
    k2 = dict(key, R=64)
    assert chk.check_rules(F, gd, k2, csv)
    k3 = dict(key, rule=dict(key["rule"], thr=0.1))
    assert chk.check_rules(F, gd, k3, csv)
