"""S-TA-DOC, тестировщик: мутации TA-M15 — «согласованные» (таблица DEC / STATS и sha в ключе S.TA.eval подменены согласованно, отчёт пересобран
генератором) и числовые (№ 125): ловить обязана сверка с Δ и p, а не хэш (№ 182 б). Только копии в tmp_path; каждая даёт непустой `ta_doc.check`.
Формулировки в тексте отчёта, первая строка, AMD, запреты, `--check` пишет — test_s18_ta_doc_mut2.py."""
from tests import s18_ta_doc_helpers as H
from tests.s18_ta_doc_mut_helpers import consistent, cp, flags, set_dec  # noqa: F401  (cp — фикстура)


def test_baseline_copy_with_generator_report_is_clean(cp):
    rep, ck = cp
    assert flags(rep, ck) == []                                   # без мутации замечаний нет: мутанты ниже не ловятся «по умолчанию»


def test_mut_yes_with_dec3_consistent_sha_caught(cp):
    rep, ck = cp
    set_dec(rep, ck, "TA-DEC-3", "да")
    assert any("TA-DEC" in f or "да" in f for f in flags(rep, ck))   # «да» не при TA-DEC-1 (TA-M15)


def test_mut_yes_with_dec1_but_h_ta1_false_consistent_sha_caught(cp):
    rep, ck = cp
    set_dec(rep, ck, "TA-DEC-1", "да")
    assert flags(rep, ck)                                         # код решения сверяется с H-TA1…H-TA4 / LVL / наборами, не только с собой


def test_mut_dec_changed_without_answer_consistent_sha_caught(cp):
    rep, ck = cp
    set_dec(rep, ck, "TA-DEC-3", "нет")
    assert flags(rep, ck)                                         # TA-DEC-3 при ¬H-TA1: код не выводится из условий


def test_mut_h_ta1_flipped_in_dec_at_consistent_sha_caught(cp):
    rep, ck = cp
    d0 = H.delta(rep, "S-RCK")
    consistent(rep, ck, "S_TA_DEC.csv", lambda r: r["id"] == "H-TA1", {"value": repr(-abs(d0)), "passed": "True"})
    assert flags(rep, ck)                                         # Δ и passed H-TA1 ≠ таблице TABLE


def test_mut_confirmed_at_p_holm_02_consistent_sha_caught(cp):
    rep, ck = cp
    consistent(rep, ck, "S_TA_STATS.csv", lambda r: r["kind"] == "main" and r["base"] == "S-TAX", {"p_holm_N": "0.2", "verdict": "лучше S-TAX; подтверждено"})
    assert flags(rep, ck)                                         # «подтверждено» при p Холма 0,2 ≥ 0,05 (TA-M15)


def test_mut_confirmed_at_p_spa_ge_005_consistent_sha_caught(cp):
    rep, ck = cp
    consistent(rep, ck, "S_TA_STATS.csv", lambda r: r["kind"] == "main" and r["base"] == "S-TAX", {"p_holm_N": "0.01", "verdict": "лучше S-TAX; подтверждено"})
    assert flags(rep, ck)                                         # p Холма < 0,05, но p SPA 0,18: подтверждение требует обоих


def test_mut_verdict_text_only_in_stats_consistent_sha_caught(cp):
    rep, ck = cp
    consistent(rep, ck, "S_TA_STATS.csv", lambda r: r["kind"] == "main" and r["base"] == "S-RCK", {"verdict": "лучше S-RCK; подтверждено"})
    assert flags(rep, ck)                                         # «лучше» при Δ ≥ 0 в таблице, согласованный sha


def test_mut_eval_key_answer_or_decision_changed_caught(cp):
    rep, ck = cp
    j = H.load(ck)
    j["S.TA.eval"]["answer"] = "да"
    H.dump(ck, j)
    assert flags(rep, ck)
    j["S.TA.eval"]["answer"], j["S.TA.eval"]["decision"] = "нет", "TA-DEC-3"
    H.dump(ck, j)
    assert flags(rep, ck)


def test_mut_number_in_report_caught(cp):
    rep, ck = cp
    d0 = H.delta(rep, "S-RCK")

    def bump(s):
        for m in H.NUM.finditer(s):
            if H.matches(m.group(), [d0]) and len(m.group().split(",")[-1].split(".")[-1]) >= 3:
                x = m.group()
                return s[:m.start()] + x[:-1] + str((int(x[-1]) + 1) % 10) + s[m.end():]
        raise AssertionError("Δ к S-RCK не найдена в тексте")
    H.edit(rep / H.REPORT, bump)
    assert flags(rep, ck)                                         # № 125


def test_mut_number_in_csv_not_resynced_caught(cp):
    rep, ck = cp
    H.edit(rep / "S_TA_TABLE.csv", lambda s: s.replace("0.0484937779123", "0.0584937779123", 1))
    assert flags(rep, ck)


def test_mut_number_in_csv_resynced_caught(cp):
    rep, ck = cp
    H.edit(rep / "S_TA_TABLE.csv", lambda s: s.replace("0.0484937779123", "0.0584937779123", 1))
    H.resync(rep, ck)
    assert flags(rep, ck)                                         # отчёт ≠ пересборке из изменённой таблицы; Δ ≠ qlike
