"""W2-INFRA-T, мутации на копиях `w1_reg.py`, `w1_reg_w2.py`, `w1_guard.py`, `w1_queue.py` через `W1_MUT_DIR` (Ж-275): N W2 = база + строки; W1-база вместо W2; волна не сброшена; G принят без `--wave`;
правила rmax / резерва / плана; ключ и plan_sha256; охрана W1 в снимке W2. `tests/test_s18_w2_infra_reg.py` и `_gq.py` запускаются подпроцессом и обязаны упасть на названных тестах (FAILED или ERROR);
честная копия — rc 0 (№ 184). Мутация «волна не сброшена после теста» — в самом наборе: `W2T_NO_RESET=1` отключает сброс в фикстуре. Основное дерево не правится."""
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
S18 = ROOT / "models_v2/s18"
TESTS = ["tests/test_s18_w2_infra_reg.py", "tests/test_s18_w2_infra_gq.py", "tests/test_s18_w2_infra_man.py", "tests/test_s18_w2_infra_w3.py", "tests/test_s18_w2_infra_w4.py", "tests/test_s18_w2_infra_w5.py", "tests/test_s18_w2_infra_w6.py", "tests/test_s18_w2_infra_w7.py", "tests/test_s18_w2_infra_w8.py", "tests/test_s18_w2_infra_w9.py", "tests/test_s18_w2_infra_w10.py", "tests/test_s18_w2_infra_w11.py", "tests/test_s18_w2_infra_w12.py", "tests/test_s18_w2_infra_w13.py", "tests/test_s18_w2_infra_w14.py", "tests/test_s18_w2_infra_w15.py"]
W3T = ""
W15T = "w15.py::"
MAN = "test_manifest_refusals"
SCRATCH = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/55c27e01-73e8-4f18-a10e-aca82b29b6bd/scratchpad/w2_mut")
ISO = "ERROR tests/"       # фикстура _wave_isolation падает на setup: строка ERROR с именем теста
KNOWN, _ISO, RES, RMAX, CAN = "test_known_answer_n_from_plan_line", "_wave_isolation", "test_reserve_boundaries_sum_of_all_s_w2", "test_rows_over_rmax_refused_before_write", "test_zz_canary"
PLAN_RET = '    return v["base_n"] + v["res"], v["base_n"], v["base_nw"] + v["res_w"], v["base_nw"], v["rmax"], v["res"]\n'
W1_BRANCH = "        TEAMS, DOCS, OUT, PLAN, W1_BASE_N, W1_BASE_NW, W1_RES, W1_RES_W, W1_RMAX = _W1\n"
GUARD_OWN = '    if x in "GHIJ":\n        return ("W2/" + x) in text or ("w2/" + x.lower()) in text\n'
W2F, REGF, GF, QF = "w1_reg_w2.py", "w1_reg.py", "w1_guard.py", "w1_queue.py"
# W12-INFRA: чужие модули той же волны — по префиксу `w<id>_` остальных команд волны (идентификаторы из 1–2 букв); мутант «только A…F» слеп к волнам ≥ W2
FOREIGN = 'any(m.startswith("w%s_" % o.lower()) for o in next((tuple(t) for t in WAVE_TEAMS.values() if x in tuple(t)), tuple("ABCDEF")) if o != x)'
FOREIGN_NO_US = FOREIGN.replace('"w%s_"', '"w%s"')      # префикс без подчёркивания: `wmeta_util` принят за модуль команды ME
FOREIGN_W1 ='any(m.startswith("w%s_" % o.lower()) for o in tuple("ABCDEF") if o != x)'
LATER = 'LATER_TEAMS = tuple(i for w, t in WAVE_TEAMS.items() if w != "W2" for i in tuple(t))'
SUBSTR_LIST_WAVE = 'if team in tuple(t)), "W0")'
SUBSTR_OWN = 'if x in tuple(t)), None)'

MUTANTS = {
    "HONEST": ([], [], {}),
    # N: база + строки; W1-база вместо W2
    "N1_n_is_base_plus_rows": ([(W2F, "    return n, nb, nw, wb\n", "    return nb + rows, nb, wb + 2 * rows, wb\n", 1)], [KNOWN, "test_n_is_the_same_for_all_teams"], {}),
    "N2_w1_base_instead_of_w2": ([(W2F, PLAN_RET, '    return 885 + v["res"], 885, 3475 + v["res_w"], 3475, v["rmax"], v["res"]\n', 1)], [KNOWN, "test_n_is_the_same_for_all_teams"], {}),
    "N3_res_taken_from_w1": ([(W2F, PLAN_RET, '    return v["base_n"] + 48, v["base_n"], v["base_nw"] + 96, v["base_nw"], v["rmax"], v["res"]\n', 1)], [KNOWN], {}),
    "N4_n_wide_without_res_w": ([(W2F, PLAN_RET, '    return v["base_n"] + v["res"], v["base_n"], v["base_nw"], v["base_nw"], v["rmax"], v["res"]\n', 1)], [KNOWN], {}),
    "N5_s_rr_base_required": ([(W2F, "    n, nb, nw, wb, rmax, res = plan_n(plan, wave)\n", '    n, nb, nw, wb, rmax, res = plan_n(plan, wave)\n    assert cp["S.RR.registered"]["n"] == 885\n', 1)], ["test_w2_does_not_need_s_rr"], {}),
    # база волны W2 в CHECKPOINT (ключи S.W1.* = 933 / 3571, чужих выше базы нет)
    "B1_base_check_dropped": ([(W2F, '    if not prev or any((k.get("n"), k.get("n_wide")) != exp for k in prev) or any(', "    if False and any(", 1)], ["test_base_of_wave_checked_in_checkpoint_before_write"], {}),
    "B2_no_w1_key_allowed": ([(W2F, '    if not prev or any((k.get("n")', '    if any((k.get("n")', 1)], ["test_base_of_wave_checked_in_checkpoint_before_write[no_w1_key]"], {}),
    "B3_key_above_base_ignored": ([(W2F, 'isinstance(k, dict) and (k.get("n", 0) > nb or k.get("n_wide", 0) > wb)', "False", 1)], ["test_base_of_wave_checked_in_checkpoint_before_write[other_key_n_above]", "test_base_of_wave_checked_in_checkpoint_before_write[other_key_wide_above]"], {}),
    "B4_w2_keys_not_excluded_from_above_base": ([(W2F, " and not a.startswith(own)):", "):", 1)], ["test_base_check_ignores_other_w2_keys", "test_n_is_the_same_for_all_teams"], {}),
    "B5_w1_key_n_not_compared": ([(W2F, 'any((k.get("n"), k.get("n_wide")) != exp for k in prev)', "False", 1)], ["test_base_of_wave_checked_in_checkpoint_before_write[w1_key_n_885]", "test_base_of_wave_checked_in_checkpoint_before_write[w1_key_wide_3475]"], {}),
    # W3, команда M: поля main (abl, abl1, amp, amp_form)
    "Y1_amp_bounds_inclusive": ([(W2F, "0 < a < 1", "0 <= a <= 1", 1)], [MAN.replace("manifest", "m_manifest") + "[amp_zero]", MAN.replace("manifest", "m_manifest") + "[amp_one]"], {}),
    "Y2_amp_pit_not_allowed": ([(W2F, ' or a == "pit")', ")", 1)], ["test_known_m_main_fields"], {}),
    "Y3_amp_any_string": ([(W2F, ' or a == "pit")', " or isinstance(a, str))", 1)], [MAN.replace("manifest", "m_manifest") + "[amp_string]", MAN.replace("manifest", "m_manifest") + "[amp_pit_upper]"], {}),
    "Y4_form_not_checked": ([(W2F, '    if r["amp_form"] not in ("geo", "lin"):', "    if False:", 1)], [MAN.replace("manifest", "m_manifest") + "[form_unknown]", MAN.replace("manifest", "m_manifest") + "[form_empty]"], {}),
    "Y5_abl_equal_allowed": ([(W2F, ' or r["abl"] == r["abl1"]:', ":", 1)], [MAN.replace("manifest", "m_manifest") + "[abl_equals_abl1]"], {}),
    "Y6_abl_not_archive_allowed": ([(W2F, 'or r[k] not in ARCHIVE for k in ("abl", "abl1"))', "for k in ())", 1)], [MAN.replace("manifest", "m_manifest") + "[abl_not_archive]", MAN.replace("manifest", "m_manifest") + "[abl_not_str]"], {}),
    "Y7_required_fields_not_checked": ([(W2F, "    if any(k not in r for k in M_OPT):", "    if False:", 1)], [MAN.replace("manifest", "m_manifest") + "[missing_amp]", MAN.replace("manifest", "m_manifest") + "[no_fields_at_all]"], {}),
    "Y8_fields_allowed_outside_main": ([(W2F, "    if any(k in r for r in rows if r not in mains for k in M_OPT):", "    if False:", 1)], [MAN.replace("manifest", "m_manifest") + "[fields_on_ctrl]"], {}),
    "Y9_m_fields_allowed_for_k_l_n": ([(W2F, 'set(M_OPT) if team == "M" else set()', 'set(M_OPT) if team in "KLMN" else set()', 1)], [MAN.replace("manifest", "m_manifest") + "[k_with_m_fields]", MAN.replace("manifest", "m_manifest") + "[n_with_m_fields]"], {}),
    # волна W4 (команда O), обобщённая таблица WAVE_TEAMS
    "Z1_w4_base_from_w2_keys": ([(W2F, 'PREV = {w: "S.W%d." % (int(w[1:]) - 1) for w in WAVE_TEAMS}', 'PREV = {w: "S.W2." for w in WAVE_TEAMS}', 1)], ["test_known_answer_n_from_w4_line"], {}),
    "Z2_snapshot_guards_only_previous_wave": ([(GF, 'if int(w[1:]) < k]', "if int(w[1:]) == k - 1]", 1)], ["test_snapshot_w4_guards_w1_w2_w3"], {}),
    "Z3_snapshot_includes_own_wave": ([(GF, 'if int(w[1:]) < k]', "if int(w[1:]) <= k]", 1)], ["test_snapshot_w4_guards_w1_w2_w3", "test_compare_w4_catches_changes"], {}),
    "Z4_table_w4_has_extra_team": ([(W2F, '"W4": "O"', '"W4": "OP"', 1)], ["w4.py::test_wave_cfg_and_table", "w5.py::test_wave_cfg_and_table"], {}),      # якорь только на запись волны, без соседей и `}`: не зависит от того, какая волна последняя
    "Z5_wave_cfg_plan_name_fixed": ([(W2F, 'd / ("%s_STAT_PLAN.md" % wave)', 'd / "W2_STAT_PLAN.md"', 1)], ["test_wave_cfg_and_table"], {}),
    "Z6_wave_cfg_out_dir_fixed": ([(W2F, 'ROOT / "data/regen/harj_struct" / wave,', 'ROOT / "data/regen/harj_struct" / "W2",', 1)], ["test_wave_cfg_and_table"], {}),
    "Z7_guard_own_path_by_table_dropped": ([(GF, '    if w:\n        return ("%s/%s" % (w, x))', '    if False:\n        return ("%s/%s" % (w, x))', 1)], ["test_guard_scan_w4_paths_and_imports"], {}),
    # волна W5 (команда P), таблица WAVE_TEAMS: W5 последняя строка
    "W5a_table_w5_has_extra_team": ([(W2F, '"W5": "P"', '"W5": "PQ"', 1)], ["w5.py::test_wave_cfg_and_table", "w5.py::test_known_answer_n_from_w5_line"], {}),
    "W5b_base_from_w3_keys": ([(W2F, 'PREV = {w: "S.W%d." % (int(w[1:]) - 1) for w in WAVE_TEAMS}', 'PREV = {w: "S.W%d." % (int(w[1:]) - (2 if w == "W5" else 1)) for w in WAVE_TEAMS}', 1)],
                              ["w5.py::test_wave_cfg_and_table", "w5.py::test_known_answer_n_from_w5_line"], {}),
    "W5c_rmax_not_enforced": ([(W2F, "    if not 1 <= rows <= rmax:", '    if not 1 <= rows <= (rmax if wave != "W5" else 99):', 1)], ["w5.py::test_rmax_refused_independently_of_reserve"], {}),
    "W5d_reserve_ignores_other_w5_keys": ([(W2F, "    if used + rows > res:", '    if used + rows > res and wave != "W5":', 1)], ["w5.py::test_rmax_6_and_reserve_6_sum_over_all_s_w5[4-3-False]", "w5.py::test_rmax_6_and_reserve_6_sum_over_all_s_w5[1-6-False]"], {}),
    "W5e_plan_without_rmax_allowed": ([(W2F, '    if not m or set(kv) != KEYS:', '    if not m or (set(kv) != KEYS and wave != "W5"):', 1)], ["w5.py::test_w5_plan_without_valid_line_refuses_and_wave_stays"], {}),
    "W5f_rmax_over_res_allowed": ([(W2F, '    if min(v.values()) < 1 or v["rmax"] > v["res"]:', '    if min(v.values()) < 1 or (v["rmax"] > v["res"] and wave != "W5"):', 1)], ["w5.py::test_w5_plan_without_valid_line_refuses_and_wave_stays"], {}),
    "W5g_snapshot_w5_includes_own_wave": ([(GF, 'if int(w[1:]) < k]', "if int(w[1:]) <= k]", 1)], ["w5.py::test_snapshot_w5_guards_w1_to_w4", "w5.py::test_compare_w5_catches_changes_in_w1_to_w4_results_but_not_own_dir"], {}),
    "W5h_snapshot_w5_without_wo_modules": ([(GF, '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w]))', '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w] if w != "W4"))', 1)],
                                          ["w5.py::test_snapshot_w5_guards_w1_to_w4", "w5.py::test_compare_w5_catches_change_in_wo_module"], {}),
    "W5i_guard_own_path_dropped": ([(GF, '    if w:\n        return ("%s/%s" % (w, x))', '    if False:\n        return ("%s/%s" % (w, x))', 1)], ["w5.py::test_guard_scan_w5_paths_and_imports"], {}),
    "W5j_guard_foreign_import_regex_w1": ([(GF, FOREIGN, FOREIGN_W1, 1)], ["w5.py::test_guard_foreign_import_filter_for_w5_team_via_patched_table"], {}),
    "W5k_guard_team_p_any_wave": ([(GF, 'tm = "ABCDEF" if wave == "W1" else WAVE_TEAMS[wave]', 'tm = "ABCDEF" if wave == "W1" else "OP"', 1)], ["w5.py::test_guard_team_p_only_with_wave_w5"], {}),
    "W5l_queue_p_without_wave": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in "".join(WAVE_TEAMS.values())', 1)], ["w5.py::test_queue_p_only_with_wave_w5_and_o_refused_in_w5"], {}),
    "W5m_queue_o_allowed_in_w5": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in (WAVE_TEAMS.get(wave, "") + ("O" if wave == "W5" else ""))', 1)], ["w5.py::test_queue_p_only_with_wave_w5_and_o_refused_in_w5"], {}),
    # волна W6 (команда Q); якоря не зависят от того, какая волна последняя
    "W6a_table_w6_has_extra_team": ([(W2F, '"W6": "Q"', '"W6": "PQ"', 1)], ["w6.py::test_wave_cfg_and_table", "w6.py::test_known_answer_n_from_w6_line_key_and_plan_sha"], {}),
    "W6b_base_from_w4_keys": ([(W2F, 'PREV = {w: "S.W%d." % (int(w[1:]) - 1) for w in WAVE_TEAMS}', 'PREV = {w: "S.W%d." % (int(w[1:]) - (2 if w == "W6" else 1)) for w in WAVE_TEAMS}', 1)], ["w6.py::test_wave_cfg_and_table", "w6.py::test_known_answer_n_from_w6_line_key_and_plan_sha"], {}),
    "W6c_rmax_not_enforced": ([(W2F, "    if not 1 <= rows <= rmax:", '    if not 1 <= rows <= (rmax if wave != "W6" else 99):', 1)], ["w6.py::test_rmax_4_and_reserve_6_sum_over_all_s_w6[5-0-False]"], {}),
    "W6d_reserve_ignores_other_w6_keys": ([(W2F, "    if used + rows > res:", '    if used + rows > res and wave != "W6":', 1)], ["w6.py::test_rmax_4_and_reserve_6_sum_over_all_s_w6[4-3-False]"], {}),
    "W6e_rmax_over_res_allowed": ([(W2F, '    if min(v.values()) < 1 or v["rmax"] > v["res"]:', '    if min(v.values()) < 1 or (v["rmax"] > v["res"] and wave != "W6"):', 1)], ["w6.py::test_w6_plan_without_valid_line_refuses_and_wave_stays"], {}),
    "W6f_snapshot_w6_includes_own_wave": ([(GF, 'if int(w[1:]) < k]', "if int(w[1:]) <= k]", 1)], ["w6.py::test_snapshot_w6_guards_w1_to_w5_incl_wp_modules_but_not_own_wave", "w6.py::test_compare_w6_catches_changes_in_w1_to_w5_but_not_own_dir"], {}),
    "W6g_snapshot_w6_without_wp_modules": ([(GF, '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w]))', '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w] if w != "W5"))', 1)], ["w6.py::test_snapshot_w6_guards_w1_to_w5_incl_wp_modules_but_not_own_wave", "w6.py::test_compare_w6_catches_change_in_wp_module_not_wq"], {}),
    "W6h_queue_q_without_wave": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in "".join(WAVE_TEAMS.values())', 1)], ["w6.py::test_queue_q_only_with_wave_w6"], {}),
    "W6i_queue_p_allowed_in_w6": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in (WAVE_TEAMS.get(wave, "") + ("P" if wave == "W6" else ""))', 1)], ["w6.py::test_queue_q_only_with_wave_w6"], {}),
    # волна W7 (команда R); якоря не зависят от того, какая волна последняя
    "W7a_table_w7_has_extra_team": ([(W2F, '"W7": "R"', '"W7": "QR"', 1)], ["w7.py::test_wave_cfg_and_table", "w7.py::test_known_answer_n_from_w7_line_key_and_plan_sha"], {}),
    "W7b_base_from_w5_keys": ([(W2F, 'PREV = {w: "S.W%d." % (int(w[1:]) - 1) for w in WAVE_TEAMS}', 'PREV = {w: "S.W%d." % (int(w[1:]) - (2 if w == "W7" else 1)) for w in WAVE_TEAMS}', 1)], ["w7.py::test_wave_cfg_and_table", "w7.py::test_known_answer_n_from_w7_line_key_and_plan_sha"], {}),
    "W7c_rmax_not_enforced": ([(W2F, "    if not 1 <= rows <= rmax:", '    if not 1 <= rows <= (rmax if wave != "W7" else 99):', 1)], ["w7.py::test_rmax_1_and_reserve_sum_over_all_s_w7[2-0-False]"], {}),
    "W7d_reserve_ignores_other_w7_keys": ([(W2F, "    if used + rows > res:", '    if used + rows > res and wave != "W7":', 1)], ["w7.py::test_rmax_1_and_reserve_sum_over_all_s_w7[1-2-False]"], {}),
    "W7e_rmax_over_res_allowed": ([(W2F, '    if min(v.values()) < 1 or v["rmax"] > v["res"]:', '    if min(v.values()) < 1 or (v["rmax"] > v["res"] and wave != "W7"):', 1)], ["w7.py::test_w7_plan_without_valid_line_refuses_and_wave_stays"], {}),
    "W7f_snapshot_w7_includes_own_wave": ([(GF, 'if int(w[1:]) < k]', "if int(w[1:]) <= k]", 1)], ["w7.py::test_snapshot_w7_guards_w1_to_w6_incl_wq_modules_but_not_own_wave", "w7.py::test_compare_w7_catches_changes_in_w1_to_w6_but_not_own_dir"], {}),
    "W7g_snapshot_w7_without_wq_modules": ([(GF, '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w]))', '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w] if w != "W6"))', 1)], ["w7.py::test_snapshot_w7_guards_w1_to_w6_incl_wq_modules_but_not_own_wave", "w7.py::test_compare_w7_catches_change_in_wq_module_not_wr"], {}),
    "W7h_queue_r_without_wave": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in "".join(WAVE_TEAMS.values())', 1)], ["w7.py::test_queue_r_only_with_wave_w7"], {}),
    "W7i_queue_q_allowed_in_w7": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in (WAVE_TEAMS.get(wave, "") + ("Q" if wave == "W7" else ""))', 1)], ["w7.py::test_queue_r_only_with_wave_w7"], {}),
    # волна W8 (команды S, T, U, V); якоря не зависят от того, какая волна последняя
    "W8a_table_w8_has_extra_team": ([(W2F, '"W8": "STUV"', '"W8": "STUVR"', 1)], ["w8.py::test_wave_cfg_and_table", "w8.py::test_known_answer_n_same_for_four_teams_key_and_plan_sha"], {}),
    "W8b_base_from_w6_keys": ([(W2F, 'PREV = {w: "S.W%d." % (int(w[1:]) - 1) for w in WAVE_TEAMS}', 'PREV = {w: "S.W%d." % (int(w[1:]) - (2 if w == "W8" else 1)) for w in WAVE_TEAMS}', 1)], ["w8.py::test_wave_cfg_and_table", "w8.py::test_base_of_w8_is_s_w7_keys[w6_keys_only]"], {}),
    "W8c_rmax_not_enforced": ([(W2F, "    if not 1 <= rows <= rmax:", '    if not 1 <= rows <= (rmax if wave != "W8" else 99):', 1)], ["w8.py::test_rmax_4_and_reserve_sum_over_all_s_w8[5-0-False]"], {}),
    "W8d_reserve_ignores_other_w8_keys": ([(W2F, "    if used + rows > res:", '    if used + rows > res and wave != "W8":', 1)], ["w8.py::test_rmax_4_and_reserve_sum_over_all_s_w8[4-3-False]", "w8.py::test_rmax_4_and_reserve_sum_over_all_s_w8[1-6-False]"], {}),
    "W8e_rmax_over_res_allowed": ([(W2F, '    if min(v.values()) < 1 or v["rmax"] > v["res"]:', '    if min(v.values()) < 1 or (v["rmax"] > v["res"] and wave != "W8"):', 1)], ["w8.py::test_w8_plan_without_valid_line_refuses_and_wave_stays"], {}),
    "W8f_reserve_off_by_one_w8": ([(W2F, "    if used + rows > res:", '    if used + rows > res - (1 if wave == "W8" else 0):', 1)], ["w8.py::test_known_answer_n_same_for_four_teams_key_and_plan_sha", "w8.py::test_rmax_4_and_reserve_sum_over_all_s_w8[4-2-True]"], {}),
    "W8g_snapshot_w8_includes_own_wave": ([(GF, 'if int(w[1:]) < k]', "if int(w[1:]) <= k]", 1)], ["w8.py::test_snapshot_w8_guards_w1_to_w7_incl_wr_modules_but_not_own_wave", "w8.py::test_compare_w8_catches_changes_in_w1_to_w7_but_not_own_dir"], {}),
    "W8h_snapshot_w8_without_wr_modules": ([(GF, '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w]))', '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w] if w != "W7"))', 1)], ["w8.py::test_snapshot_w8_guards_w1_to_w7_incl_wr_modules_but_not_own_wave", "w8.py::test_compare_w8_catches_change_in_wq_wr_modules_not_ws_wv[wr_core-True]"], {}),
    "W8i_snapshot_w8_without_w7_results": ([(GF, 'return [d for w in ws for d in (H / "harj_struct" / w, ROOT / "docs/otchety/harj_struct" / w)], mods', 'return [d for w in ws if w != "W7" for d in (H / "harj_struct" / w, ROOT / "docs/otchety/harj_struct" / w)], mods', 1)], ["w8.py::test_snapshot_w8_guards_w1_to_w7_incl_wr_modules_but_not_own_wave", "w8.py::test_compare_w8_catches_changes_in_w1_to_w7_but_not_own_dir[7]"], {}),
    "W8j_queue_stuv_without_wave": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in "".join(WAVE_TEAMS.values())', 1)], ["w8.py::test_queue_stuv_only_with_wave_w8"], {}),
    "W8k_queue_r_allowed_in_w8": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in (WAVE_TEAMS.get(wave, "") + ("R" if wave == "W8" else ""))', 1)], ["w8.py::test_queue_r_and_q_refused_in_w8_and_s_refused_in_w7"], {}),
    "W8l_guard_team_r_accepted_in_w8": ([(GF, 'tm = "ABCDEF" if wave == "W1" else WAVE_TEAMS[wave]', 'tm = "ABCDEF" if wave == "W1" else WAVE_TEAMS[wave] + "R"', 1)], ["w8.py::test_guard_other_waves_teams_refused_in_w8[R]"], {}),
    "W8m_guard_foreign_import_regex_w1": ([(GF, FOREIGN, FOREIGN_W1, 1)], ["w8.py::test_guard_scan_w8_paths_and_foreign_imports"], {}),
    "W8n_guard_own_path_dropped": ([(GF, '    if w:\n        return ("%s/%s" % (w, x))', '    if False:\n        return ("%s/%s" % (w, x))', 1)], ["w8.py::test_guard_scan_w8_paths_and_foreign_imports"], {}),
    # волна W9 (команда X); якоря не зависят от того, какая волна последняя
    "W9a_table_w9_has_extra_team": ([(W2F, '"W9": "X"', '"W9": "XS"', 1)], ["w9.py::test_wave_cfg_and_table", "w9.py::test_known_answer_n_from_w9_line_key_and_plan_sha"], {}),
    "W9b_base_from_w7_keys": ([(W2F, 'PREV = {w: "S.W%d." % (int(w[1:]) - 1) for w in WAVE_TEAMS}', 'PREV = {w: "S.W%d." % (int(w[1:]) - (2 if w == "W9" else 1)) for w in WAVE_TEAMS}', 1)], ["w9.py::test_wave_cfg_and_table", "w9.py::test_base_of_w9_is_s_w8_keys[w7_keys_only]"], {}),
    "W9c_rmax_not_enforced": ([(W2F, "    if not 1 <= rows <= rmax:", '    if not 1 <= rows <= (rmax if wave != "W9" else 99):', 1)], ["w9.py::test_rmax_2_and_reserve_4_sum_over_all_s_w9[3-0-False]"], {}),
    "W9d_reserve_ignores_other_w9_keys": ([(W2F, "    if used + rows > res:", '    if used + rows > res and wave != "W9":', 1)], ["w9.py::test_rmax_2_and_reserve_4_sum_over_all_s_w9[2-3-False]", "w9.py::test_rmax_2_and_reserve_4_sum_over_all_s_w9[1-4-False]"], {}),
    "W9e_rmax_over_res_allowed": ([(W2F, '    if min(v.values()) < 1 or v["rmax"] > v["res"]:', '    if min(v.values()) < 1 or (v["rmax"] > v["res"] and wave != "W9"):', 1)], ["w9.py::test_w9_plan_without_valid_line_refuses_and_wave_stays"], {}),
    "W9f_reserve_off_by_one_w9": ([(W2F, "    if used + rows > res:", '    if used + rows > res - (1 if wave == "W9" else 0):', 1)], ["w9.py::test_rmax_2_and_reserve_4_sum_over_all_s_w9[2-2-True]"], {}),
    "W9g_snapshot_w9_includes_own_wave": ([(GF, 'if int(w[1:]) < k]', "if int(w[1:]) <= k]", 1)], ["w9.py::test_snapshot_w9_guards_w1_to_w8_incl_ws_wv_modules_but_not_own_wave", "w9.py::test_compare_w9_catches_changes_in_w1_to_w8_but_not_own_dir"], {}),
    "W9h_snapshot_w9_without_ws_wv_modules": ([(GF, '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w]))', '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w] if w != "W8"))', 1)], ["w9.py::test_snapshot_w9_guards_w1_to_w8_incl_ws_wv_modules_but_not_own_wave", "w9.py::test_compare_w9_catches_change_in_wq_wv_modules_not_wx[ws_core-True]"], {}),
    "W9i_snapshot_w9_without_w8_results": ([(GF, 'return [d for w in ws for d in (H / "harj_struct" / w, ROOT / "docs/otchety/harj_struct" / w)], mods', 'return [d for w in ws if w != "W8" for d in (H / "harj_struct" / w, ROOT / "docs/otchety/harj_struct" / w)], mods', 1)], ["w9.py::test_snapshot_w9_guards_w1_to_w8_incl_ws_wv_modules_but_not_own_wave", "w9.py::test_compare_w9_catches_changes_in_w1_to_w8_but_not_own_dir[8]"], {}),
    "W9j_queue_x_without_wave": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in "".join(WAVE_TEAMS.values())', 1)], ["w9.py::test_queue_x_only_with_wave_w9"], {}),
    "W9k_queue_s_allowed_in_w9": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in (WAVE_TEAMS.get(wave, "") + ("S" if wave == "W9" else ""))', 1)], ["w9.py::test_queue_other_teams_refused_in_w9_and_stuv_still_ok_in_w8"], {}),
    "W9l_guard_team_s_accepted_in_w9": ([(GF, 'tm = "ABCDEF" if wave == "W1" else WAVE_TEAMS[wave]', 'tm = "ABCDEF" if wave == "W1" else WAVE_TEAMS[wave] + "S"', 1)], ["w9.py::test_guard_team_x_scan_and_foreign_import"], {}),
    "W9m_guard_own_path_dropped": ([(GF, '    if w:\n        return ("%s/%s" % (w, x))', '    if False:\n        return ("%s/%s" % (w, x))', 1)], ["w9.py::test_guard_team_x_scan_and_foreign_import"], {}),
    # волна W10 (команда Y); якоря не зависят от того, какая волна последняя
    "W10a_table_w10_has_extra_team": ([(W2F, '"W10": "Y"', '"W10": "YX"', 1)], ["w10.py::test_wave_cfg_and_table", "w10.py::test_known_answer_n_from_w10_line_key_and_plan_sha"], {}),
    "W10b_base_from_w8_keys": ([(W2F, 'PREV = {w: "S.W%d." % (int(w[1:]) - 1) for w in WAVE_TEAMS}', 'PREV = {w: "S.W%d." % (int(w[1:]) - (2 if w == "W10" else 1)) for w in WAVE_TEAMS}', 1)], ["w10.py::test_wave_cfg_and_table", "w10.py::test_base_of_w10_is_s_w9_keys[w8_keys_only]"], {}),
    "W10c_rmax_not_enforced": ([(W2F, "    if not 1 <= rows <= rmax:", '    if not 1 <= rows <= (rmax if wave != "W10" else 99):', 1)], ["w10.py::test_rmax_2_and_reserve_4_sum_over_all_s_w10[3-0-False]"], {}),
    "W10d_reserve_ignores_other_w10_keys": ([(W2F, "    if used + rows > res:", '    if used + rows > res and wave != "W10":', 1)], ["w10.py::test_rmax_2_and_reserve_4_sum_over_all_s_w10[2-3-False]", "w10.py::test_rmax_2_and_reserve_4_sum_over_all_s_w10[1-4-False]"], {}),
    "W10e_rmax_over_res_allowed": ([(W2F, '    if min(v.values()) < 1 or v["rmax"] > v["res"]:', '    if min(v.values()) < 1 or (v["rmax"] > v["res"] and wave != "W10"):', 1)], ["w10.py::test_w10_plan_without_valid_line_refuses_and_wave_stays"], {}),
    "W10f_reserve_off_by_one_w10": ([(W2F, "    if used + rows > res:", '    if used + rows > res - (1 if wave == "W10" else 0):', 1)], ["w10.py::test_rmax_2_and_reserve_4_sum_over_all_s_w10[2-2-True]"], {}),
    "W10g_snapshot_w10_includes_own_wave": ([(GF, 'if int(w[1:]) < k]', "if int(w[1:]) <= k]", 1)], ["w10.py::test_snapshot_w10_guards_w1_to_w9_incl_wx_module_but_not_own_wave", "w10.py::test_compare_w10_catches_changes_in_w1_to_w9_but_not_own_dir"], {}),
    "W10h_snapshot_w10_without_wx_modules": ([(GF, '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w]))', '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w] if w != "W9"))', 1)], ["w10.py::test_snapshot_w10_guards_w1_to_w9_incl_wx_module_but_not_own_wave", "w10.py::test_compare_w10_catches_change_in_wq_wx_modules_not_wy[wx_core-True]"], {}),
    "W10i_snapshot_w10_without_w9_results": ([(GF, 'return [d for w in ws for d in (H / "harj_struct" / w, ROOT / "docs/otchety/harj_struct" / w)], mods', 'return [d for w in ws if w != "W9" for d in (H / "harj_struct" / w, ROOT / "docs/otchety/harj_struct" / w)], mods', 1)], ["w10.py::test_snapshot_w10_guards_w1_to_w9_incl_wx_module_but_not_own_wave", "w10.py::test_compare_w10_catches_changes_in_w1_to_w9_but_not_own_dir[9]"], {}),
    "W10j_queue_y_without_wave": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in "".join(WAVE_TEAMS.values())', 1)], ["w10.py::test_queue_y_only_with_wave_w10"], {}),
    "W10k_queue_x_allowed_in_w10": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in (WAVE_TEAMS.get(wave, "") + ("X" if wave == "W10" else ""))', 1)], ["w10.py::test_queue_other_teams_refused_in_w10_and_x_still_ok_in_w9"], {}),
    "W10l_guard_team_x_accepted_in_w10": ([(GF, 'tm = "ABCDEF" if wave == "W1" else WAVE_TEAMS[wave]', 'tm = "ABCDEF" if wave == "W1" else WAVE_TEAMS[wave] + "X"', 1)], ["w10.py::test_guard_team_y_scan_and_foreign_import"], {}),
    "W10m_guard_own_path_dropped": ([(GF, '    if w:\n        return ("%s/%s" % (w, x))', '    if False:\n        return ("%s/%s" % (w, x))', 1)], ["w10.py::test_guard_team_y_scan_and_foreign_import"], {}),
    # волна W11 (команда Z); якоря не зависят от того, какая волна последняя
    "W11a_table_w11_has_extra_team": ([(W2F, '"W11": "Z"', '"W11": "ZY"', 1)], ["w11.py::test_wave_cfg_and_table", "w11.py::test_known_answer_n_from_w11_line_key_and_plan_sha"], {}),
    "W11b_base_from_w9_keys": ([(W2F, 'PREV = {w: "S.W%d." % (int(w[1:]) - 1) for w in WAVE_TEAMS}', 'PREV = {w: "S.W%d." % (int(w[1:]) - (2 if w == "W11" else 1)) for w in WAVE_TEAMS}', 1)], ["w11.py::test_wave_cfg_and_table", "w11.py::test_base_of_w11_is_s_w10_keys[w9_keys_only]"], {}),
    "W11c_rmax_not_enforced": ([(W2F, "    if not 1 <= rows <= rmax:", '    if not 1 <= rows <= (rmax if wave != "W11" else 99):', 1)], ["w11.py::test_rmax_independent_of_reserve_on_conditional_plan[3-False]"], {}),      # в плане res = rmax = 2: rmax неотличим от резерва — только условный план res=4
    "W11d_reserve_ignores_other_w11_keys": ([(W2F, "    if used + rows > res:", '    if used + rows > res and wave != "W11":', 1)], ["w11.py::test_rmax_2_and_reserve_2_sum_over_all_s_w11[2-1-False]", "w11.py::test_rmax_2_and_reserve_2_sum_over_all_s_w11[1-2-False]"], {}),
    "W11e_rmax_over_res_allowed": ([(W2F, '    if min(v.values()) < 1 or v["rmax"] > v["res"]:', '    if min(v.values()) < 1 or (v["rmax"] > v["res"] and wave != "W11"):', 1)], ["w11.py::test_w11_plan_without_valid_line_refuses_and_wave_stays"], {}),
    "W11f_reserve_off_by_one_w11": ([(W2F, "    if used + rows > res:", '    if used + rows > res - (1 if wave == "W11" else 0):', 1)], ["w11.py::test_rmax_2_and_reserve_2_sum_over_all_s_w11[1-1-True]"], {}),
    "W11g_snapshot_w11_includes_own_wave": ([(GF, 'if int(w[1:]) < k]', "if int(w[1:]) <= k]", 1)], ["w11.py::test_snapshot_w11_guards_w1_to_w10_incl_wy_module_but_not_own_wave", "w11.py::test_compare_w11_catches_changes_in_w1_to_w10_but_not_own_dir"], {}),
    "W11h_snapshot_w11_without_wy_modules": ([(GF, '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w]))', '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w] if w != "W10"))', 1)], ["w11.py::test_snapshot_w11_guards_w1_to_w10_incl_wy_module_but_not_own_wave", "w11.py::test_compare_w11_catches_change_in_wq_wy_modules_not_wz[wy_core-True]"], {}),
    "W11i_snapshot_w11_without_w10_results": ([(GF, 'return [d for w in ws for d in (H / "harj_struct" / w, ROOT / "docs/otchety/harj_struct" / w)], mods', 'return [d for w in ws if w != "W10" for d in (H / "harj_struct" / w, ROOT / "docs/otchety/harj_struct" / w)], mods', 1)], ["w11.py::test_snapshot_w11_guards_w1_to_w10_incl_wy_module_but_not_own_wave", "w11.py::test_compare_w11_catches_changes_in_w1_to_w10_but_not_own_dir[10]"], {}),
    "W11j_queue_z_without_wave": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in "".join(WAVE_TEAMS.values())', 1)], ["w11.py::test_queue_z_only_with_wave_w11"], {}),
    "W11k_queue_y_allowed_in_w11": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in (WAVE_TEAMS.get(wave, "") + ("Y" if wave == "W11" else ""))', 1)], ["w11.py::test_queue_other_teams_refused_in_w11_and_y_still_ok_in_w10"], {}),
    "W11l_guard_team_y_accepted_in_w11": ([(GF, 'tm = "ABCDEF" if wave == "W1" else WAVE_TEAMS[wave]', 'tm = "ABCDEF" if wave == "W1" else WAVE_TEAMS[wave] + "Y"', 1)], ["w11.py::test_guard_team_z_scan_and_foreign_import"], {}),
    "W11m_guard_own_path_dropped": ([(GF, '    if w:\n        return ("%s/%s" % (w, x))', '    if False:\n        return ("%s/%s" % (w, x))', 1)], ["w11.py::test_guard_team_z_scan_and_foreign_import"], {}),
    # волна W12 (команды AG, ME, RK — идентификаторы из двух букв); якоря не зависят от того, какая волна последняя
    "W12a_table_w12_has_extra_id": ([(W2F, '"W12": ("AG", "ME", "RK", "CL")', '"W12": ("AG", "ME", "RK", "CL", "ZZ")', 1)], ["w12.py::test_wave_cfg_and_table"], {}),
    "W12b_list_wave_substring_instead_of_exact": ([(W2F, SUBSTR_LIST_WAVE, 'if team in "".join(t)), "W0")', 1)], ["w12.py::test_list_wave_exact_for_old_teams_and_new_ids"], {}),
    "W12c_guard_own_substring_instead_of_exact": ([(GF, SUBSTR_OWN, 'if x in "".join(t)), None)', 1)], ["w12.py::test_guard_own_is_exact"], {}),
    "W12d_queue_substring_instead_of_exact": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in "".join(WAVE_TEAMS.get(wave, ""))', 1)], ["w12.py::test_queue_substrings_and_old_teams_refused_in_w12"], {}),
    "W12e_old_team_letter_in_w12": ([(W2F, '"W12": ("AG", "ME", "RK", "CL")', '"W12": ("AG", "ME", "RK", "G")', 1)], ["w12.py::test_wave_cfg_and_table", "w12.py::test_ids_globally_unique_exact_and_not_substrings_of_old_values"], {}),
    "W12f_foreign_prefix_without_underscore": ([(GF, FOREIGN, FOREIGN_NO_US, 1)], ["w12.py::test_guard_team_scan_main_and_foreign_import"], {}),
    "W12g_id_prefix_equals_module_group_of_team_a": ([(W2F, '"W12": ("AG", "ME", "RK", "CL")', '"W12": ("AG", "ME", "RK", "A")', 1)], ["w12.py::test_id_prefixes_do_not_collide_with_infra_groups", "w12.py::test_wave_cfg_and_table"], {}),
    "W12h_earlier_prefix_first_letter_only": ([(GF, '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w]))', '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower()[0] for x in WAVE_TEAMS[w]))', 1)], ["w12.py::test_snapshot_w13_guards_w12_modules_by_id_prefix"], {}),
    "W12i_snapshot_w12_includes_own_wave": ([(GF, 'if int(w[1:]) < k]', "if int(w[1:]) <= k]", 1)], ["w12.py::test_snapshot_w12_guards_w1_to_w11_incl_wz_but_not_own_wave", "w12.py::test_compare_w12_catches_changes_in_w1_to_w11_but_not_own_dir[1]"], {}),
    "W12j_queue_ids_of_any_wave_allowed": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in "".join("".join(t) for t in WAVE_TEAMS.values())', 1)], ["w12.py::test_queue_w12_ids_only_with_wave_w12", "w12.py::test_queue_substrings_and_old_teams_refused_in_w12"], {}),
    "W12m_later_teams_split_into_letters": ([(W2F, LATER, 'LATER_TEAMS = tuple("".join("".join(t) for w, t in WAVE_TEAMS.items() if w != "W2"))', 1)], ["w12.py::test_wave_cfg_and_table"], {}),
    "W12n_base_from_w10_keys": ([(W2F, 'PREV = {w: "S.W%d." % (int(w[1:]) - 1) for w in WAVE_TEAMS}', 'PREV = {w: "S.W%d." % (int(w[1:]) - (2 if w == "W12" else 1)) for w in WAVE_TEAMS}', 1)], ["w12.py::test_wave_cfg_and_table", "w12.py::test_base_of_w12_is_s_w11_keys[w10_keys_only]"], {}),
    "W12o_guard_own_ignores_id_length": ([(GF, '    if w:\n        return ("%s/%s" % (w, x))', '    if w:\n        return ("%s/%s" % (w, x[0]))', 1)], ["w12.py::test_guard_own_is_exact"], {}),
    # волна W13 (команда GT — идентификатор из двух букв, одна строка ряда: rmax = res = 1); якоря не зависят от того, какая волна последняя
    "W13a_table_w13_has_extra_id": ([(W2F, '"W13": ("GT",)', '"W13": ("GT", "ZZ")', 1)], ["w13.py::test_wave_cfg_and_table"], {}),
    "W13b_base_from_w11_keys": ([(W2F, 'PREV = {w: "S.W%d." % (int(w[1:]) - 1) for w in WAVE_TEAMS}', 'PREV = {w: "S.W%d." % (int(w[1:]) - (2 if w == "W13" else 1)) for w in WAVE_TEAMS}', 1)], ["w13.py::test_wave_cfg_and_table", "w13.py::test_base_of_w13_is_s_w12_keys[w11_keys_only]"], {}),
    "W13c_rmax_not_enforced": ([(W2F, "    if not 1 <= rows <= rmax:", '    if not 1 <= rows <= (rmax if wave != "W13" else 99):', 1)], ["w13.py::test_rmax_independent_of_reserve_on_conditional_plan[2-False]"], {}),      # в плане res = rmax = 1: rmax неотличим от резерва — только условный план res = 3
    "W13d_reserve_ignores_other_w13_keys": ([(W2F, "    if used + rows > res:", '    if used + rows > res and wave != "W13":', 1)], ["w13.py::test_rmax_1_and_reserve_1_sum_over_all_s_w13[1-1-False]"], {}),
    "W13e_rmax_over_res_allowed": ([(W2F, '    if min(v.values()) < 1 or v["rmax"] > v["res"]:', '    if min(v.values()) < 1 or (v["rmax"] > v["res"] and wave != "W13"):', 1)], ["w13.py::test_w13_plan_without_valid_line_refuses_and_wave_stays"], {}),
    "W13f_reserve_off_by_one_w13": ([(W2F, "    if used + rows > res:", '    if used + rows > res - (1 if wave == "W13" else 0):', 1)], ["w13.py::test_known_answer_n_from_w13_line_key_and_plan_sha"], {}),
    # N (№ 103, 178): N = числу строк / максимум по ключам / N_wide без резерва
    "W13g_n_is_row_count": ([(W2F, "    return n, nb, nw, wb\n", '    return (rows if wave == "W13" else n), nb, nw, wb\n', 1)], ["w13.py::test_known_answer_n_from_w13_line_key_and_plan_sha"], {}),
    "W13h_n_max_over_keys": ([(W2F, "    return n, nb, nw, wb\n", '    return (max([k.get("n", 0) for k in cp.values() if isinstance(k, dict)]) if wave == "W13" else n), nb, nw, wb\n', 1)], ["w13.py::test_known_answer_n_from_w13_line_key_and_plan_sha"], {}),
    "W13i_n_wide_without_reserve": ([(W2F, "    return n, nb, nw, wb\n", '    return n, nb, (wb + rows if wave == "W13" else nw), wb\n', 1)], ["w13.py::test_known_answer_n_from_w13_line_key_and_plan_sha"], {}),
    # запись до отказа (№ 174) и проверка реестра по позиции (№ 164)
    "W13j_write_before_refusal": ([(REGF, "    n, nb, nw, wb = w1_n(cp, len(rows), key)     # все отказы — выше; дальше запись\n",
                                    '    if WAVE[0] == "W13":\n        with trials.open("a", encoding="utf-8", newline="") as fh:\n            fh.write("W13-PRE,x,x,x,x,01.01.2026 00:00:00\\n")\n    n, nb, nw, wb = w1_n(cp, len(rows), key)     # все отказы — выше; дальше запись\n', 1)],
                                  ["w13.py::test_rmax_1_and_reserve_1_sum_over_all_s_w13[2-0-False]", "w13.py::test_base_of_w13_is_s_w12_keys[no_w12_key]"], {}),
    "W13k_check_by_position": ([(REGF, '    got = cur[cur["id"].isin([r[0] for r in rows])]\n', "    got = cur.tail(len(rows))\n", 1)], ["w13.py::test_check_is_by_id_not_by_position"], {}),
    # охрана
    "W13l_snapshot_w13_includes_own_wave": ([(GF, 'if int(w[1:]) < k]', "if int(w[1:]) <= k]", 1)], ["w13.py::test_snapshot_w13_guards_w1_to_w12_incl_w12_modules_but_not_own_wave", "w13.py::test_compare_w13_catches_changes_in_w1_to_w12_but_not_own_dir"], {}),
    "W13m_snapshot_w13_without_w12_modules": ([(GF, '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w]))', '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w] if w != "W12"))', 1)],
                                              ["w13.py::test_snapshot_w13_guards_w1_to_w12_incl_w12_modules_but_not_own_wave", "w13.py::test_compare_w13_catches_change_in_earlier_modules_not_own_team[wag_free-True]"], {}),
    "W13n_snapshot_w13_without_w12_results": ([(GF, 'return [d for w in ws for d in (H / "harj_struct" / w, ROOT / "docs/otchety/harj_struct" / w)], mods', 'return [d for w in ws if w != "W12" for d in (H / "harj_struct" / w, ROOT / "docs/otchety/harj_struct" / w)], mods', 1)],
                                             ["w13.py::test_snapshot_w13_guards_w1_to_w12_incl_w12_modules_but_not_own_wave", "w13.py::test_compare_w13_catches_changes_in_w1_to_w12_but_not_own_dir[12]"], {}),
    "W13o_guard_team_ag_accepted_in_w13": ([(GF, 'tm = "ABCDEF" if wave == "W1" else WAVE_TEAMS[wave]', 'tm = "ABCDEF" if wave == "W1" else tuple(WAVE_TEAMS[wave]) + (("AG",) if wave == "W13" else ())', 1)], ["w13.py::test_guard_team_scan_main_and_paths"], {}),
    "W13p_guard_own_ignores_id_length": ([(GF, '    if w:\n        return ("%s/%s" % (w, x))', '    if w:\n        return ("%s/%s" % (w, x[0]))', 1)], ["w13.py::test_guard_own_is_exact"], {}),
    "W13q_guard_scan_glob_takes_gt_for_g": ([(GF, 'glob("w%s_*.py" % x.lower())', 'glob("w%s*.py" % x.lower())', 1)], ["w13.py::test_guard_team_scan_main_and_paths"], {}),
    "W13r_list_wave_substring_instead_of_exact": ([(W2F, SUBSTR_LIST_WAVE, 'if team in "".join(t)), "W0")', 1)], ["w13.py::test_list_wave_exact_for_old_teams_and_new_id"], {}),
    # очередь
    "W13s_queue_gt_without_wave": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in "".join("".join(t) for t in WAVE_TEAMS.values())', 1)], ["w13.py::test_queue_gt_only_with_wave_w13"], {}),
    "W13t_queue_w12_ids_allowed_in_w13": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in (tuple(WAVE_TEAMS.get(wave, "")) + (("AG", "CL") if wave == "W13" else ()))', 1)], ["w13.py::test_queue_substrings_and_other_teams_refused_in_w13"], {}),
    # волна W14 (команда IT; GT не зарегистрирован: база = N плана W13, ключи базы — S.W12.* через SKIPPED); якоря не зависят от того, какая волна последняя
    "W14a_table_w14_has_extra_id": ([(W2F, '"W14": ("IT",)', '"W14": ("IT", "ZZ")', 1)], ["w14.py::test_wave_cfg_and_table"], {}),
    "W14z_docs_in_wave_dir": ([(W2F, 'DOCS_IN_ROOT = ("W14",)', "DOCS_IN_ROOT = ()", 1)], ["w14.py::test_wave_cfg_and_table", "w14.py::test_registrar_finds_it_documents_in_it_dir_and_outputs_in_w14"], {}),
    "W14za_docs_in_root_for_w13_too": ([(W2F, 'DOCS_IN_ROOT = ("W14",)', 'DOCS_IN_ROOT = ("W13", "W14")', 1)], ["w14.py::test_wave_cfg_and_table", "w14.py::test_registrar_finds_it_documents_in_it_dir_and_outputs_in_w14"], {}),
    "W14b_skipped_table_empty": ([(W2F, 'SKIPPED = {"W14": "W13", "W15": "W14"}', "SKIPPED = {}", 1)], ["w14.py::test_wave_cfg_and_table", "w14.py::test_known_answer_n_from_w14_line_without_w13_keys_and_plan_sha"], {}),
    "W14c_base_keys_n_not_replaced": ([(W2F, "pv, exp, cur = PREV[sk], (nb_s, wb_s), sk", "pv, exp, cur = PREV[sk], (nb, wb), sk", 1)], ["w14.py::test_known_answer_n_from_w14_line_without_w13_keys_and_plan_sha", "w14.py::test_base_of_w14_is_s_w12_keys_when_gt_unregistered[w12_key_counts_gt]"], {}),
    "W14d_keys_of_w11_instead_of_w12": ([(W2F, "pv, exp, cur = PREV[sk], (nb_s, wb_s), sk", 'pv, exp, cur = "S.W11.", (nb_s, wb_s), sk', 1)], ["w14.py::test_known_answer_n_from_w14_line_without_w13_keys_and_plan_sha", "w14.py::test_base_of_w14_is_s_w12_keys_when_gt_unregistered[w11_keys_only]"], {}),
    "W14e_plan_base_vs_w13_n_dropped": ([(W2F, "        if exp != (n_s, nw_s):", "        if False:", 1)], ["w14.py::test_plan_base_must_equal_n_of_w13_plan_when_gt_unregistered[1059-3850]", "w14.py::test_plan_base_must_equal_n_of_w13_plan_when_gt_unregistered[1060-3850]"], {}),
    "W14f_gt_not_counted_plan_base_w13_base": ([(W2F, "        if exp != (n_s, nw_s):", "        if exp != (nb_s, wb_s):", 1)], ["w14.py::test_plan_base_must_equal_n_of_w13_plan_when_gt_unregistered[1059-3850]", "w14.py::test_known_answer_n_from_w14_line_without_w13_keys_and_plan_sha"], {}),
    "W14g_skipped_even_if_gt_registered": ([(W2F, " and not any(a.startswith(pv) and a.endswith(\".registered\") for a in cp):", ":", 1)], ["w14.py::test_registered_gt_with_base_of_w12_refused"], {}),
    "W14h_base_w12_keys_via_prev_table": ([(W2F, 'PREV = {w: "S.W%d." % (int(w[1:]) - 1) for w in WAVE_TEAMS}', 'PREV = {w: "S.W%d." % (int(w[1:]) - (2 if w == "W14" else 1)) for w in WAVE_TEAMS}', 1)], ["w14.py::test_wave_cfg_and_table", "w14.py::test_known_answer_n_from_w14_line_without_w13_keys_and_plan_sha"], {}),
    "W14i_rmax_not_enforced": ([(W2F, "    if not 1 <= rows <= rmax:", '    if not 1 <= rows <= (rmax if wave != "W14" else 99):', 1)], ["w14.py::test_rmax_independent_of_reserve_on_conditional_plan[2-False]"], {}),
    "W14j_reserve_ignores_other_w14_keys": ([(W2F, "    if used + rows > res:", '    if used + rows > res and wave != "W14":', 1)], ["w14.py::test_rmax_1_and_reserve_1_sum_over_all_s_w14[1-1-False]"], {}),
    "W14k_rmax_over_res_allowed": ([(W2F, '    if min(v.values()) < 1 or v["rmax"] > v["res"]:', '    if min(v.values()) < 1 or (v["rmax"] > v["res"] and wave != "W14"):', 1)], ["w14.py::test_w14_plan_without_valid_line_refuses_and_wave_stays"], {}),
    "W14l_n_is_row_count": ([(W2F, "    return n, nb, nw, wb\n", '    return (rows if wave == "W14" else n), nb, nw, wb\n', 1)], ["w14.py::test_known_answer_n_from_w14_line_without_w13_keys_and_plan_sha", "w14.py::test_known_answer_with_registered_gt_uses_ordinary_path"], {}),
    "W14m_n_max_over_keys": ([(W2F, "    return n, nb, nw, wb\n", '    return (max([k.get("n", 0) for k in cp.values() if isinstance(k, dict)]) if wave == "W14" else n), nb, nw, wb\n', 1)], ["w14.py::test_known_answer_n_from_w14_line_without_w13_keys_and_plan_sha"], {}),
    "W14n_n_wide_without_reserve": ([(W2F, "    return n, nb, nw, wb\n", '    return n, nb, (wb + rows if wave == "W14" else nw), wb\n', 1)], ["w14.py::test_known_answer_n_from_w14_line_without_w13_keys_and_plan_sha"], {}),
    "W14o_write_before_refusal": ([(REGF, "    n, nb, nw, wb = w1_n(cp, len(rows), key)     # все отказы — выше; дальше запись\n",
                                    '    if WAVE[0] == "W14":\n        with trials.open("a", encoding="utf-8", newline="") as fh:\n            fh.write("W14-PRE,x,x,x,x,01.01.2026 00:00:00\\n")\n    n, nb, nw, wb = w1_n(cp, len(rows), key)     # все отказы — выше; дальше запись\n', 1)],
                                  ["w14.py::test_rmax_1_and_reserve_1_sum_over_all_s_w14[2-0-False]", "w14.py::test_base_of_w14_is_s_w12_keys_when_gt_unregistered[no_w12_key]"], {}),
    "W14p_check_by_position": ([(REGF, '    got = cur[cur["id"].isin([r[0] for r in rows])]\n', "    got = cur.tail(len(rows))\n", 1)], ["w14.py::test_check_is_by_id_not_by_position"], {}),
    "W14q_snapshot_w14_includes_own_wave": ([(GF, 'if int(w[1:]) < k]', "if int(w[1:]) <= k]", 1)], ["w14.py::test_snapshot_w14_guards_w1_to_w13_incl_gt_modules_but_not_own_wave", "w14.py::test_compare_w14_catches_changes_in_w1_to_w13_but_not_own_dir"], {}),
    "W14r_snapshot_w14_without_gt_modules": ([(GF, '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w]))', '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w] if w != "W13"))', 1)],
                                              ["w14.py::test_snapshot_w14_guards_w1_to_w13_incl_gt_modules_but_not_own_wave", "w14.py::test_compare_w14_catches_change_in_earlier_modules_not_own_team[wgt_free-True]"], {}),
    "W14s_snapshot_w14_without_gt_results": ([(GF, 'return [d for w in ws for d in (H / "harj_struct" / w, ROOT / "docs/otchety/harj_struct" / w)], mods', 'return [d for w in ws if w != "W13" for d in (H / "harj_struct" / w, ROOT / "docs/otchety/harj_struct" / w)], mods', 1)],
                                             ["w14.py::test_snapshot_w14_guards_w1_to_w13_incl_gt_modules_but_not_own_wave", "w14.py::test_compare_w14_catches_changes_in_w1_to_w13_but_not_own_dir[13]"], {}),
    "W14t_guard_team_gt_accepted_in_w14": ([(GF, 'tm = "ABCDEF" if wave == "W1" else WAVE_TEAMS[wave]', 'tm = "ABCDEF" if wave == "W1" else tuple(WAVE_TEAMS[wave]) + (("GT",) if wave == "W14" else ())', 1)], ["w14.py::test_guard_team_scan_main_and_paths"], {}),
    "W14u_guard_own_ignores_id_length": ([(GF, '    if w:\n        return ("%s/%s" % (w, x))', '    if w:\n        return ("%s/%s" % (w, x[0]))', 1)], ["w14.py::test_guard_own_is_exact"], {}),
    "W14v_guard_scan_glob_takes_it_for_i": ([(GF, 'glob("w%s_*.py" % x.lower())', 'glob("w%s*.py" % x.lower())', 1)], ["w14.py::test_guard_team_scan_main_and_paths"], {}),
    "W14w_list_wave_substring_instead_of_exact": ([(W2F, SUBSTR_LIST_WAVE, 'if team in "".join(t)), "W0")', 1)], ["w14.py::test_list_wave_exact_for_old_teams_and_new_id"], {}),
    "W14x_queue_it_without_wave": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in "".join("".join(t) for t in WAVE_TEAMS.values())', 1)], ["w14.py::test_queue_it_only_with_wave_w14"], {}),
    "W14y_queue_w13_ids_allowed_in_w14": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in (tuple(WAVE_TEAMS.get(wave, "")) + (("GT",) if wave == "W14" else ()))', 1)], ["w14.py::test_queue_substrings_and_other_teams_refused_in_w14"], {}),
    # волна W15 (девять команд из двух букв; GT и IT не зарегистрированы: база = N плана W14, цепочка SKIPPED W15 → W14 → W13, ключи базы — S.W12.*); якоря не зависят от того, какая волна последняя
    "W15a_table_w15_has_extra_id": ([(W2F, '"W15": ("DR", "BD", "SV", "HW", "HR", "LB", "BR", "TW", "WP")', '"W15": ("DR", "BD", "SV", "HW", "HR", "LB", "BR", "TW", "WP", "ZZ")', 1)], [W15T + "test_wave_cfg_and_table"], {}),
    "W15b_skipped_w15_missing": ([(W2F, 'SKIPPED = {"W14": "W13", "W15": "W14"}', 'SKIPPED = {"W14": "W13"}', 1)], [W15T + "test_wave_cfg_and_table", W15T + "test_known_answer_n_from_w15_line_without_w13_w14_keys_and_plan_sha"], {}),
    "W15c_one_wave_skipped_instead_of_two": ([(W2F, "    while cur in SKIPPED and not any(", "    if cur in SKIPPED and not any(", 1)], [W15T + "test_known_answer_n_from_w15_line_without_w13_w14_keys_and_plan_sha", W15T + "test_each_id_registers_with_own_key_and_the_same_n[DR]"], {}),
    "W15d_second_hop_compares_w15_base": ([(W2F, "        if exp != (n_s, nw_s):", "        if (nb, wb) != (n_s, nw_s):", 1)], [W15T + "test_known_answer_n_from_w15_line_without_w13_w14_keys_and_plan_sha"], {}),
    "W15e_base_checked_against_w13_plan": ([(W2F, "        sk = SKIPPED[cur]\n", '        sk = "W13" if wave == "W15" else SKIPPED[cur]\n', 1)], [W15T + "test_known_answer_n_from_w15_line_without_w13_w14_keys_and_plan_sha", W15T + "test_plan_base_must_equal_n_of_w14_plan[1060-3861]"], {}),
    "W15f_base_of_w13_plan_accepted": ([(W2F, "        if exp != (n_s, nw_s):", "        if exp not in ((n_s, nw_s), (1060, 3861)):", 1)], [W15T + "test_plan_base_must_equal_n_of_w14_plan[1060-3861]"], {}),
    "W15g_keys_base_n_of_plan_not_base": ([(W2F, "pv, exp, cur = PREV[sk], (nb_s, wb_s), sk", "pv, exp, cur = PREV[sk], (n_s, nw_s), sk", 1)], [W15T + "test_known_answer_n_from_w15_line_without_w13_w14_keys_and_plan_sha", W15T + "test_each_id_registers_with_own_key_and_the_same_n[WP]"], {}),
    "W15h_unknown_wave_w16_accepted": ([(W2F, '"W15": ("DR", "BD", "SV", "HW", "HR", "LB", "BR", "TW", "WP")', '"W15": ("DR", "BD", "SV", "HW", "HR", "LB", "BR", "TW", "WP"), "W16": ("ZZ",)', 1)], [W15T + "test_unknown_wave_w16_refused"], {}),
    "W15i_rmax_not_enforced": ([(W2F, "    if not 1 <= rows <= rmax:", '    if not 1 <= rows <= (rmax if wave != "W15" else 99):', 1)], [W15T + "test_rmax_2_and_reserve_3_sum_over_all_s_w15[3-0-False]"], {}),
    "W15j_reserve_ignores_other_w15_keys": ([(W2F, "    if used + rows > res:", '    if used + rows > res and wave != "W15":', 1)], [W15T + "test_rmax_2_and_reserve_3_sum_over_all_s_w15[2-2-False]"], {}),
    "W15k_n_is_row_count": ([(W2F, "    return n, nb, nw, wb\n", '    return (rows if wave == "W15" else n), nb, nw, wb\n', 1)], [W15T + "test_known_answer_n_from_w15_line_without_w13_w14_keys_and_plan_sha"], {}),
    "W15l_n_max_over_keys": ([(W2F, "    return n, nb, nw, wb\n", '    return (max([k.get("n", 0) for k in cp.values() if isinstance(k, dict)]) if wave == "W15" else n), nb, nw, wb\n', 1)], [W15T + "test_known_answer_n_from_w15_line_without_w13_w14_keys_and_plan_sha"], {}),
    "W15m_n_wide_without_reserve": ([(W2F, "    return n, nb, nw, wb\n", '    return n, nb, (wb + rows if wave == "W15" else nw), wb\n', 1)], [W15T + "test_known_answer_n_from_w15_line_without_w13_w14_keys_and_plan_sha"], {}),
    "W15n_write_before_refusal": ([(REGF, "    n, nb, nw, wb = w1_n(cp, len(rows), key)     # все отказы — выше; дальше запись\n",
                                    '    if WAVE[0] == "W15":\n        with trials.open("a", encoding="utf-8", newline="") as fh:\n            fh.write("W15-PRE,x,x,x,x,01.01.2026 00:00:00\\n")\n    n, nb, nw, wb = w1_n(cp, len(rows), key)     # все отказы — выше; дальше запись\n', 1)],
                                  [W15T + "test_rmax_2_and_reserve_3_sum_over_all_s_w15[3-0-False]", W15T + "test_base_of_w15_is_s_w12_keys_when_gt_and_it_unregistered[no_w12_key]"], {}),
    "W15o_check_by_position": ([(REGF, '    got = cur[cur["id"].isin([r[0] for r in rows])]\n', "    got = cur.tail(len(rows))\n", 1)], [W15T + "test_check_is_by_id_not_by_position"], {}),
    "W15p_snapshot_w15_includes_own_wave": ([(GF, 'if int(w[1:]) < k]', "if int(w[1:]) <= k]", 1)], [W15T + "test_snapshot_w15_guards_w1_to_w14_incl_gt_it_modules_but_not_own_wave", W15T + "test_compare_w15_catches_changes_in_w1_to_w14_but_not_own_dir"], {}),
    "W15q_snapshot_w15_without_it_modules": ([(GF, '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w]))', '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w] if w != "W14"))', 1)],
                                              [W15T + "test_snapshot_w15_guards_w1_to_w14_incl_gt_it_modules_but_not_own_wave", W15T + "test_compare_w15_catches_change_in_earlier_modules_not_own_wave_teams[wit_free-True]"], {}),
    "W15r_snapshot_w15_without_it_results": ([(GF, 'return [d for w in ws for d in (H / "harj_struct" / w, ROOT / "docs/otchety/harj_struct" / w)], mods', 'return [d for w in ws if w != "W14" for d in (H / "harj_struct" / w, ROOT / "docs/otchety/harj_struct" / w)], mods', 1)],
                                             [W15T + "test_snapshot_w15_guards_w1_to_w14_incl_gt_it_modules_but_not_own_wave", W15T + "test_compare_w15_catches_changes_in_w1_to_w14_but_not_own_dir[14]"], {}),
    "W15s_guard_team_it_accepted_in_w15": ([(GF, 'tm = "ABCDEF" if wave == "W1" else WAVE_TEAMS[wave]', 'tm = "ABCDEF" if wave == "W1" else tuple(WAVE_TEAMS[wave]) + (("IT",) if wave == "W15" else ())', 1)], [W15T + "test_guard_team_scan_main_and_paths"], {}),
    "W15t_guard_own_ignores_id_length": ([(GF, '    if w:\n        return ("%s/%s" % (w, x))', '    if w:\n        return ("%s/%s" % (w, x[0]))', 1)], [W15T + "test_guard_own_is_exact"], {}),
    "W15u_guard_scan_glob_takes_hw_for_h": ([(GF, 'glob("w%s_*.py" % x.lower())', 'glob("w%s*.py" % x.lower())', 1)], [W15T + "test_guard_team_scan_main_and_paths"], {}),
    "W15v_list_wave_substring_instead_of_exact": ([(W2F, SUBSTR_LIST_WAVE, 'if team in "".join(t)), "W0")', 1)], [W15T + "test_list_wave_exact_for_old_teams_and_new_ids"], {}),
    "W15w_queue_w15_without_wave": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in "".join("".join(t) for t in WAVE_TEAMS.values())', 1)], [W15T + "test_queue_w15_ids_only_with_wave_w15"], {}),
    "W15x_queue_it_allowed_in_w15": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in (tuple(WAVE_TEAMS.get(wave, "")) + (("IT",) if wave == "W15" else ()))', 1)], [W15T + "test_queue_substrings_and_other_teams_refused_in_w15"], {}),
    # волна W3 (Ж-278)
    "X1_w3_base_from_w1_keys": ([(W2F, 'PREV = {w: "S.W%d." % (int(w[1:]) - 1) for w in WAVE_TEAMS}', 'PREV = {w: "S.W1." for w in WAVE_TEAMS}', 1)], [W3T + "test_known_answer_n_from_w3_line"], {}),
    "X2_snapshot_w3_without_w2_dirs": ([(GF, 'return [d for w in ws for d in (H / "harj_struct" / w, ROOT / "docs/otchety/harj_struct" / w)], mods', 'return [d for w in ws if w == "W1" for d in (H / "harj_struct" / w, ROOT / "docs/otchety/harj_struct" / w)], mods', 1)], [W3T + "test_snapshot_w3_guards_w2"], {}),
    "X3_snapshot_w3_without_w2_modules": ([(GF, '(W2_MODS if w == "W1" else tuple("w%s_" % x.lower() for x in WAVE_TEAMS[w]))', '(W2_MODS if w == "W1" else ())', 1)], [W3T + "test_snapshot_w3_guards_w2"], {}),
    "X4_queue_klmn_without_wave": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in "".join(WAVE_TEAMS.values())', 1)], [W3T + "test_queue_klmn_only_with_wave_w3", W3T + "test_queue_gj_refused_with_wave_w3_and_main_flag"], {}),
    "X5_guard_w3_teams_are_gj": ([(GF, 'tm = "ABCDEF" if wave == "W1" else WAVE_TEAMS[wave]', 'tm = "ABCDEF" if wave == "W1" else "GHIJ"', 1)], [W3T + "test_guard_team_klmn_only_with_wave_w3", W3T + "test_guard_other_waves_teams_refused_in_w3"], {}),
    "X6_w3_reads_w2_plan_line": ([(REGF, "W2.plan_n(pl, wave)", 'W2.plan_n(pl, "W2")', 1)], [W3T + "test_known_answer_n_from_w3_line", W3T + "test_w3_plan_without_valid_line"], {}),
    "X7_reserve_not_enforced_w3_tests": ([(W2F, "    if used + rows > res:", "    if False:", 1)], [W3T + "test_rmax_6_and_reserve_24"], {}),
    "X8_rmax_not_enforced_w3_tests": ([(W2F, "    if not 1 <= rows <= rmax:", "    if not 1 <= rows:", 1)], [W3T + "test_rmax_6_and_reserve_24[7-0-False]"], {}),
    # разбор манифеста W2 (rows_roles)
    "M1_main_count_not_checked": ([(W2F, '    if sum(role(r) == "main" for r in rows) != 1 or nx > 1', "    if False or nx > 1", 1)], [MAN + "[no_main]", MAN + "[two_mains]"], {}),
    "M2_ablx_max_not_checked": ([(W2F, "or nx > 1 or (team", "or False or (team", 1)], [MAN + "[h_two_ablx]"], {}),
    "M3_g_ablx_exactly_one_dropped": ([(W2F, '(team == "G" and nx != 1)', "False", 1)], [MAN + "[g_without_ablx]"], {}),
    "M4_kind_not_required": ([(W2F, '    if any("kind" not in r for r in rows if role(r) in ("abl", "ablx")):', "    if False:", 1)], [MAN + "[abl_without_kind]", MAN + "[ablx_without_kind]"], {}),
    "M5_j_refit_not_required": ([(W2F, '(team == "J" and nref != 1) or ', "", 1)], [MAN + "[j_without_refit]"], {}),
    "M6_refit_allowed_outside_j": ([(W2F, '(team not in ("J",) + LATER_TEAMS and nref)', "False", 1)], [MAN + "[h_refit_role]", MAN + "[h_refit_field]"], {}),
    "M7_refit_field_not_counted": ([(W2F, 'role(r) == "refit" or "refit" in r for r in rows', 'role(r) == "refit" for r in rows', 1)], [MAN + "[h_refit_field]", MAN + "[j_refit_role_and_field]"], {}),
    "M8_aux_without_part_allowed": ([(W2F, '    if any(r.get("aux") for r in rows if role(r) == "main") and not', "    if False and not", 1)], [MAN + "[aux_without_part]"], {}),
    "M9_aux_type_not_checked": ([(W2F, '    if "aux" in r and not isinstance(r["aux"], bool):', "    if False:", 1)], [MAN + "[aux_not_bool]"], {}),
    "M10_seeds_min_two": ([(W2F, "len(s) >= 3", "len(s) >= 2", 1)], [MAN + "[seeds_two]"], {}),
    "M11_seeds_duplicates_allowed": ([(W2F, "len(set(s)) == len(s)", "True", 1)], [MAN + "[seeds_duplicates]"], {}),
    "M12_seeds_bool_allowed": ([(W2F, " and not isinstance(i, bool) for i in s", " for i in s", 1)], [MAN + "[seeds_bool]"], {}),
    "M13_combine_without_seeds_allowed": ([(W2F, '    if "combine" in r and "seeds" not in r:', "    if False:", 1)], [MAN + "[combine_without_seeds]"], {}),
    "M14_abl_field_allowed": ([(W2F, '- {"aux", "seeds"}', '- {"aux", "seeds", "abl"}', 1)], [MAN + "[abl_field]"], {}),
    "M15_enum_values_not_checked": ([(W2F, "        if k in r and r[k] not in vals:", "        if False:", 1)], [MAN + "[unknown_kind]", MAN + "[unknown_part]", MAN + "[combine_unknown]"], {}),
    "M16_duplicate_id_allowed": ([(W2F, "    if len(set(ids)) != len(ids):", "    if False:", 1)], [MAN + "[dup_id]"], {}),
    "M17_cell_role_not_checked": ([(W2F, 'if r.get("role", "main") not in CELL_ROLES or (', "if False or (", 1)], [MAN + "[cell_on_ctrl]", MAN + "[cell_on_var]"], {}),
    "M18_main_cell_any": ([(W2F, ' or (r.get("role", "main") == "main" and r["cell"] != "11")', "", 1)], [MAN + "[main_cell_not_11]"], {}),
    "M19_factorial_allowed_for_h": ([(W2F, 'team not in ("G", "I") + LATER_TEAMS:', 'team not in ("G", "I", "H") + LATER_TEAMS:', 1)], [MAN + "[factors_in_h]", MAN + "[factors_in_h_without_cells]"], {}),
    "M20_i_plan_not_required": ([(W2F, '    if team == "I" and not cr:', "    if False:", 1)], [MAN + "[i_without_cells]"], {}),
    "M21_factors_shape_not_checked": ([(W2F, "    if not (isinstance(factors, list) and len(factors) == 2 and all(", "    if False and not (isinstance(factors, list) and len(factors) == 2 and all(", 1)], [MAN + "[no_factors]", MAN + "[factors_one]", MAN + "[factors_not_str]"], {}),
    "M22_duplicate_cell_allowed": ([(W2F, "        if dup or miss or both:", "        if miss or both:", 1)], [MAN + "[cell_duplicate]"], {}),
    "M23_missing_cell_allowed": ([(W2F, "        if dup or miss or both:", "        if dup or both:", 1)], [MAN + "[cell_missing_00]", MAN + "[cell_missing_10]", MAN + "[second_set_incomplete]"], {}),
    "M24_c00_and_cell_00_allowed": ([(W2F, "        if dup or miss or both:", "        if dup or miss:", 1)], [MAN + "[c00_and_cell_00]"], {}),
    "M25_c00_exemption_dropped": ([(W2F, ' and not (c == "00" and c00 and not st)]', "]", 1)], ["test_known_g_factorial_with_c00"], {}),
    "M26_i_add_not_required": ([(W2F, '    if team == "I" and not any(r["cell"] == "add" and not r.get("set") for r in cr):', "    if False:", 1)], [MAN + "[i_without_add]", MAN + "[i_add_only_in_set]"], {}),
    "M27_add_in_set_counts": ([(W2F, 'r["cell"] == "add" and not r.get("set")', 'r["cell"] == "add"', 1)], [MAN + "[i_add_only_in_set]"], {}),
    "M28_roles_not_carried": ([(W2F, "            roles[r[\"id\"]] = ex[\"role\"] if list(ex) == [\"role\"] else ex", "            pass", 1)], ["test_known_h_minimal", "test_register_passes_w2_fields"], {}),
    "M29_roles_always_dict": ([(W2F, 'ex["role"] if list(ex) == ["role"] else ex', "ex", 1)], ["test_known_h_minimal", "test_known_g_ablx"], {}),
    # правила rmax / резерва / плана
    "R1_rmax_not_enforced": ([(W2F, "    if not 1 <= rows <= rmax:", "    if not 1 <= rows:", 1)], [RMAX], {}),
    "R2_rmax_from_w1": ([(W2F, "    if not 1 <= rows <= rmax:", "    if not 1 <= rows <= 8:", 1)], [RMAX + "[6]"], {}),
    "R3_reserve_not_enforced": ([(W2F, "    if used + rows > res:", "    if False:", 1)], [RES], {}),
    "R4_reserve_counts_w1_and_eval_keys": ([(W2F, 'a.startswith(own) and a.endswith(".registered") and a != key', 'a.startswith("S.W") and a != key', 1)], ["test_w2_does_not_need_s_rr", RES], {}),
    "R5_reserve_from_w1": ([(W2F, "    if used + rows > res:", "    if used + rows > 48:", 1)], [RES], {}),
    "R6_reserve_off_by_one": ([(W2F, "    if used + rows > res:", "    if used + rows >= res:", 1)], [RES], {}),
    "R7_plan_file_missing_allowed": ([(W2F, "    if not plan.exists():", "    if False:", 1)], ["test_plan_without_valid_w2n_refuses"], {}),
    "R8_plan_line_not_required": ([(W2F, "    if not m or set(kv) != KEYS:", "    if False:", 1)], ["test_plan_without_valid_w2n_refuses"], {}),
    "R9_plan_fields_not_validated": ([(W2F, '    if min(v.values()) < 1 or v["rmax"] > v["res"]:', "    if False:", 1)], ["test_plan_without_valid_w2n_refuses_and_wave_stays_w1[rmax_over_res]", "test_plan_without_valid_w2n_refuses_and_wave_stays_w1[zero]"], {}),
    # ключ, sha плана, ключ волны
    "K1_key_prefix_always_w1": ([(REGF, 'return "S.%s.%s.registered" % (WAVE[0], team)', 'return "S.W1.%s.registered" % team', 1)], [KNOWN, "test_teams_by_wave"], {}),
    "K2_plan_sha_not_recorded": ([(REGF, "plan_sha256=_sha(PLAN)", 'plan_sha256="0" * 64', 1)], [KNOWN], {}),
    "K3_w2_teams_not_refused_in_w1": ([(REGF, "    if team not in TEAMS:", "    if team not in TEAMS + tuple(\"GHIJ\"):", 1)], ["test_teams_by_wave"], {}),
    # волна не сброшена
    "V1_use_wave_w1_keeps_wave": ([(REGF, "    WAVE[0] = wave\n", '    if wave == "W2":\n        WAVE[0] = wave\n', 1)], ["test_use_wave_w1_restores_everything", ISO, CAN], {}),
    "V2_use_wave_w1_keeps_constants": ([(REGF, W1_BRANCH, "        pass\n", 1)], ["test_use_wave_w1_restores_everything", ISO], {}),
    "V3_wave_not_reset_after_test": ([], [ISO, CAN], {"W2T_NO_RESET": "1"}),
    "V4_unknown_wave_accepted": ([(REGF, '    if wave != "W1" and wave not in W2.WAVE_TEAMS:', "    if False:", 1)], ["test_use_wave_unknown_wave_refused"], {}),
    # G без --wave
    "G1_guard_team_gj_without_wave": ([(GF, 'if x in tuple(tm) else', 'if x in tuple("ABCDEFGHIJKLMNO") else', 1)], ["test_guard_team_gj_accepted_only_with_wave_w2", "test_guard_team_af_refused_with_wave_w2"], {}),
    "G2_queue_gj_without_wave": ([(QF, 'team in WAVE_TEAMS.get(wave, "")', 'team in "".join(WAVE_TEAMS.values())', 1)], ["test_queue_gj_accepted_only_with_wave_w2", "test_queue_main_wave_flag_and_team_letters"], {}),
    "G3_queue_main_ignores_wave": ([(QF, 'opt("--wave", "W1"))', 'opt("--wave", "W2"))', 1)], ["test_queue_main_wave_flag_and_team_letters"], {}),
    "G4_guard_main_wave_not_set": ([(GF, "    WAVE[0] = wave\n", "", 1)], ["test_guard_main_sets_wave_for_snapshot"], {}),
    "G5_guard_wave_global_not_reset_by_main": ([(GF, "    WAVE[0] = wave\n", '    WAVE[0] = wave if wave == "W2" else WAVE[0]\n', 1)], ["test_guard_main_sets_wave_for_snapshot"], {}),
    "S1_snapshot_w2_without_w1_results": ([(GF, '    if WAVE[0] != "W1":', "    if False:", 1)], ["test_snapshot_w2_guards_w1_results", "test_compare_w2_catches_changes_in_w1_inputs"], {}),
    "S2_snapshot_w2_without_w1_modules": ([(GF, "if p.name.startswith(mods)]", "if False]", 1)], ["test_snapshot_w2_guards_w1_results", "test_compare_w2_catches_changes_in_w1_inputs[w1_module]"], {}),
    "S3_snapshot_w1_includes_w1_results": ([(GF, '    if WAVE[0] != "W1":', "    if True:", 1)], ["test_snapshot_w2_guards_w1_results", "test_w1_change_not_a_violation_under_w1_wave"], {}),
    "S4_scan_w2_own_path_is_w1": ([(GF, '    if w:\n        return ("%s/%s" % (w, x))', '    if False:\n        return ("%s/%s" % (w, x))', 1)], ["test_guard_scan_w2_own_paths"], {}),
    "S5_scan_w2_foreign_import_regex_w1": ([(GF, FOREIGN, FOREIGN_W1, 1)], ["test_guard_scan_w2_imports", "test_guard_scan_w2_own_paths"], {}),
}


def _plant(name: str, edits, tmp_path: Path) -> Path:
    d = (SCRATCH if SCRATCH.parent.exists() else tmp_path) / name
    d.mkdir(parents=True, exist_ok=True)
    srcs = {}
    for f, old, new, cnt in edits:
        s = srcs.setdefault(f, (S18 / f).read_text(encoding="utf-8"))
        assert s.count(old) == cnt, "мутант %s: %r в %s найдено %d раз, ожидалось %d" % (name, old[:60], f, s.count(old), cnt)
        srcs[f] = s.replace(old, new)
    srcs.setdefault(REGF, (S18 / REGF).read_text(encoding="utf-8"))          # загрузчик тестов всегда берёт w1_reg.py из каталога
    if W2F in srcs:     # мутант w1_reg_w2: w1_reg грузит его копию из каталога мутанта
        root = "ROOT = Path(__file__).resolve().parents[2]"      # W14-INFRA: `w2_n` читает план W13 (GT не зарегистрирован) по ROOT — в копии мутанта ROOT обязан быть боевым
        assert srcs[W2F].count(root) == 1
        srcs[W2F] = srcs[W2F].replace(root, "ROOT = Path(%r)" % str(ROOT))
        imp = "from models_v2.s18 import w1_reg_w2 as W2\n"
        assert srcs[REGF].count(imp) == 1
        srcs[REGF] = srcs[REGF].replace(imp, "import importlib.util as _u\n_s = _u.spec_from_file_location('w1_reg_w2_mut', %r)\nW2 = _u.module_from_spec(_s)\n_s.loader.exec_module(W2)\n" % str(d / W2F))
    for f, s in srcs.items():
        (d / f).write_text(s, encoding="utf-8")
    return d


_FUT = {}


def _run(name, tmp_path):
    edits, _, env = MUTANTS[name]
    d = _plant(name, edits, tmp_path)
    return subprocess.run([sys.executable, "-W", "ignore", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfE", *TESTS], cwd=ROOT, env={**os.environ, "W1_MUT_DIR": str(d), **env}, capture_output=True, text=True)


def _result(name, tmp_path):
    """Все мутанты запускаются параллельно (6 потоков) при первом обращении — набор укладывается в лимит хука; каждый мутант — свой каталог и свой процесс."""
    if not _FUT:
        pool = ThreadPoolExecutor(6)
        for n in MUTANTS:
            _FUT[n] = pool.submit(_run, n, tmp_path)
    return _FUT[name].result()


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_mutant_is_caught(name, tmp_path):
    edits, must, env = MUTANTS[name]
    r = _result(name, tmp_path)
    if name == "HONEST":
        assert r.returncode == 0, r.stdout[-1500:]       # контроль силы: честная копия проходит (№ 184)
        return
    assert r.returncode != 0, "мутант %s не пойман" % name
    lines = [l for l in r.stdout.splitlines() if l.startswith(("FAILED", "ERROR"))]
    for t in must:
        assert any(t in l for l in lines), "мутант %s: тест %s не упал\n%s" % (name, t, r.stdout[-1500:])
