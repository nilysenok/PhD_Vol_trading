"""W9-X, честный `wx_chk`: замок и единственность допуска (на путях tmp_path), условия допуска на подложенных рядах, цена к F_A, леммы и сдвиг.
Seeds — в шапке `test_s18_wx_chkver.py`. Боевые ADMIT.* / `--admit` / `--lock-test` не вызываются."""
from __future__ import annotations

import test_s18_wx_chkver as C
import test_s18_wx_ver as V
from models_v2.s18 import wx_chk as XC


def test_seeds_thresholds_and_no_admit_range_outside_cfg():
    C.a_seeds(XC)
    C.a_ast_seeds((V.ROOT / "models_v2/s18/wx_chk.py").read_text(encoding="utf-8"))
    C.a_thresholds(XC)


def test_lock_written_before_calc(monkeypatch, tmp_path):
    C.a_admit_order(XC, monkeypatch, tmp_path)


def test_repeat_admit_refused_before_calc(monkeypatch, tmp_path):
    C.a_admit_refuse(XC, monkeypatch, tmp_path)


def test_exception_in_middle_keeps_lock(monkeypatch, tmp_path):
    C.a_admit_exception(XC, monkeypatch, tmp_path)


def test_admit_refused_without_wave_connection(monkeypatch, tmp_path):
    C.a_admit_unconnected(XC, monkeypatch, tmp_path)


def test_failed_precheck_is_recorded_not_admitted(monkeypatch, tmp_path):
    C.a_admit_failure_is_recorded(XC, monkeypatch, tmp_path)


def test_lock_content_has_documents_and_closure(monkeypatch, tmp_path):
    C.a_lock_content(XC, monkeypatch, tmp_path)


def test_write_in_guarded_dir_is_fail(monkeypatch, tmp_path):
    C.a_readonly_main(XC, monkeypatch, tmp_path)


def test_world_conditions_on_planted_series(monkeypatch):
    C.a_world_conditions(XC, monkeypatch)


def test_null_conditions_on_planted_costs(monkeypatch):
    C.a_null_conditions(XC, monkeypatch)


def test_cost_is_to_fa_on_active_unmasked_dates():
    C.a_cost(XC)


def test_lemma_check_of_chk_flags_penalised_intercept(monkeypatch):
    C.a_q2dup_flags_penalised_intercept(XC, monkeypatch)


def test_reg_reports_exactly_the_remarking_and_scan_clean():
    import test_s18_wx_regver as R
    R.a_k_reg(XC)
    assert XC.k_scan() == []


def test_pre_level_and_src_ok():
    assert XC.k_level() == [] and XC.k_src() == []
