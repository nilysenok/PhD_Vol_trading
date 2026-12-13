"""W8-U, честный `wu_chk`: замок, отказы, seeds, пороги, малый прогон условий допуска, только чтение. Боевые ADMIT.* не трогаются."""
from __future__ import annotations

import test_s18_wu_chkver as C
import test_s18_wu_ver as V
from models_v2.s18 import wu_chk as CH


def test_seeds_admit_only_in_admit_cfg():
    C.a_seeds(CH)
    for mod in ("wu_chk", "wu_walk"):
        C.a_ast_seeds((V.ROOT / ("models_v2/s18/%s.py" % mod)).read_text(encoding="utf-8"))


def test_thresholds_as_in_card():
    C.a_thresholds(CH)


def test_lock_before_calculation(monkeypatch, tmp_path):
    C.a_admit_order(CH, monkeypatch, tmp_path)


def test_repeat_admit_refused_before_calculation(monkeypatch, tmp_path):
    C.a_admit_refuse(CH, monkeypatch, tmp_path)


def test_exception_keeps_lock(monkeypatch, tmp_path):
    C.a_admit_exception(CH, monkeypatch, tmp_path)


def test_lock_has_documents_and_closure_hashes(monkeypatch, tmp_path):
    C.a_lock_content(CH, monkeypatch, tmp_path)


def test_checks_are_read_only(monkeypatch, tmp_path):
    C.a_readonly_main(CH, monkeypatch, tmp_path)


def test_syn_conditions_and_zero_correction_fails(monkeypatch):
    C.a_syn_conditions(CH, monkeypatch)


def test_cost_is_to_fa_on_active_unmasked():
    C.a_cost(CH)
