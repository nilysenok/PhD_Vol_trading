"""W12-CL, `run` и `--check`: отказ без регистрации и при существующем выходе — до чтения данных и до любой записи (№ 174); `--check` только читает (№ 123);
полный `run` на синтетике с подменённым ссылочным rck в tmp; регистрация CL — только сухой разбор ролей на копии (боевые файлы не пишутся)."""
import importlib.util
import json
from pathlib import Path

import pytest

_s = importlib.util.spec_from_file_location("wcl_h", Path(__file__).with_name("test_s18_wcl_h.py"))
H = importlib.util.module_from_spec(_s)
_s.loader.exec_module(H)
W = H.RW
ROOT = Path(__file__).resolve().parents[1]
CL = ROOT / "docs/otchety/harj_struct/W12/CL"


def test_run_refuses_before_reading_data_and_before_any_write(tmp_path):
    H.inv_refuse(W, tmp_path)


def test_run_refuses_synthetic_with_foreign_rv_before_write(tmp_path):
    H.inv_run_synthetic_refused(W, tmp_path)


def test_run_refuses_warehouse_rv_mismatch_before_write(tmp_path):
    H.inv_run_rv_mismatch(W, tmp_path)


def test_run_full_on_synthetic_equals_walk_atomic_and_reports_counters(tmp_path):
    H.inv_run_ok(W, tmp_path)


def test_check_reads_only(tmp_path):
    H.inv_check(W, tmp_path)


def test_battle_out_dir_not_created_by_these_tests():
    """Боевой каталог выходов CL не создаётся ни одним из тестов (проверка вне `run`: каталога нет, если координатор не запускал счёт)."""
    if (ROOT / "data/regen/harj_struct/W12/CL").exists():
        pytest.skip("боевой счёт CL уже выполнен координатором — условие неприменимо")
    assert not W.OUT.exists()


def test_reg_json_rows_and_card_sha_are_consistent():
    reg = json.loads((CL / "REG.json").read_text())
    ids = [r["id"] for r in reg["rows"]]
    assert reg["team"] == "CL" and ids == ["W12-CL-HARQJ", "W12-CL-RGARCH"] and list(W.VARS.values()) == ids
    import hashlib
    assert hashlib.sha256((CL / "CARD.md").read_bytes()).hexdigest() == reg["card_sha256"]
    assert [r["role"] for r in reg["rows"]] == ["main", "abl"] and reg["rows"][1]["kind"] == "retrain" and reg["rows"][1]["part"] == "mod"


def test_registrar_and_evaluator_accept_cl_roles_read_only():
    """Роли REG.json принимаются регистратором (`load_reg`, только чтение; волна переключается и возвращается) и грамматикой оценщика (`w1_eval_cfg._rows_from`)."""
    from models_v2.s18 import w1_eval_cfg as EC
    from models_v2.s18 import w1_reg as R
    assert R.WAVE[0] == "W1", "волна протекла из соседнего теста (№ 43/52)"
    try:
        R.use_wave("W12")
        rows, _, _, roles = R.load_reg("CL", CL)
    finally:
        R.use_wave("W1")
    assert R.WAVE[0] == "W1" and [r[0] for r in rows] == ["W12-CL-HARQJ", "W12-CL-RGARCH"]
    assert roles["W12-CL-HARQJ"] == "main" and roles["W12-CL-RGARCH"]["role"] == "abl"
    rr = EC._rows_from(json.loads((CL / "REG.json").read_text())["rows"])
    assert [r["role"] for r in rr] == ["main", "abl"] and EC.abl_of(rr) == "W12-CL-RGARCH"
