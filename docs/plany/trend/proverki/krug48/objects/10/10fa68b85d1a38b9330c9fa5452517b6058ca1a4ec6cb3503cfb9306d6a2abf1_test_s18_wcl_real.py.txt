"""W12-CL, цель на реальном складе (только чтение): RV склада на t⁺ = rv `rck.parquet` побитно; признаки определены на всех d; sha и состав rck сверяются до использования.
Прогнозы на реальной RV здесь не считаются (до регистрации CL — запрет раскрытия результата)."""
import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

_s = importlib.util.spec_from_file_location("wcl_h", Path(__file__).with_name("test_s18_wcl_h.py"))
H = importlib.util.module_from_spec(_s)
_s.loader.exec_module(H)
W = H.RW


@pytest.fixture(scope="module")
def real():
    if not W.WFD.RCK.exists():
        pytest.skip("нет rck.parquet на этой машине")
    st = W.WFD.RCK.stat()
    fr = W.frame_real()
    day = W.load_day()
    yield day, fr
    st2 = W.WFD.RCK.stat()
    assert (st.st_mtime_ns, st.st_size) == (st2.st_mtime_ns, st2.st_size), "rck изменён тестом"


def test_target_rv_of_store_equals_rck_bitwise_and_features_defined(real):
    day, fr = real
    r = W.inputs(*real)
    assert r["rv_equal_rck"] is True and r["d_features_nan"] == 0 and len(fr) == W.WFD.N_D == 2198
    pt = np.searchsorted(day["date"], fr["t_plus"].to_numpy("datetime64[ns]"))
    assert np.array_equal(day["rv"][pt], fr["rv"].to_numpy(float))
    assert np.array_equal(day["date"][pt], fr["t_plus"].to_numpy("datetime64[ns]"))


def test_target_is_rv_of_target_day_not_of_d(real):
    day, fr = real
    pd_ = np.searchsorted(day["date"], fr["d"].to_numpy("datetime64[ns]"))
    assert not np.array_equal(day["rv"][pd_], fr["rv"].to_numpy(float))


def test_frame_real_refuses_wrong_sha(monkeypatch):
    monkeypatch.setattr(W.WFD, "RCK_SHA", "0" * 64)
    with pytest.raises(SystemExit):
        W.frame_real()


def test_frame_real_refuses_wrong_pair_list(monkeypatch):
    monkeypatch.setattr(W.WFD, "SHA_DT", "0" * 64)
    with pytest.raises(SystemExit):
        W.frame_real()


@pytest.mark.skipif(not os.environ.get("WCL_SLOW"), reason="WCL_SLOW=1: боевая вставка внешнего пути")
def test_cli_inputs_rc0():
    assert W.main(["--inputs"]) == 0
