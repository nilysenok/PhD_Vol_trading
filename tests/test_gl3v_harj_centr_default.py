"""HARJ-CENTR, T2 (гейт G1): клетка по умолчанию (0,625; 1-5; 66; 1,0) даёт ряды K11.Jl15 побитно. sha256 шести файлов `ITOG2/ryady/HARJ_K11.Jl15_h*.parquet` и `..._T2019_h*.parquet` зафиксированы КОНСТАНТАМИ
(взяты из `ITOG2/ryady/README.md`, не читаются из него) и сверяются с пересчётом движка на реальной панели; кроме того все столбцы рядов `POD/K11` (dev, full, тест 2019) равны побитно. Мутанты — копии модулей с подложенной правкой
(умолчание: окно, степень, лаги; сдвиг лага; J_t выпал; порог фильтра) — обязаны уронить проверку."""
from __future__ import annotations

import hashlib

import pandas as pd
import pytest

from models_v2.gl3v.harj_centr import ct_dvizhok as CD, ct_shagi as SH, ct_spec as S
from models_v2.gl3v.harj_k3 import k3_dvizhok as D
from tests.test_gl3v_harj_centr_kit import killed_assert, load_mutant

SHA = {"HARJ_K11.Jl15_h1.parquet": "44f79a9669a7e6905780a5e31299e17a326eb08827eb8305324896b1599c153b",
       "HARJ_K11.Jl15_h5.parquet": "0eeddbad2152550688a68ace3d9f1d83628d42ea6cf3f3fdff09062882e31388",
       "HARJ_K11.Jl15_h22.parquet": "8584c5d62bf00c899e212d6ccd5550200165295470174ff25cd2fa19801945eb",
       "HARJ_K11.Jl15_T2019_h1.parquet": "c3b626e2aace7a16da3e2ec1a2645df21e99cdf1e7ecdcaae0f7841059986096",
       "HARJ_K11.Jl15_T2019_h5.parquet": "943a477d894b4a338f6f015c9d67de9398ffedc09e0df26f8e51762f078bd366",
       "HARJ_K11.Jl15_T2019_h22.parquet": "5d04760692f6a3a144ea27cadbf2d69e73cff3d54363663e36a67169f748e20a"}
COLS = ["ticker", "date", "tp", "f", "rv", "step", "repl"]
ROL = {2018: "val2018", 2019: "test2019"}
CD_MOD, SP_MOD = "models_v2.gl3v.harj_centr.ct_dvizhok", "models_v2.gl3v.harj_centr.ct_spec"


@pytest.fixture(scope="module")
def panel():
    return D.load_panel("full")


def ryad(fr: pd.DataFrame) -> pd.DataFrame:
    d = fr[COLS].copy()
    d["date"], d["tp"] = pd.to_datetime(d["date"]), pd.to_datetime(d["tp"])
    return d.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)


def ryad_t(fr: pd.DataFrame) -> pd.DataFrame:
    d = ryad(fr.assign(step=S.P.TEST_YEAR))
    d["step"] = d["step"].astype("int64")
    d["rol"] = d["date"].dt.year.map(ROL)
    return d[COLS + ["rol"]]


def sha_six(CDm, c, p, folder) -> dict:
    """{имя файла ITOG2: sha256 пересчитанного parquet} — теми же правилами записи, что `harj_itog2.i2_ryady`."""
    out = {}
    for h in S.HORIZONS:
        for name, d in ((f"HARJ_K11.Jl15_h{h}.parquet", ryad(CDm.forecast(p, c, h, "full")[0])), (f"HARJ_K11.Jl15_T2019_h{h}.parquet", ryad_t(CDm.run_test(p, c, h)[0]))):
            d.to_parquet(folder / name, index=False)
            out[name] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    return out


def check_sha(CDm, c, p, folder) -> None:
    got = sha_six(CDm, c, p, folder)
    assert got == SHA, {k: (got[k][:12], SHA[k][:12]) for k in SHA if got[k] != SHA[k]}


def test_default_cell_is_k11_base():
    c = S.default_cell()
    assert c.fields == (0.625, (1, 5), 66, 1.0) and c.jcols == ("jump", "jump_lag1", "jump_lag5") and c.param == 7 and c.win_rows == 22
    assert c.okno_let == 5.5 and c.lam == 0.625


def test_six_ryady_sha256_equal_constants(panel, tmp_path):
    check_sha(CD, S.default_cell(), panel, tmp_path)


def test_all_columns_bitwise_equal_pod_k11(panel):
    SH.reset()
    c = S.default_cell(12)
    for h in S.HORIZONS:
        for scope, p in (("dev", D.load_panel("dev")), ("full", panel)):
            ref = pd.read_parquet(S.POD_REF / f"K11.Jl15.h{h}.{scope}.parquet")
            assert SH.same_frame(CD.forecast(p, c, h, scope)[0], ref), f"h{h} {scope}"
        assert SH.same_frame(CD.run_test(panel, c, h)[0], pd.read_parquet(S.POD_REF / f"K11.Jl15.T2019_h{h}.parquet")), f"h{h} test"


def test_control_step_reports_six_of_nine_bitwise(monkeypatch):
    SH.reset()
    monkeypatch.setattr(SH, "LOAD", D.load_panel)
    res = SH.control(12)
    assert len(res) == 9 and all(res.values()), res


def _mut(mod, old, new, tag):
    return load_mutant(mod, old, new, tag)


def test_mutant_default_window_67_breaks_sha(panel, tmp_path):
    m = _mut(SP_MOD, "BASE_KEY = (0.625, (1, 5), 66, 1.0)", "BASE_KEY = (0.625, (1, 5), 67, 1.0)", "w67")
    assert killed_assert(check_sha, CD, m.default_cell(), panel, tmp_path)


def test_mutant_default_lambda_breaks_sha(panel, tmp_path):
    m = _mut(SP_MOD, "BASE_KEY = (0.625, (1, 5), 66, 1.0)", "BASE_KEY = (0.6251, (1, 5), 66, 1.0)", "lam")
    assert killed_assert(check_sha, CD, m.default_cell(), panel, tmp_path)


def test_mutant_default_lags_breaks_sha(panel, tmp_path):
    m = _mut(SP_MOD, "BASE_KEY = (0.625, (1, 5), 66, 1.0)", "BASE_KEY = (0.625, (1, 5, 22), 66, 1.0)", "lag22")
    assert killed_assert(check_sha, CD, m.default_cell(), panel, tmp_path)


@pytest.mark.parametrize("old,new,tag", [("shift(k)", "shift(k + 1)", "lag6"), ("[p[\"jump\"].to_numpy(dtype=float)] + [lag_col(p, k) for k in c.lagi]", "[lag_col(p, k) for k in c.lagi]", "nojt"),
                                         ("(z > k_up * hi)", "(z > k_up * hi * 1.01)", "thr")])
def test_mutants_in_engine_break_sha(panel, tmp_path, old, new, tag):
    m = _mut(CD_MOD, old, new, tag)
    assert killed_assert(check_sha, m, S.default_cell(), panel, tmp_path)
