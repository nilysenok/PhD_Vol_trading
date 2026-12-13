"""E5T: медленные проверки (`DRE2_SLOW=1`): реальные запуски всех `--check-arx` подпроцессами (rc 0, «ok», снимок), E2-ARX3 (основная сессия достаточна), PIT 2022-03 и cm_at на историческом cut.
Цены дней > 2026-11-10 не читаются: срез архива r2. Запись `--check-arx` dre2_run — только в tmp (`--runlog`)."""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from dre2_helpers import ROOT, SLOW, guard  # noqa: F401
from dre2_mid_helpers import PARAM, data, month_start, same

pytestmark = SLOW


def run_cli(args, retry=1):
    for i in range(retry + 1):
        r = subprocess.run([sys.executable, "-W", "ignore", "-m"] + args, cwd=str(ROOT), capture_output=True, text=True)
        if r.returncode == 0 or "снимок" not in r.stdout + r.stderr or i == retry:     # снимок data/fwd2 может измениться от параллельной загрузки E1 — повтор
            return r


@pytest.mark.parametrize("mod,args,ok", [
    ("models_v2.s19.dre2_src", ["--check-arx"], "ok: Src2 = fwd_src.Src побитно"),
    ("models_v2.s19.dre2_cal", ["--check"], "ok: cal_at(2026-11-10) = calendar.parquet побитно"),
    ("models_v2.s19.dre2_frame", ["--check-arx"], "dre2_frame --check-arx: ok"),
    ("models_v2.s19.dre2_mid", ["--check-arx"], "dre2_mid --check-arx: ok"),
])
def test_cli_check_arx_real_run_rc0(mod, args, ok):
    r = run_cli([mod] + args)
    assert r.returncode == 0 and ok in r.stdout, (r.stdout[-400:], r.stderr[-400:])


def test_cli_run_check_arx_e4b_chain_rc0(tmp_path):
    r = run_cli(["models_v2.s19.dre2_run", "--check-arx", "--runlog", str(tmp_path / "rl.jsonl")])
    assert r.returncode == 0 and r.stdout.strip().endswith("ok") and "check-arx E4b" in r.stdout, (r.stdout[-400:], r.stderr[-400:])
    assert "'w8': 'exact'" in r.stdout and "'dre': 'exact'" in r.stdout and "'drr': 'exact'" in r.stdout and "'w9': 'exact'" in r.stdout


def _deep_eq(a, b, path="x"):
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b, check_exact=True)
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            _deep_eq(a[k], b[k], "%s.%s" % (path, k))
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape and (a.tobytes() == b.tobytes() if a.dtype.kind != "f" else np.array_equal(a, b, equal_nan=True)), path
    elif hasattr(a, "__dataclass_fields__"):
        for f in a.__dataclass_fields__:
            _deep_eq(getattr(a, f), getattr(b, f), "%s.%s" % (path, f))
    elif isinstance(a, (pd.Index, pd.Series)):
        assert a.equals(b), path
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b), path
        for i, (u, v) in enumerate(zip(a, b)):
            _deep_eq(u, v, "%s[%d]" % (path, i))
    else:
        assert a == b, path


def test_arx3_main_session_is_sufficient_nodes_on_mainonly_equal_nodes_on_full_src():
    from models_v2.s17 import fwd_k1, fwd_k23, fwd_store
    from models_v2.s18 import c_data, wdr_data
    from models_v2.s17.fwd_src import Src
    from models_v2.s19.dre2_src import MainOnly
    full, mo, cut = Src(), MainOnly(), pd.Timestamp("2026-11-10")
    assert len(mo.bars("SBER", cut)) < len(full.bars("SBER", cut)), "MainOnly обязан быть короче полного"
    _deep_eq(fwd_k1.build_daily_sber(cut, full), fwd_k1.build_daily_sber(cut, mo))
    _deep_eq(fwd_store.build_store(cut, full), fwd_store.build_store(cut, mo))
    _deep_eq(c_data.build_inputs(cut, full), c_data.build_inputs(cut, mo))
    pa, pb = (wdr_data.prepare(s.bars("SBER", cut), s.index_days(cut)) for s in (full, mo))
    _deep_eq(pa, pb)
    sess = list(range(len(pa["days"]) - 3, len(pa["days"])))
    _deep_eq(wdr_data.build_prep(pa, sessions=sess), wdr_data.build_prep(pb, sessions=sess))
    c9, c10 = pd.Timestamp("2026-11-09"), pd.Timestamp("2026-11-10")
    pd.testing.assert_frame_equal(fwd_k23.build_k23(c9, full, dates=[c9], t_next=c10), fwd_k23.build_k23(c9, mo, dates=[c9], t_next=c10), check_exact=True)


def test_pit_2022_03_pairs_after_D_do_not_change_rows_up_to_D():
    from dre2_mid_helpers import M
    D = data()
    X, FEAT = D["X"], D["FEAT"]
    a = month_start("2022-03")
    Dd = X["d"][a]
    x2, f2 = X.copy(), FEAT.copy()
    late = (x2["t_plus"] > Dd).to_numpy()
    x2.loc[late, "rv"] *= 7.0
    f2.loc[f2.index > Dd, ["c", "p", "rv"]] *= 7.0
    w5a, gapa = M.w5_at(X, D["PIT"], D["CANON"])
    w5b, gapb = M.w5_at(x2, D["PIT"], D["CANON"])
    assert same(w5a.loc[(X["d"] <= Dd).to_numpy(), ["beta", "F"]], w5b.loc[(X["d"] <= Dd).to_numpy(), ["beta", "F"]])
    ra, _ = M.rck_at(X, gapa, FEAT, w5a, positions={a})
    rb, _ = M.rck_at(x2, gapb, f2, w5b, positions={a})
    cols = [c for c in PARAM if c in ra.columns]
    assert same(ra.loc[a:a, cols + ["C"]], rb.loc[a:a, cols + ["C"]])


def test_cm_at_historical_cut_is_prefix_of_saved_feat():
    from dre2_mid_helpers import M
    from models_v2.s17.fwd_src import Src
    cut = pd.Timestamp("2026-10-15")
    cs, feat = M.cm_at(cut, Src())
    assert same(feat, data()["FEAT"].loc[:cut])
