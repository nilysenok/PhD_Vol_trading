"""Р7-K10, K10-4/K10-5: одна методика DM (STAT_CARD), N Холма цикла по своим строкам (№ 178/215), отчёт против таблиц и `--check` только читает (№ 123). Читает боевые ряды и реестр (только чтение);
пишет только в tmp_path."""
from __future__ import annotations

import hashlib
import shutil

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.stat import core
from models_v2.gl3v.t4c10 import ladder10 as LD, rep10, stat10 as S
from models_v2.gl3v.t4c2 import rule as R
from models_v2.gl3v.t4c9 import stat9 as S9


def synth_key(seed=1, nt=17, m=320):
    rng = np.random.default_rng(seed)
    key = pd.DataFrame({"date": np.tile(pd.bdate_range("2018-01-02", periods=m), nt), "ticker": np.repeat([f"T{i:02d}" for i in range(nt)], m)})
    key["y"] = np.exp(-8 + rng.normal(0, 0.3, len(key)))
    key["tp"] = key["date"] + pd.offsets.BDay(1)
    base = np.log(key["y"].to_numpy()) + rng.normal(0, 0.4, len(key))
    alt = np.log(key["y"].to_numpy()) + rng.normal(0, 0.35, len(key))
    return key, base, alt


def test_single_dm_methodology_r1_equals_stat_card_and_old_is_reference_only():
    key, base, alt = synth_key()
    r = S.r1_row({"key": key, "h": 1}, {"B0": base, "X": alt}, "X", "B0", (), True, "S1")
    L = R._L(key, {"B": base, "X": alt})
    dm = core.dm_from_d(S9.d_series(L, "B", "X"), 1)
    assert r["p_dm"] == pytest.approx(dm["p1"], rel=1e-12) and r["lag"] == dm["lag"] and r["T"] == dm["T"]
    assert r["p_old"] != r["p_dm"]                                      # прежняя методика (лаг max(h−1,1), N(0,1)) — только справочно
    c = S.compare(key, 1, base, alt)
    assert c["p_dm"] == pytest.approx(dm["p1"], rel=1e-12) and c["mde_pct"] == pytest.approx(2.123 * c["se_pct"])


def test_holm_n_is_declared_cycle_n():
    ps = {"a": 0.004, "b": 0.5}
    assert S.holm(ps, 22)["a"] == pytest.approx(0.088) and S.holm(ps, 2)["a"] == pytest.approx(0.008)
    assert LD.n_comparisons() == 22


def test_n_cycle_counts_own_rows_not_registry_tail(tmp_path):
    p = tmp_path / "REESTR.csv"
    shutil.copy(reestr.REESTR, p)
    n0 = rep10.n_cycle(p)
    reestr.register("T9X.LATER", "T9", "C1", "dev", "c", "p", "", p, h=1)          # чужая регистрация после цикла
    reestr.register("T9X.LATER2", "T9", "C1", "dev", "c", "p", "", p, h=22)
    n1 = rep10.n_cycle(p)
    assert n0["N"] == n1["N"] == 22 and n0["всего"] == n1["всего"] == 27 and n0["программа"] == n1["программа"]           # хвост реестра не меняет N


def test_n_cycle_excludes_b0_and_g_and_mutation_max_over_keys_differs(tmp_path):
    n = rep10.n_cycle()
    rows = reestr.read()
    own = [r for r in rows if r["kind"] == "reg" and r["scope"] == "dev" and r["id"].startswith("T4C10")]
    assert n["N"] == len(own) - sum(1 for r in own if r["id"].split(".")[-1] in LD.NOT_HYP) == 22
    assert len({(r["id"], r["h"]) for r in rows if r["kind"] == "reg" and r["scope"] in reestr.COUNTED_SCOPES}) + reestr.n_prior() > n["N"]    # «максимум по ключам / вся программа» — другое число


def snap(paths):
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def test_check_is_read_only_dev():
    files = sorted(rep10.DOC.glob("C10_*")) + [reestr.REESTR] + sorted(rep10.IO.OUT.glob("T4C10H*"))
    h0 = snap(files)
    rep10.main(["--check", "dev"])
    assert h0 == snap(files) and sorted(p.name for p in rep10.DOC.iterdir()) == sorted({p.name for p in rep10.DOC.iterdir()})


def test_substituted_number_in_report_is_caught(tmp_path):
    out = rep10.outputs()
    for name in ("C10_DEV.md", "C10_R1.csv"):
        (tmp_path / name).write_text(out[name], encoding="utf-8")
    assert rep10.R9.sync({k: v for k, v in out.items() if k in ("C10_DEV.md", "C10_R1.csv")}, True, tmp_path) == []
    bad = dict(out)
    bad["C10_DEV.md"] = out["C10_DEV.md"].replace("0.2634", "0.2534", 1)
    assert rep10.R9.sync({"C10_DEV.md": bad["C10_DEV.md"]}, True, tmp_path) == ["C10_DEV.md"]
    bad["C10_R1.csv"] = out["C10_R1.csv"].replace("True", "False", 1)
    assert rep10.R9.sync({"C10_R1.csv": bad["C10_R1.csv"]}, True, tmp_path) == ["C10_R1.csv"]


def test_runner_decision_equals_recomputed_r1_and_order_rule():
    for h in LD.CALC_HS:
        u = rep10.load_unit(h)
        res = rep10.rows_again(u)
        want = next((s for s in LD.ORDER[h] if res[s]["pass"]), "B0")
        assert want == u["f_name"] and np.array_equal(u["series"]["F"], u["series"][want])


def test_full_header_takes_shas_from_registry_record_not_live_module():
    n = rep10.n_cycle()
    first = next(r for r in reestr.read() if r["kind"] == "reg" and r["id"].startswith("T4C10") and r["scope"] == "dev")
    assert n["code_sha"] == first["code_sha"][:12] and n["params_sha"] == first["params_sha"][:12]
    assert "code_sha " + n["code_sha"] in rep10.outputs()["C10_DEV.md"]
