"""Тестировщик DX (Ж-304): реальные ряды (только чтение), `--check` без записи, изоляция от пути прогноза (№ 119), отчёт из таблиц.
Тесты ничего не пишут в `docs/` и `data/`; снимок до/после — sha файлов (класс № 204 г)."""
import ast
import hashlib
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.s18 import dre_dx as DX
from models_v2.s18 import dre_dx_feat as FE

ROOT = Path(__file__).resolve().parents[1]
DRE = ROOT / "docs/otchety/harj_struct/DRE"
DXD = DRE / "DX"


def snap() -> dict:
    fs = [p for p in DRE.rglob("*") if p.is_file()] + [ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", ROOT / "docs/otchety/harj_x1/ALL_TRIALS.csv"]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in fs}


@pytest.fixture(scope="module")
def real():
    cap = {}
    orig = FE.features

    def spy(A):
        cap["A"] = A
        return orig(A)
    FE.features = spy
    try:
        res = DX.compute()
    finally:
        FE.features = orig
    return res, cap["A"]


def test_delta_pct_equals_hist_t1_to_12_digits_and_minus_0885(real):
    res, _ = real
    h = pd.read_csv(DRE / "DRE_HIST_T1.csv", comment="#").set_index("base")
    dp = res["ctx"]["dpct"]
    assert float("%.12g" % dp) == float(h.loc["W9-U1n", "delta_pct"]) and round(dp, 3) == -0.885
    t1 = res["tabs"]["t1"]
    allr = t1[(t1["period"] == "all") & (t1["group"] == "все")].iloc[0]
    assert float("%.12g" % allr["contrib_dre"]) == float(h.loc["W9-U1n", "delta_pct"]) and allr["n"] == 2198
    assert float("%.12g" % allr["q_dre"]) == float(h.loc["W9-U1n", "qlike_dre"]) and float("%.12g" % allr["q_w9"]) == float(h.loc["W9-U1n", "qlike_base"])


def test_real_identities_and_groups_sum(real):
    res, _ = real
    c, t = res["ctx"], res["tabs"]
    assert max(res["ident"].values()) < 1e-10 and len(res["ident"]) >= 20
    g = t["t1"][(t["t1"]["period"] == "all") & (t["t1"]["group"] != "все")]
    assert g["n"].sum() == 2198 and g["contrib_dre"].sum() == pytest.approx(c["dpct"], abs=1e-10)
    for f, gg in t["t4"].groupby("feature"):
        assert gg["n"].sum() == 2198 and gg["contrib_dre"].sum() == pytest.approx(c["dpct"], abs=1e-10), f
    assert set(t["t4"]["feature"]) == set(FE.FEATURES)
    # независимый счёт вклада «повышение»: 100·Σ(L_DRe − L_W9)/(n·Q_W9)
    up = c["a"] > 0
    own = 100.0 * float(np.sum((c["Le"] - c["L0"])[up])) / (2198 * float(c["L0"].mean()))
    assert float(g[g["group"] == "повышение (a>0)"]["contrib_dre"].iloc[0]) == pytest.approx(own, abs=1e-12)
    assert (c["a"] == 0).sum() == (c["b"] == 0).sum()            # DRr неактивна ровно там же (на этом держится Σ T2/T3 для DRr)


def test_real_features_are_pit(real):
    _, A = real
    base = FE.features(A)["lab"]
    for K in (400, 900, 1500, 2100):
        for s in (40.0, 0.02):
            B = {k: np.array(v) for k, v in A.items()}
            B["rv"][K:] = A["rv"][K:] * s
            for k, f in (("F0", 2.0), ("Fe", 3.0), ("Fr", 5.0)):
                B[k][K + 1:] = A[k][K + 1:] * f
            B["x"][K + 1:] = A["x"][K + 1:] * 10 + 7
            cor = FE.features(B)["lab"]
            for f in FE.FEATURES:
                assert (base[f][:K + 1] == cor[f][:K + 1]).all(), (f, K, s)


def test_check_rc0_and_writes_nothing():
    before = snap()
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.s18.dre_dx", "--check"], cwd=ROOT, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and r.stdout.startswith("OK"), r.stdout + r.stderr
    assert snap() == before


def test_check_catches_substituted_number_in_report(monkeypatch):
    before = snap()
    assert DX.check() == []
    orig = DX.MD.report
    monkeypatch.setattr(DX.MD, "report", lambda *a, **k: re.sub(r"(\d),(\d{3})\b", r"\1,\g<2>1", orig(*a, **k), count=1))   # подмена одного числа в тексте
    bad = DX.check()
    assert len(bad) == 1 and "DX_REPORT.md" in bad[0]
    assert snap() == before


def test_report_numbers_come_from_tables(real):
    res, _ = real
    tx = DX.texts(res)
    t1, rep = res["tabs"]["t1"], tx["DX_REPORT.md"]
    r = t1[(t1["period"] == "all") & (t1["group"] == "повышение (a>0)")].iloc[0]
    for col, k in (("contrib_dre", 3), ("contrib_drr", 3), ("q_dre", 4)):
        assert DX.MD.f(r[col], k) in rep
    for n, s in tx.items():                                     # файлы на диске = генератору (числа не вписаны руками)
        assert (DXD / n).read_text(encoding="utf-8") == s, n
    csv = pd.read_csv(DXD / "DX_T1.csv", comment="#")
    assert float(csv[(csv["period"] == "all") & (csv["group"] == "повышение (a>0)")]["contrib_dre"].iloc[0]) == pytest.approx(r["contrib_dre"], abs=1e-9)


# ---------- изоляция: путь прогноза не импортирует dre_dx* (№ 119) ----------
def imports_dx(src: str) -> bool:
    for nd in ast.walk(ast.parse(src)):
        if isinstance(nd, ast.Import) and any("dre_dx" in a.name for a in nd.names):
            return True
        if isinstance(nd, ast.ImportFrom) and ("dre_dx" in (nd.module or "") or any("dre_dx" in a.name for a in nd.names)):
            return True
        if isinstance(nd, ast.Constant) and isinstance(nd.value, str) and "dre_dx" in nd.value:
            return True
    return False


def forecast_path() -> list:
    s18 = ROOT / "models_v2/s18"
    ps = sorted((ROOT / "models_v2/s19").glob("*.py")) + sorted(s18.glob("wdr_*.py")) + sorted(s18.glob("wx_*.py"))
    return [p for p in ps if not p.name.startswith("dre_dx")]


def test_forecast_path_does_not_import_dre_dx():
    ps = forecast_path()
    assert len(ps) >= 10
    assert [p.name for p in ps if imports_dx(p.read_text(encoding="utf-8"))] == []


def test_isolation_scanner_catches_mutants():
    src = next(p for p in forecast_path() if p.name.startswith("wdr_")).read_text(encoding="utf-8")
    for add in ("from models_v2.s18 import dre_dx_tab", "import models_v2.s18.dre_dx as X", "from models_v2.s18.dre_dx_feat import ztilde",
                "import importlib\nM = importlib.import_module('models_v2.s18.' + 'dre_dx'[:6] + 'dre_dx')"):
        assert imports_dx(src + "\n" + add + "\n"), add
    assert not imports_dx(src)
