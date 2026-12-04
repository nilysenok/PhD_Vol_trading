"""HARJ-ITOG: экспортированные ряды равны исходным (значения, sha в README), М17 из выгруженных файлов равен доложенному; файлы не игнорируются git; реестр теста 2019 (до счёта, без дублей)."""
from __future__ import annotations

import hashlib
import subprocess

import pandas as pd
import pytest

from models_v2.gl3v.common import reestr
from models_v2.gl3v.harj_itog import it_data as Dt, it_export as X, it_metr as M, it_reg as R, it_spec as S

pytestmark = pytest.mark.skipif(not (S.RYADY / "README.md").exists(), reason="ряды ещё не выгружены (`--out`)")


@pytest.mark.parametrize("h", S.HORIZONS)
def test_exported_equals_source(h):
    src = X.frame(Dt.cell(S.SELECTED, h, "full"))
    pq = pd.read_parquet(S.RYADY / X.name(h, "parquet"))
    cs = X.read_csv(S.RYADY / X.name(h, "csv"))
    for d in (pq, cs):
        assert list(d.columns) == X.COLS and len(d) == len(src)
        pd.testing.assert_frame_equal(d.reset_index(drop=True), src, check_exact=True, check_dtype=False)
    assert X.m17_self(cs) == pytest.approx(M.m17_of(Dt.cell(S.SELECTED, h, "full")), abs=1e-12)
    assert pd.to_datetime(pq["date"]).dt.year.between(2017, 2025).all()


def test_mutant_changed_value_detected():
    src = X.frame(Dt.cell(S.SELECTED, 5, "full"))
    bad = src.copy()
    bad.loc[10, "f"] *= 1.0 + 1e-9
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(bad, src, check_exact=True)


def test_readme_sha_and_ignore():
    text = (S.RYADY / "README.md").read_text(encoding="utf-8")
    for h in S.HORIZONS:
        for ext in ("parquet", "csv"):
            f = S.RYADY / X.name(h, ext)
            assert hashlib.sha256(f.read_bytes()).hexdigest() in text and f.name in text
        q = M.m17_of(X.read_csv(S.RYADY / X.name(h, "csv")))
        assert f"h{h} = {q:.6f}" in text
    paths = [str(f) for f in sorted(S.RYADY.iterdir())]
    r = subprocess.run(["git", "check-ignore", *paths], cwd=S.ROOT, capture_output=True, text=True)
    assert r.returncode == 1 and r.stdout == "" and len(paths) == 7  # 1 — ни один путь не игнорируется


def test_registry_before_calc(tmp_path, monkeypatch):
    path = tmp_path / "REESTR.csv"
    monkeypatch.setattr(S, "REGISTRY", path)
    with pytest.raises(SystemExit):
        R.need_registered()  # расчёт без регистрации запрещён
    ids = R.register_all()
    assert len(ids) == 6 and all(".T2019.h" in i for i in ids)
    R.need_registered()
    with pytest.raises(SystemExit):
        R.register_all()  # повторная регистрация — отказ без записи
    assert sum(r["kind"] == "reg" for r in reestr.read(path)) == 6
    R.record(S.SELECTED, 1, 0.35)
    with pytest.raises(reestr.RegistryError):
        R.record(S.SELECTED, 1, 0.35)  # результат — один
    monkeypatch.setattr(S, "code_sha", lambda: "0" * 64)
    with pytest.raises(SystemExit):
        R.need_registered()  # правка счётного кода после регистрации — стоп


def test_real_registry_has_pairs_once():
    rows = [r for r in reestr.read(reestr.REESTR) if r["id"] in S.T2019_ID.values() and r["kind"] == "reg"]
    assert len(rows) == 6 and len({(r["id"], r["h"]) for r in rows}) == 6
