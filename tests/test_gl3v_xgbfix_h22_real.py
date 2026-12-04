"""Лист H22: проверки на реальных рядах (G1, G2, G3, G6) — воспроизведение точки 1,0550, строгое окно против панели dev, `--check` не пишет, md собран из csv."""
from __future__ import annotations

import shutil

import pandas as pd
import pytest

from models_v2.gl3v.common import m17_extra
from models_v2.gl3v.stat import series as S
from models_v2.gl3v.xgbfix import h22_core as C
from models_v2.gl3v.xgbfix import h22_data as D
from models_v2.gl3v.xgbfix import h22_doc, h22_doc2, h22_run
from models_v2.gl3v.xgbfix import h22_verdict as V

pytestmark = pytest.mark.skipif(not (S.ROOT / "data/regen/gl3v/UPR8/UPR8.XG22.L6_add_s42.parquet").exists(), reason="нет рядов L6")


@pytest.fixture(scope="module")
def built() -> dict:
    return h22_run.build_all()


@pytest.fixture(scope="module")
def frames() -> list:
    return D.frames_of("L6")


def test_g1_point_reproduced(frames) -> None:
    W = D.windows(frames)
    m = C.m17_of(W["osn"])
    assert f"{m:.4f}" == "1.0550" and abs(m - D.version("L6")["numbers"]["m17_full"]) < 1e-12
    assert max(f["date"].max() for f in frames) <= pd.Timestamp("2025-12-31")  # строки ≥ 2026 не читались
    assert len(W["osn"]) - len(W["strict"]) == 17 * 22  # у последних 22 строк каждой бумаги дата цели в 2026


def test_strict_rule_equals_dev_panel_rule(frames) -> None:
    """Правило t⁺ по позициям строк бумаги на dev совпадает с ключами панели dev (`m17_extra.strict_keys`, цель ≤ 31.12.2021)."""
    raw = frames[0]
    pos = raw[raw["rv"] > 0]
    ours = set(D.strict_keys(raw, 22, pd.Timestamp("2021-12-31"))) & set(zip(pos["date"], pos["ticker"]))
    ref = {k for k in set(m17_extra.strict_keys(22)) if k[0].year <= 2025} & set(zip(pos["date"], pos["ticker"]))
    assert ours == ref and len(ours) > 20000


def test_p4_deterministic_two_runs(built) -> None:
    again = h22_run.build_all()
    assert h22_run.csv_text(built["P4_BUTSTRAP"]) == h22_run.csv_text(again["P4_BUTSTRAP"])
    assert built["P4_BUTSTRAP"].query("window == 'osn'")["B"].eq(9999).all() and built["P4_BUTSTRAP"]["seed"].eq(2811).all()


def test_p2_formula_equals_m17_on_17(built) -> None:
    s = built["P2_SVODKA"]
    assert s["formula_ok"].all() and (s["n"] == 17).all() and (s["diff17"] <= 1e-12).all()
    assert len(built["P2_BEZ_BUMAGI"].query("window == 'osn'")) == 17


def test_verdict_derived_from_tables(built) -> None:
    v = built["VERDIKT"].query("window == 'osn'")
    cond = {r["id"]: (r["ok"], r["value"], r["threshold"], r["rule"]) for _, r in v[v["id"] != "ВЕРДИКТ"].iterrows()}
    text, bad = V.verdict(cond)
    assert v[v["id"] == "ВЕРДИКТ"].iloc[0]["rule"].startswith(text)
    assert abs(cond["П1"][1] - C.m17_of(D.windows(D.frames_of("L6"))["osn"])) < 1e-12
    b = built["P4_BUTSTRAP"]
    assert cond["П4"][1] == b[(b["window"] == "osn") & b["scheme"].str.startswith("даты, блок 44")].iloc[0]["share_ge"]
    assert bad == [k for k in ("П2", "П4", "П5") if not cond[k][0]]


def test_check_writes_nothing_and_matches(built) -> None:
    before = {p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in h22_run.OUT.iterdir()}
    bad = h22_run.check()
    after = {p.name: (p.stat().st_mtime_ns, p.stat().st_size) for p in h22_run.OUT.iterdir()}
    assert before == after and bad == []


def test_md_is_built_from_csv_only(tmp_path) -> None:
    """Подмена числа в csv меняет md (числа берутся из csv, не вписаны): значение П1 основной строки."""
    d = tmp_path / "h22"
    shutil.copytree(h22_run.OUT, d, ignore=shutil.ignore_patterns("*.md"))
    base = h22_doc2.build(h22_doc.load(d))
    p = d / "P1_TOCHKA.csv"
    t = pd.read_csv(p)
    old = t.loc[0, "m17"]
    t.loc[0, "m17"] = 0.123456
    t.to_csv(p, index=False)
    new = h22_doc2.build(h22_doc.load(d))
    assert "0,1235" in new and "0,1235" not in base and f"{old:.4f}".replace(".", ",") in base
    assert (h22_run.OUT / h22_run.MD).read_text(encoding="utf-8") == base
