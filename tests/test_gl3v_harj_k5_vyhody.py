"""HARJ-K5, выходы на синтетике (реестр, ряды и таблицы во временном каталоге): DEV.csv записан раньше первого full, контроль воспроизведения рядов окна 4 года круга 4 и его отказ при правке ряда и при другом
окне, числа выходов равны пересчёту из рядов, тикеры не склеены в пул, коэффициенты. Выбор и FILTR.csv — `test_gl3v_harj_k5_potok.py`; `--check` — `test_gl3v_harj_k5_check.py`."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_k4 import k4_spec as S4
from models_v2.gl3v.harj_k5 import k5_kontrol as KC, k5_reg as reg, k5_spec as S, k5_vyhody as O
from tests.test_gl3v_harj_k3_kit import killed, load_mutant
from tests.test_gl3v_harj_k5_poryadok import FAR, pipeline_run


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    yield from pipeline_run(tmp_path_factory, "k5", True)


def indep_m17(path, window: str) -> float:
    d = pd.read_parquet(path)
    d["date"] = pd.to_datetime(d["date"])
    ys = S.DEV_YEARS if window == "dev" else S.FULL_YEARS
    d = d[d["date"].dt.year.isin(ys) & (d["rv"] > 0)]
    if window == "dev":
        d = d[pd.to_datetime(d["tp"]) <= pd.Timestamp("2021-12-31")]
    r = d["rv"] / d["f"]
    return float((r - np.log(r) - 1).groupby(d["ticker"]).mean().mean())


def test_pipeline_outputs_equal_recomputation(pipeline):
    st = pd.read_csv(S.DOCS / "STUPENI.csv", comment="#").set_index("id")
    assert list(st.index) == list(O.ORDER) and len(st) == 28 + 11
    for s in S.NEW:  # 12 новых клеток: числа таблицы = пересчёт из рядов
        for h in S.HORIZONS:
            assert abs(st.loc[s.id, f"h{h}_М17_dev"] - indep_m17(S.series_path(s, h, "dev"), "dev")) < 5e-7
            assert abs(st.loc[s.id, f"h{h}_М17_full"] - indep_m17(S.series_path(s, h, "full"), "full")) < 5e-7
            assert st.loc[s.id, f"h{h}_замен_full"] == pd.read_parquet(S.series_path(s, h, "full"))["repl"].sum()
    assert (st["источник"] == "круг 5").sum() == 12 and st.loc[[s.id for s in S.K3_OTHER], "источник"].eq("круг 3").all()
    assert all(st.loc[s.id, "h1_М17_full"] == FAR for s in S.PRIOR), "числа прежних клеток — из таблиц круга 4, без пересчёта"
    dev = pd.read_csv(S.DOCS / "DEV.csv", comment="#")
    assert (dev["excl_in_eval"] == 0).all() and set(dev[dev["id"] == "K5.k5-W5"]["excl_pairs"]) == {24} and set(dev[dev["id"] == "K5.k1-W5"]["excl_pairs"]) == {23}
    full = pd.read_csv(S.DOCS / "FULL.csv", comment="#")
    assert full["m17_full"].notna().sum() == 36 and len(dev) == 36
    assert (S.DOCS / "DEV.sha256").stat().st_mtime <= min(p.stat().st_mtime for p in S.OUT.glob("*.full.parquet"))


def test_pipeline_registry_text_and_control(pipeline):
    rs = [r for r in reg.rows() if r["id"].startswith("K5.")]
    assert sum(r["kind"] == "reg" for r in rs) == 36 and sum(r["kind"] == "res" for r in rs) == 36
    assert min(r["time"] for r in rs if r["kind"] == "res") >= max(r["time"] for r in rs if r["kind"] == "reg")
    text = (S.DOCS / "REZULTAT.md").read_text(encoding="utf-8")
    assert "коридор" in text.splitlines()[0] and "Номер попытки: 5" in text and "Просмотров full в этом круге: 36" in text and "111 + 36 = 147" in text
    assert "все ok: True" in text and (S.DOCS / "KONTROL_FULL.json").exists() and (S.DOCS / "VYBOR.md").read_text(encoding="utf-8").startswith("# Выбор клетки круга 5")


def test_control_reproduces_k4_series_and_fails_on_change(pipeline):
    for w in ("dev", "full"):
        res = KC.run(w)
        assert len(res) == 3 and all(len(c) == 4 and all(v["ok"] and v["max_rel_f"] <= 1e-9 for v in c.values()) for c in res.values())
    p = S4.series_path(S4.BY_ID["K4.k1-N-W4"], 5, "dev")
    d = pd.read_parquet(p)
    d.loc[d.index[7], "f"] *= 1.001  # одна правка готового ряда
    raw = p.read_bytes()
    d.to_parquet(p, index=False)
    try:
        assert not KC.run("dev")["h5.dev"]["K4.k1-N-W4"]["ok"]
    finally:
        p.write_bytes(raw)


def test_control_fails_when_window_is_not_four_years(pipeline, monkeypatch):
    monkeypatch.setattr(KC.S, "build_cell", lambda nj, w, nov: S.St5("x", "окно 5 вместо 4", form="sqrt", nj=nj, nov=nov, window=5))
    assert not all(v["ok"] for c in KC.run("full").values() for v in c.values()), "окно 5 лет не воспроизводит ряд окна 4 года"


def check_tikery(mod) -> None:
    dev4, full4, st4 = O.prior()
    t28 = O.table_grid(pd.concat([dev4, O.read_table("DEV.csv")], ignore_index=True), pd.concat([full4, O.read_table("FULL.csv")], ignore_index=True))
    sel = O.V.select(t28, O.table_all(t28, st4))
    ch = O.selected_ids(sel)
    tk = mod.tikery(ch, O.loaded(list(ch)))
    assert all(g["QLIKE_full"].nunique() > 10 for _, g in tk.groupby(["id", "h"])), "оценки тикеров совпали (пул)"


def test_tickers_not_pooled_and_mutant_killed(pipeline):
    tk = pd.read_csv(S.DOCS / "TIKERY.csv", comment="#")
    full = pd.read_csv(S.DOCS / "STUPENI.csv", comment="#").set_index("id")
    for (sid, h), g in tk.groupby(["id", "h"]):
        assert len(g) == 17 and g["QLIKE_full"].nunique() > 10 and abs(g["QLIKE_full"].mean() - full.loc[sid, f"h{h}_М17_full"]) < 5e-6, "17 бумаг со своими QLIKE, среднее = М17"
    check_tikery(O)
    m = load_mutant("models_v2.gl3v.harj_k5.k5_vyhody", '"QLIKE_full": f6(q["full"][tk])', '"QLIKE_full": f6(q["full"].mean())', "pool5")
    assert killed(check_tikery, m)


def test_koef_has_slopes_sum_and_negative_share(pipeline):
    kf = pd.read_csv(S.DOCS / "KOEF.csv", comment="#")
    rows = kf[kf["якорь"].notna()]
    assert np.allclose(rows["сумма_наклонов"], rows["b_d"] + rows["b_w"] + rows["b_m"], atol=3e-6) and rows["доля_отриц_наклонов"].between(0, 1).all()
