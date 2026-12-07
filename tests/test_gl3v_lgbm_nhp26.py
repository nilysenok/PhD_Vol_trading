"""В33-P26: граница дат, сверка части 2017–2025, два периода на синтетике, мутанты. В сеть и к настоящим данным 2026 года не ходит."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.lgbm_nhp26 import core, guard, score, spec

TICKERS = [f"T{i:02d}" for i in range(17)]
Q = lambda r: r - np.log(r) - 1.0  # noqa: E731  QLIKE при r = rv / f


def synth(r_by_year: dict, dates: dict) -> pd.DataFrame:
    """17 бумаг, по одной строке на дату; r = rv / f задан по году."""
    rows = []
    for t in TICKERS:
        for d in dates:
            d = pd.Timestamp(d)
            rows.append({"date": d, "ticker": t, "rv": 1e-4, "f": 1e-4 / r_by_year[d.year], "tp": d + pd.Timedelta(days=1)})
    return pd.DataFrame(rows)


DATES = ["2024-06-03", "2025-06-02", "2026-01-12"]
R = {2024: 2.0, 2025: 2.0, 2026: 0.5}


# --- граница дат -------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("d,ok", [("2026-02-03", True), ("2026-02-04", False), ("2026-03-02", False)])
def test_granica_dat(d, ok):
    assert guard.day_ok(d) is ok
    df = pd.DataFrame({"date": [pd.Timestamp(d)], "tp": [pd.Timestamp("2026-01-30")]})
    if ok:
        guard.check_dates(df, "t")
    else:
        with pytest.raises(spec.Refusal):
            guard.check_dates(df, "t")
        with pytest.raises(spec.Refusal):
            guard.check_dates(df.rename(columns={"date": "tp", "tp": "date"}), "t")


def test_granica_chtenija_ne_dalshe_chetvertogo_fevralya():
    with pytest.raises(spec.Refusal):
        with guard.limits(pd.Timestamp("2026-03-02")):
            pass


def test_granitsy_modulej_vosstanavlivayutsya():
    from models_v2.gl3v.lgbm_h22f import window as w1
    from models_v2.gl3v.lgbm_h22k import window as w3
    old = (w1.FORBIDDEN_FROM, w3.FORBIDDEN_FROM)
    with guard.limits():
        assert w1.FORBIDDEN_FROM == spec.UNTIL == w3.FORBIDDEN_FROM
    assert (w1.FORBIDDEN_FROM, w3.FORBIDDEN_FROM) == old


# --- сверка части 2017–2025 --------------------------------------------------------------------------------------------------------------------------------
def test_sverka_ravno_i_otkaz():
    a = synth(R, DATES[:2])
    assert guard.sverka(a, a.copy()) == 0.0
    b = a.assign(f=a["f"] * (1 + 1e-9))
    with pytest.raises(spec.Refusal):
        guard.sverka(a, b)
    with pytest.raises(spec.Refusal):
        guard.sverka(a, a.iloc[:-1])  # другие ключи


def test_sverka_dopusk_1e12():
    a = synth(R, DATES[:2])
    assert guard.sverka(a, a.assign(f=a["f"] * (1 + 1e-14))) <= spec.TOL


# --- два периода: известный ответ ---------------------------------------------------------------------------------------------------------------------------
def test_dva_perioda_znat():
    per = score.periods(score.table([synth(R, DATES)]))
    assert per["full"] == pytest.approx(Q(2.0))
    assert per["jf"] == pytest.approx(Q(0.5))
    assert per["period"] == pytest.approx((2 * Q(2.0) + Q(0.5)) / 3)  # пул строк, не среднее по годам: годов 3, строк по 17 на год поровну
    assert (per["n_full"], per["n_jf"], per["t_jf"], per["n_period"]) == (17 * 2, 17, 17, 17 * 3)


def test_pul_strok_ne_srednee_po_godam():
    d = synth(R, DATES + ["2026-01-13", "2026-01-14"])  # 2026 — три даты: пул тяжелее среднего по годам
    per = score.periods(score.table([d]))
    assert per["period"] == pytest.approx((2 * Q(2.0) + 3 * Q(0.5)) / 5)
    assert per["period"] != pytest.approx((Q(2.0) + Q(0.5)) / 2)


def test_bez_2026_period_ne_opredelen():
    per = score.periods(score.table([synth(R, DATES[:2])]))
    assert np.isnan(per["period"]) and np.isnan(per["jf"]) and per["n_jf"] == 0


# --- мутант: строки 2026 попали в столбец 2017–2025 -----------------------------------------------------------------------------------------------------------
def test_mutant_stroki_2026_v_stolbce_2017_2025_lovitsya(monkeypatch):
    L = score.table([synth(R, DATES)])
    good = score.periods(L)["full"]
    monkeypatch.setattr(spec, "Y_FULL", spec.Y_PERIOD)  # мутант: годы 2017–2026 в «full»
    bad = score.periods(L)["full"]
    assert good == pytest.approx(Q(2.0)) and bad != pytest.approx(good)  # тест с известным ответом различает
    with pytest.raises(spec.Refusal):  # и запуск горизонта такой ряд не принимает: М17 full ≠ воротам
        core.finish(1, {"h1": {"frames": [synth(R, DATES)], "col": "f", "mx": 0.0, "info": {}}}, {"series": "x", "res_json": "x", "res_md": "x"})


def test_finish_otkaz_pri_raskhozhdenii_s_vorotami(tmp_path):
    p = {"series": tmp_path / "s.parquet", "res_json": tmp_path / "r.json", "res_md": tmp_path / "r.md"}
    with pytest.raises(spec.Refusal):
        core.finish(1, {"h1": {"frames": [synth(R, DATES)], "col": "f", "mx": 0.0, "info": {}}}, p)
    assert not any(x.exists() for x in p.values())  # ничего не записано


def test_finish_otkaz_pri_date_pozzhe_predela(tmp_path, monkeypatch):
    d = synth(R, DATES + ["2026-02-04"]).assign(f=lambda x: x["f"])
    monkeypatch.setitem(spec.VERSIONS, "h1", ("H1-N.OBA.P", 1, "x", score.periods(score.table([synth(R, DATES)]))["full"]))
    with pytest.raises(spec.Refusal):
        core.finish(1, {"h1": {"frames": [d], "col": "f", "mx": 0.0, "info": {}}}, {"series": tmp_path / "s", "res_json": tmp_path / "r", "res_md": tmp_path / "m"})


def test_h1_schitaet_vse_shagi_a_ne_dva():
    from models_v2.gl3v.lgbm_nhp26 import h1
    assert h1.YEARS == tuple(range(2017, 2027))  # K1p копится по ES-блокам прежних шагов: два года дали расхождение 0,25 с воротами


def test_zamok_odnorazovyj(tmp_path, monkeypatch):
    p = {k: tmp_path / k for k in ("lock", "abort", "series", "res_md", "res_json")}
    guard.take_lock(p)
    with pytest.raises(spec.Refusal):
        guard.take_lock(p)
    p["lock"].unlink()
    p["series"].write_text("x")
    with pytest.raises(spec.Refusal):  # результат уже есть
        guard.take_lock(p)


def test_period_i_garantija_nehvatki_bumag():
    d = synth(R, DATES)
    d = d[~((d["ticker"] == "T00") & (d["date"].dt.year == 2026))]  # у бумаги нет строк 2026 года
    per = score.periods(score.table([d]))
    assert np.isnan(per["jf"]) and per["t_jf"] == 16  # не 17 бумаг: число не определено, не подменяется
