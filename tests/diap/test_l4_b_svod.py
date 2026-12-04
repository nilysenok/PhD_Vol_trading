"""L4: восстановление B печати (A × f), сверка, сквозная таблица, флаг --svod. Подложенные ошибки — в тестах."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_S = Path(__file__).resolve().parents[2] / "scripts" / "diap"
sys.path[:0] = [str(_S), str(_S / "legacy_c22a4b3")]

import l2_yadro as Y  # noqa: E402
import l4_b_pechat as B  # noqa: E402
import l4_svod as SV  # noqa: E402

DATES = pd.bdate_range("2021-10-01", "2025-12-30")


def _vpred(sig, tik=("AAA",)):
    rows = []
    for t in tik:
        s = sig(DATES) if callable(sig) else np.full(len(DATES), sig)
        rows.append(pd.DataFrame({"date": DATES, "ticker": t, "sigma_h5": s}))
    return pd.concat(rows, ignore_index=True)


def _posA(dates, tik="AAA", strat="S5", val=1.0):
    return pd.DataFrame({"date": dates, "ticker": tik, "strategy": strat, "position": val,
                         "daily_gross_return": 0.01 * val})


def test_f_ravno_edinice_pri_postoyannoj_sigma():
    f = B.mnozhitel(_vpred(0.02))
    assert np.allclose(f["f"], 1.0)


def test_f_znak_vysokaya_sigma_umenshaet_poziciyu():
    # sigma вдвое выше медианы на хвосте → f ≈ 2^-0.5; мутация «знак gamma» ловится
    sig = lambda d: np.where(d >= pd.Timestamp("2025-06-01"), 0.04, 0.02)  # noqa: E731
    f = B.mnozhitel(_vpred(sig)).set_index("date")["f"]
    assert f["2025-12-30"] == pytest.approx(2 ** -0.5, rel=1e-3)


def test_B_nol_gde_A_nol_i_znak_sohranen():
    d = _posA(DATES[-50:], val=-1.0)
    d.loc[d.index[:10], ["position", "daily_gross_return"]] = 0.0
    b = B.vosstanovit_B(d, _vpred(lambda x: 0.02 * (1 + 0.5 * np.sin(np.arange(len(x))))))
    assert (b["position"].iloc[:10] == 0).all() and (b["position"].iloc[10:] < 0).all()
    nz = b.iloc[10:]
    assert np.allclose(nz["daily_gross_return"] / nz["position"], 0.01)  # доходность масштабируется тем же f


def test_B_pustaya_lenta_i_dyra_v_prognoze():
    assert len(B.vosstanovit_B(_posA(DATES[:0]), _vpred(0.02))) == 0
    v = _vpred(0.02)
    v.loc[v["date"] == DATES[-1], "sigma_h5"] = np.nan  # дыра в одном дне: EWM переносит прошлое, f конечен
    b = B.vosstanovit_B(_posA(DATES[-3:]), v)
    assert np.isfinite(b["f"]).all() and not b["nan_f"].any()
    # бумага без прогноза вовсе: f = 1 и пометка nan_f, позиция не теряется
    c = B.vosstanovit_B(_posA(DATES[-3:], tik="ZZZ"), v)
    assert c["nan_f"].all() and (c["f"] == 1.0).all() and (c["position"] == 1.0).all()


def test_sverka_lovit_perepytannyj_znak_i_nulevoj_ob_em():
    a = _posA(DATES[-30:])
    ok = B.sverit_B(a, a.copy())
    assert ok["dolya_dni_s_poziciej"].iloc[0] == 1.0
    flip = a.copy()
    flip["position"] = -flip["position"]
    assert B.sverit_B(flip, a)["dolya_dni_s_poziciej"].iloc[0] == 0.0
    assert B.sverit_B(flip, a)["max_abs_diff"].iloc[0] == pytest.approx(2.0)


def test_real_B_sovpadaet_s_faylom_pechati_i_ruchka_gamma_lomaet():
    vp = pd.read_parquet(B.VPRED)
    pa = pd.read_parquet(Y.STR / "walkforward/wf_positions_A.parquet")
    pb = pd.read_parquet(Y.STR / "walkforward/wf_positions_B.parquet")
    for t in (pa, pb):
        t["date"] = pd.to_datetime(t["date"])
    s = B.sverit_B(B.vosstanovit_B(pa, vp), pb).set_index("strategy")
    assert s.loc["S5", "dolya_dni_s_poziciej_1e-2"] >= 0.97 and s.loc["S6", "dolya_dni_s_poziciej_1e-2"] >= 0.97
    assert (s["tolko_v_odnom"] == 0).all()
    old = B.GAMMA
    try:
        B.GAMMA = -0.5  # подложенная ошибка: знак показателя
        bad = B.sverit_B(B.vosstanovit_B(pa, vp), pb).set_index("strategy")
    finally:
        B.GAMMA = old
    assert bad.loc["S5", "dolya_dni_s_poziciej_1e-2"] < 0.2 and bad.loc["S6", "dolya_dni_s_poziciej_1e-2"] < 0.2


def _pos_sintetika():
    rng = np.random.default_rng(1)
    dts = pd.bdate_range("2022-01-03", "2025-12-30")
    rows = []
    for tk in ("AAA", "BBB", "CCC"):
        for st, name in (("S5", "S5_PivotPoints"), ("S6", "S6_VWAP")):
            for ap in "ABCD":
                p = np.where(rng.random(len(dts)) < 0.2, rng.choice([-1.0, 1.0], len(dts)), 0.0)
                if ap in "BCD":
                    p = p * (rng.random(len(dts)) < 0.8)
                rows.append(pd.DataFrame({"date": dts, "strategy": name, "tf": "daily", "ticker": tk,
                                          "approach": ap, "test_year": dts.year, "position": p,
                                          "daily_gross_return": p * rng.normal(0.0005, 0.01, len(dts))}))
    return pd.concat(rows, ignore_index=True)


def test_svod_sostav_strok_i_B_ne_ravno_A():
    pos = _pos_sintetika()
    vp = _vpred(lambda x: 0.02 * (1 + 0.4 * np.sin(np.arange(len(x)) / 7.0)), ("AAA", "BBB", "CCC"))
    rf = pd.Series(0.1, index=pd.date_range("2021-01-01", "2026-02-03"))
    t = SV.svod(pos, vp, rf)
    assert sorted(t["podhod"].unique()) == ["A", "B", "B_v41", "C", "D"]
    assert len(t) == 10 and t["sharpe_ew"].notna().all()
    for st in ("S5", "S6"):
        a = t[(t.strategy == st) & (t.podhod == "A")].iloc[0]
        b = t[(t.strategy == st) & (t.podhod == "B")].iloc[0]
        assert a["sharpe_ew"] != b["sharpe_ew"]  # B печати = A × f ≠ A
        assert a["exposure_pct"] != b["exposure_pct"]
    assert t["korrel_S5_S6_A"].notna().sum() == 1


def test_svod_B_pechati_ne_beretsya_iz_podhoda_B_vyhoda():
    # мутация: подмена B печати на B из выхода v4_1 дала бы равенство экспозиции строк B и B_v41
    pos = _pos_sintetika()
    vp = _vpred(0.02, ("AAA", "BBB", "CCC"))
    n = SV.nabor(pos, vp)
    assert not n[("S5", "B")]["position"].equals(n[("S5", "B_v41")]["position"])
    a = n[("S5", "A")].sort_values(["ticker", "date"])["position"].values
    b = n[("S5", "B")].sort_values(["ticker", "date"])["position"].values
    assert np.allclose(a, b)  # σ постоянна → f = 1 → B = A


def test_flag_svod_est_v_pereschet(capsys):
    import pereschet
    with pytest.raises(SystemExit):
        pereschet.main(["--help"])
    assert "--svod" in capsys.readouterr().out


def test_svod_otdelnoj_komandoj_bez_argumentov_spravka_i_kod_2(capsys):
    assert SV.main([]) == 2
    assert "--vyhod" in capsys.readouterr().out
    assert SV.main(["--vyhod", "/net/takogo/kataloga"]) == 2  # нет второго аргумента — тоже справка, не молчание


def test_svod_otdelnoj_komandoj_net_fajla_otkaz_kod_2(tmp_path, capsys):
    vp = tmp_path / "v.parquet"
    _vpred(0.02).to_parquet(vp)
    assert SV.main(["--vyhod", str(tmp_path), "--prognozy", str(vp)]) == 2  # в каталоге нет позиций
    assert "ОТКАЗ" in capsys.readouterr().err
    assert not (tmp_path / "svod.csv").exists()


def test_svod_otdelnoj_komandoj_pishet_svod_csv_10_strok(tmp_path, capsys):
    _pos_sintetika().to_parquet(tmp_path / "pozicii_S5S6_daily.parquet")
    vp = tmp_path / "v.parquet"
    _vpred(lambda x: 0.02 * (1 + 0.4 * np.sin(np.arange(len(x)) / 7.0)), ("AAA", "BBB", "CCC")).to_parquet(vp)
    assert SV.main(["--vyhod", str(tmp_path), "--prognozy", str(vp)]) == 0
    t = pd.read_csv(tmp_path / "svod.csv")
    assert len(t) == 10 and list(t.columns) == SV.KOLONKI
    assert "sharpe_ew" in capsys.readouterr().out  # таблица напечатана
    ref = SV.svod(pd.read_parquet(tmp_path / "pozicii_S5S6_daily.parquet"), pd.read_parquet(vp))
    assert np.allclose(t["sharpe_ew"], ref["sharpe_ew"])  # тот же расчёт, что в pereschet --svod
