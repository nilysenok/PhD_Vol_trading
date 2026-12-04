"""L6: таблицы S5/S6 подхода A — синтетика с известным ответом, подложенные ошибки, граница дат.

Известный ответ посчитан руками (см. комментарии у REF); мутанты — только здесь, в памяти:
инвариант обязан падать на мутанте и проходить на рабочем коде (proverka.md п. 1, testy.md п. 5).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import l6_raschet as R  # noqa: E402
import l6_sverka as S  # noqa: E402
import l6_tabl as T  # noqa: E402
import l6_vhod as I  # noqa: E402

Y = R.Y
C = Y.COMM  # 0,0005
RET = np.array([0.01, 0.02, -0.01, 0.03, -0.02, 0.01, -0.02, 0.01, 0.02, -0.01])
POS = np.array([0, 1, 1, 0, 0, -1, -1, -1, 0, 0], float)
# net = pos·ret − |Δpos|·0,0005 = [0, .0195, −.01, −.0005, 0, −.0105, .02, −.01, −.0005, 0]; Σnet = 0,008; n = 10 дней
REF = {"sharpe_trading": 1.1568490973502976,  # mean·√252/std(ddof=1)
       "ann_ret_pct": 20.16,  # 0,008/(10/252)·100
       "exposure": 50.0, "vhodov_iz_nulya": 2, "sdelok": 2, "dney_v_pozicii": 5,
       "max_dd_pct": 2.1,  # пик 0,0195 → дно −0,0015
       "win_rate_dney": 40.0,  # 2 из 5 дней с позицией
       "win_rate_sdelok": 50.0,  # сделки: +0,009 и −0,001
       "trades_yr": 50.4,
       "sharpe_stavka": 0.1451087203140073}  # ставка 36,5 % годовых: fdr на свободный капитал, понедельник = 3 дня
RF365 = pd.Series(0.365, index=pd.date_range("2023-12-01", "2024-03-31"))
RF0 = pd.Series(0.0, index=RF365.index)


def mk(pos=POS, ret=RET, tk="AAA", start="2024-01-01", sign=1.0):
    dt = pd.bdate_range(start, periods=len(pos))
    pos = np.asarray(pos, float)
    return pd.DataFrame({"date": dt, "ticker": tk, "position": pos, "daily_gross_return": sign * pos * np.asarray(ret, float)})


def invariants(row, rf_ok=True):
    for k, v in REF.items():
        if k == "sharpe_stavka" and not rf_ok:
            continue
        assert row[k] == pytest.approx(v, rel=1e-9, abs=1e-9), k


def row_of(d, rf=RF365, **kw):
    return R.metriki_bumagi(d, rf, **kw).iloc[0]


# ── показатели бумаги: известный ответ ───────────────────────────────────────────
def test_l6_pokazateli_bumagi_izvestnyj_otvet():
    invariants(row_of(mk()))


def test_l6_pustaya_lenta_i_nulevaya_pozicija():
    z = mk(np.zeros(10), RET)
    r = row_of(z)
    assert r["sdelok"] == 0 and r["vhodov_iz_nulya"] == 0 and r["dney_v_pozicii"] == 0
    assert r["exposure"] == 0 and r["win_rate_dney"] == 0 and r["max_dd_pct"] == 0 and r["sharpe_trading"] == 0


def test_l6_razvorot_dve_sdelki_odin_vhod():
    r = row_of(mk([0, 1, 1, -1, -1, 0], [0.01, 0.02, 0.03, -0.01, 0.02, 0]))
    assert r["sdelok"] == 2 and r["vhodov_iz_nulya"] == 1  # разворот: две сделки, один вход из нуля
    r0 = row_of(mk([1, 1, 0, 0], [0.01, 0.02, 0.03, -0.01]))
    assert r0["sdelok"] == 1 and r0["vhodov_iz_nulya"] == 0  # позиция с первого бара входом из нуля не считается (stage5_msp.py:137)


# ── подложенные ошибки: каждая обязана ломать инвариант ─────────────────────────────
def _shifted():
    d = mk()
    d["position"] = d["position"].shift(1).fillna(0.0)  # позиция на день позже, доходность прежняя
    return row_of(d)


MUTANTY = {
    "сдвиг позиции на день": _shifted,
    "комиссия ×10": lambda: row_of(mk(), comm=10 * C),
    "перепутанный знак": lambda: row_of(mk(sign=-1.0)),
    "ставка с обратным знаком": lambda: row_of(mk(), rf=-RF365),
    "ddof=0": lambda: {**row_of(mk()).to_dict(),
                       "sharpe_trading": float(np.mean(_net()) * np.sqrt(252) / np.std(_net(), ddof=0))},
}


def _net():
    dp = np.abs(np.diff(POS, prepend=0.0))
    return POS * RET - dp * C


@pytest.mark.parametrize("nazvanie", list(MUTANTY))
def test_l6_mutant_lovitsya(nazvanie):
    with pytest.raises(AssertionError):
        invariants(MUTANTY[nazvanie]())


def test_l6_portfelnyj_sharpe_ddof0_lovitsya(monkeypatch):
    """Подмена ddof в _sharpe ядра (мутант боевого кода): портфельный Шарп меняется."""
    port = Y.portfolio_ew(mk(), RF365)
    base = Y.metrics(port)["sharpe_trading"]
    assert base == pytest.approx(REF["sharpe_trading"], rel=1e-9)

    def sharpe0(x, den):
        return float(np.mean(x) * np.sqrt(252) / np.std(den, ddof=0))
    monkeypatch.setattr(Y, "_sharpe", sharpe0)
    assert Y.metrics(port)["sharpe_trading"] != pytest.approx(base, rel=1e-6)


# ── хвост 2026: веса и период ──────────────────────────────────────────────────────
def _dva_tikera():
    dt = pd.bdate_range("2025-10-01", "2026-02-03")
    rng = np.random.RandomState(7)
    out = []
    for tk, amp in (("AAA", 0.01), ("BBB", 0.03)):
        pos = np.where(rng.rand(len(dt)) > 0.5, 1.0, -1.0)
        out.append(pd.DataFrame({"date": dt, "ticker": tk, "position": pos,
                                 "daily_gross_return": pos * rng.normal(0, amp, len(dt))}))
    return pd.concat(out, ignore_index=True)


def test_l6_hvost_2026_v_portfele_i_vesa_po_obucheniyu():
    d = _dva_tikera()
    rf = pd.Series(0.1, index=pd.date_range("2025-09-01", "2026-02-03"))
    port = R.portfel_vesa(d, rf, "W2_InvVol", years=[2025, 2026])
    assert port.index.max() == pd.Timestamp("2026-02-03") and (port.index.year == 2026).sum() == 24
    net, ap = R.V.wide_net(d)
    sd = net[net.index < "2026-01-01"].std().values
    w = (1 / sd) / (1 / sd).sum()  # веса 2026 — по данным до 2026
    d0 = port.index[port.index >= "2026-01-01"][0]
    assert port.loc[d0, "portfolio_return"] == pytest.approx(float(net.loc[d0].values @ w), abs=1e-12)


def test_l6_mutant_propusk_hvosta_2026_lovitsya():
    d, rf = _dva_tikera(), pd.Series(0.1, index=pd.date_range("2025-09-01", "2026-02-03"))
    mut = R.portfel_vesa(d, rf, "W2_InvVol", years=Y.OOS_YEARS)  # годы печати: 2026 отброшен
    ok = R.portfel_vesa(d, rf, "W2_InvVol", years=R.YEARS)
    assert (mut.index.year == 2026).sum() == 0 and (ok.index.year == 2026).sum() == 24  # мутант теряет 24 дня хвоста
    pd.testing.assert_frame_equal(ok[ok.index < "2026-01-01"], mut)  # на общих годах расчёт тот же: хвост только дополняет
    assert Y.metrics(ok)["n_days"] == Y.metrics(mut)["n_days"] + 24


def test_l6_period_p1_obrezaet_hvost():
    d = _dva_tikera()
    assert I.vybrat_period(d, "P1")["date"].max() == pd.Timestamp("2025-12-30")
    assert I.vybrat_period(d, "P2")["date"].max() == pd.Timestamp("2026-02-03")
    assert I.vybrat_period(d, "P2")["date"].min() >= I.START


# ── граница дат (G5) ───────────────────────────────────────────────────────────────
def _s_pozdnej_datoj():
    d = mk(start="2026-01-26")  # 26.01 … 06.02.2026: последние строки позже 03.02
    return d


def test_l6_data_pozdnee_granicy_otkaz():
    d = _s_pozdnej_datoj()
    assert d["date"].max() > I.LAST
    with pytest.raises(ValueError):
        I.proverit_daty(d, "тест")
    with pytest.raises(ValueError):
        R.metriki_bumagi(d, RF0)
    with pytest.raises(ValueError):
        R.portfel_vesa(d, RF0, "W1_EW")
    I.proverit_daty(d[d["date"] <= I.LAST], "тест")  # ровно 03.02.2026 допустимо


def test_l6_data_pozdnie_stroki_parquet_otkaz(tmp_path):
    """Parquet со строкой позже 03.02.2026 — отказ, а не молчаливая обрезка; без поздних строк читается целиком."""
    p, q = tmp_path / "pos.parquet", tmp_path / "ok.parquet"
    _s_pozdnej_datoj().to_parquet(p)
    with pytest.raises(ValueError, match="после 2026-02-03"):
        I.chitat(p)
    ok = _s_pozdnej_datoj()
    ok = ok[ok["date"] <= I.LAST]
    ok.to_parquet(q)
    assert len(I.chitat(q)) == len(ok) and I.chitat(q)["date"].max() == pd.Timestamp("2026-02-03")


# ── определения «сделок в год» и «доли прибыльных» ─────────────────────────────────────
TBL = pd.DataFrame({"ticker": ["A", "B"], "vhodov_iz_nulya": [2, 0], "sdelok": [3, 0], "dney_v_pozicii": [10, 0],
                    "n_days": [252, 252], "win_rate_dney": [50.0, 0.0], "win_rate_sdelok": [100.0 / 3, 0.0], "sdelok_vyigr": [1, 0]})


def test_l6_sdelok_v_god_opredeleniya():
    f = T._per_ticker
    assert f(TBL, "vhodov_iz_nulya", "n_dnej/252", "srednee_po_17", 252) == pytest.approx(1.0)  # (2+0)/2
    assert f(TBL, "vhodov_iz_nulya", "n_dnej/252", "srednee_po_bumagam_s_poziciyami", 252) == pytest.approx(2.0)
    assert f(TBL, "vhodov_iz_nulya", "n_dnej/252", "portfel_celikom", 252) == pytest.approx(2.0)
    assert f(TBL, "sdelok", "4_kalendarnyh_goda", "srednee_po_17", 252) == pytest.approx(0.375)  # (3/4+0)/2
    assert f(TBL, "sdelok", "4_kalendarnyh_goda", "portfel_celikom", 252) == pytest.approx(0.75)


def test_l6_dolya_pribylnyh_opredeleniya():
    assert T._win(TBL, "dni_s_poziciej", "srednee_po_17") == pytest.approx(25.0)
    assert T._win(TBL, "dni_s_poziciej", "srednee_po_bumagam_s_poziciyami") == pytest.approx(50.0)
    assert T._win(TBL, "dni_s_poziciej", "vse_vmeste") == pytest.approx(50.0)
    assert T._win(TBL, "sdelki", "vse_vmeste") == pytest.approx(100.0 / 3)
    assert T._win(TBL, "sdelki", "srednee_po_17") == pytest.approx(100.0 / 6)


def test_l6_massivy_fig_razbor(tmp_path):
    txt = "ret  = np.array([4.3, 4.4, 16.4, 14.8, 1.8, 3.7])\nexp  = np.array([1, 2, 3, 4, 1.1, 3.1])\n" \
          "wr = np.array([1, 2, 3, 4, 57.8, 61.4])\nmdd  = np.array([1, 2, 3, 4, -1.9, -4.7])\ntpy  = np.array([1, 2, 3, 4, 0.7, 2.0])\n"
    f = tmp_path / "fig.py"
    f.write_text(txt, encoding="utf-8")
    m = T.massivy_fig(f)
    assert m["ret"][4:] == [1.8, 3.7] and m["mdd"][4:] == [-1.9, -4.7] and m["tpy"][5] == 2.0


# ── отклонение от напечатанного: формула и знак ────────────────────────────────────────
def test_l6_otklonenie_formula_i_znak():
    port = Y.portfolio_ew(mk(), RF365)
    x = {"sharpe": 1.30, "ann_ret_pct": 1.8, "exposure": 1.1, "trades_yr": 0.7414, "max_dd_pct": -1.9, "win_rate": 57.8}
    rows = T.svod({"S5": (x, None, port), "S6": (x, None, port)}, "P1")
    r = {(q["strategiya"], q["pokazatel"]): q for q in rows}[("S5", "sdelok_v_god")]
    assert r["otklonenie_pct"] == pytest.approx((0.7414 - 0.7) / 0.7 * 100, abs=1e-3) and r["otklonenie_pct"] > 0
    assert r["v_predelah_5pct"] == "нет" and r["sovpadaet_pri_okruglenii"] == "да" and "0.741" in r["prichina"]
    pr = {(q["strategiya"], q["pokazatel"]): q for q in rows}[("S5", "prosadka_pct")]  # −1,9 → −1,9: отклонение нулевое, знак показателя цел
    assert pr["otklonenie_pct"] == pytest.approx(0.0) and pr["v_predelah_5pct"] == "да"
    sh = {(q["strategiya"], q["pokazatel"]): q for q in rows}[("S5", "sharpe_skhema_pechati")]
    assert sh["otklonenie_pct"] == pytest.approx((1.30 - 1.28) / 1.28 * 100, abs=1e-3) and sh["sovpadaet_pri_okruglenii"] == "нет"


# ── ставка и сверка ───────────────────────────────────────────────────────────────────
def test_l6_stavka_vstuplenie_stupenchataya(tmp_path):
    f = tmp_path / "st.csv"
    f.write_text("data_vstupleniya,stavka_pct\n2025-12-22,16.00\n2026-02-16,15.50\n", encoding="utf-8")
    s = I.stavka_vstuplenie(f)
    assert s["2025-12-22"] == pytest.approx(0.16) and s["2026-02-03"] == pytest.approx(0.16) and s.index.max() == I.LAST


def test_l6_stavka_iz_faila_csv_i_parquet(tmp_path):
    f = pd.DataFrame({"data_vstupleniya": ["2022-01-03", "2025-06-01"], "stavka_pct": [21.0, 20.0]})
    f.to_csv(tmp_path / "a.csv", index=False)
    f.to_parquet(tmp_path / "a.parquet")
    for p in ("a.csv", "a.parquet"):
        s = I.stavka_iz_faila(tmp_path / p)
        assert s["2025-03-01"] == pytest.approx(0.21) and s["2025-07-01"] == pytest.approx(0.20)


def test_l6_dopusk_okrugleniya_fajla():
    assert S._ok(1.2344, 1.234, 3) and S._ok(1.2349, 1.235, 3)
    assert not S._ok(1.2356, 1.234, 3)  # пол-единицы последнего знака превышена


def test_l6_sverka_p1_p2_lovit_sdvig_pozicii():
    d = mk(start="2025-12-01")
    ok, _ = S.sverit_p1_p2({"S5": d, "S6": d}, {"S5": d, "S6": d})
    assert ok == []
    sh = d.copy()
    sh["position"] = sh["position"].shift(1).fillna(0.0)
    bad, _ = S.sverit_p1_p2({"S5": d, "S6": d}, {"S5": sh, "S6": sh})
    assert bad
