"""L7: оценка вариантов по известному ответу на синтетике — каждый столбец сводки считается в тесте независимо
(numpy, без l2_*), затем подложенные ошибки: сдвиг позиции на день, комиссия оценки ×8, делитель сделок, ставка 0."""
import sys
from math import sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_S = Path(__file__).resolve().parents[2] / "scripts" / "diap"
sys.path[:0] = [str(_S), str(_S / "legacy_c22a4b3")]

import l2_sdelki as K  # noqa: E402
import l2_yadro as Y  # noqa: E402
import l7_ocenka as O  # noqa: E402

COMM = 0.0005
RF = 0.20
N = 60


def _pozicii():
    """3 бумаги, 60 дней с 03.01.2022. A: +1 (5–14), пауза, −1 (20–24), разворот в +1 (25–29). B: нет строк первые
    10 дней, +1 с 12-го по 29-й. C: позиций нет."""
    dni = pd.bdate_range("2022-01-03", periods=N)
    lr = np.random.default_rng(1).normal(0.0005, 0.01, (N, 3))
    pa, pb = np.zeros(N), np.zeros(N)
    pa[5:15], pa[20:25], pa[25:30] = 1.0, -1.0, 1.0
    pb[12:30] = 1.0
    rows = []
    for j, (tk, p) in enumerate((("A", pa), ("B", pb), ("C", np.zeros(N)))):
        for t in range(10 if tk == "B" else 0, N):
            rows.append((tk, dni[t], p[t], p[t] * lr[t, j]))
    return pd.DataFrame(rows, columns=["ticker", "date", "position", "daily_gross_return"]), dni


def _rf(dni):
    return pd.Series(RF, index=dni)


def _ozhidaemoe(pos, dni):
    """Известный ответ: те же определения, считанные заново и поштучно."""
    net, ap = {}, {}
    st = {"ent": [], "ot": [], "ret": [], "exp": [], "dd": [], "win": [], "trd": []}
    for tk, g in pos.groupby("ticker"):
        g = g.sort_values("date")
        p, gr = g["position"].values, g["daily_gross_return"].values
        chistaya = gr - np.abs(np.diff(p, prepend=0.0)) * COMM
        net[tk], ap[tk] = pd.Series(chistaya, index=g["date"]), pd.Series(np.abs(p), index=g["date"])
        yrs = len(p) / 252
        e = int(np.sum((p[1:] != 0) & (p[:-1] == 0)))
        cum = np.cumsum(chistaya)
        act = chistaya[p != 0]
        st["ent"].append(e)
        st["ot"].append(int(np.sum((np.sign(p) != 0) & (np.sign(p) != np.concatenate([[0.0], np.sign(p)[:-1]])))))
        st["ret"].append(chistaya.sum() / yrs * 100)
        st["exp"].append(np.abs(p).mean() * 100)
        st["dd"].append((np.maximum.accumulate(cum) - cum).max() * 100)
        st["win"].append(float((act > 0).mean() * 100) if len(act) else 0.0)
        st["trd"].append(e / yrs)
    ew_r = pd.DataFrame(net).mean(axis=1)  # stage5: среднее по бумагам со строкой на дату
    ew_e = pd.DataFrame(ap).mean(axis=1)
    pe_r = pd.DataFrame(net).fillna(0.0).sum(axis=1) / 3  # stage5b: пропуск = 0, делитель 3 (17 в печати)
    pe_e = pd.DataFrame(ap).fillna(0.0).sum(axis=1) / 3

    def sharpe(r, e, torg=False):
        cal = np.ones(len(r))
        cal[1:] = np.diff(r.index.values).astype("timedelta64[D]").astype(float)
        fdr = np.maximum(0, 1 - e.values) * RF / 365 * cal
        tot = r.values + fdr - np.maximum(0, e.values - 1) * (RF + 0.02) / 365
        exc = tot - RF / 365 * cal
        base = r.values if torg else tot
        return float(np.mean(r.values if torg else exc) * sqrt(252) / np.std(base, ddof=1))
    # L10 (Д7): «равные веса» — формула stage5b W1_EW (пропуск = 0, делитель 3); stage5 — отдельный столбец
    return {"sharpe_ew": sharpe(pe_r, pe_e), "sharpe_srednee_po_bumagam_s_dannymi": sharpe(ew_r, ew_e),
            "sharpe_pechat": sharpe(pe_r, pe_e),
            "sharpe_torgovyj": sharpe(pe_r, pe_e, torg=True), "dohodnost_pct": np.mean(st["ret"]),
            "ekspoziciya_pct": np.mean(st["exp"]), "sdelok_vhodov_v_god": np.mean(st["trd"]),
            "prosadka_pct": -np.mean(st["dd"]), "dolya_pribylnyh_dnej_pct": np.mean(st["win"]),
            "sdelok_vhodov": sum(st["ent"]), "sdelok_otrezkov": sum(st["ot"]), "bumag_bez_pozicij": 1,
            "bumagi_bez_pozicij": "C", "dnej": N}


def _rashozhdeniya(row, ozh):
    return [k for k, v in ozh.items()
            if (row[k] != v if isinstance(v, str) else abs(row[k] - v) > 1e-9 * max(1.0, abs(v)))]


@pytest.mark.parametrize("strat", ["S5", "S6"])
def test_l7_ocenka_izvestnyj_otvet_kazhdyj_stolbec(strat):
    pos, dni = _pozicii()
    _, _, row, _ = O.ocenit(pos, _rf(dni), strat, Y.LAST)
    assert _rashozhdeniya(row, _ozhidaemoe(pos, dni)) == []
    assert row["sdelok_vhodov"] == 3 and row["sdelok_otrezkov"] == 4  # A: 2 входа, 3 отрезка (разворот = 2); B: 1
    assert row["prosadka_pct"] <= 0


def test_l7_sharpe_ew_ravno_skheme_pechati_s6_a_stage5_otdelno_pri_propuske_dat():
    """«Равные веса» = stage5b W1_EW: у S6 совпадает со схемой печати; stage5 (среднее по бумагам со строкой) — другое число."""
    pos, dni = _pozicii()
    _, _, row, _ = O.ocenit(pos, _rf(dni), "S6", Y.LAST)
    assert abs(row["sharpe_ew"] - row["sharpe_pechat"]) < 1e-12
    assert abs(row["sharpe_ew"] - row["sharpe_srednee_po_bumagam_s_dannymi"]) > 0.05


def test_l7_otrezki_sovpadayut_s_zhurnalom_sdelok():
    pos, _ = _pozicii()
    tr, _ = K.journal(pos)
    assert len(tr) == sum(O.chislo_otrezkov(g.sort_values("date")["position"]) for _, g in pos.groupby("ticker"))
    assert O.chislo_otrezkov([0, 1, 1, -1, 0, -1]) == 3  # +1, разворот в −1, пауза, −1
    assert O.chislo_otrezkov([]) == 0 and O.chislo_otrezkov([0, 0]) == 0


def test_l7_mutaciya_sdvig_pozicii_na_den_lovitsya():
    pos, dni = _pozicii()
    sd = pos.copy()
    sd["position"] = sd.groupby("ticker")["position"].shift(1).fillna(0.0)  # позиция на день позже, доходность та же
    _, _, row, _ = O.ocenit(sd, _rf(dni), "S6", Y.LAST)
    ploh = _rashozhdeniya(row, _ozhidaemoe(pos, dni))
    assert "sharpe_ew" in ploh or "dolya_pribylnyh_dnej_pct" in ploh


def test_l7_mutaciya_komissiya_ocenki_x8_lovitsya(monkeypatch):
    pos, dni = _pozicii()
    comm8 = 8 * COMM
    po, st_, wn = Y.portfolio_ew, Y.stats_table, O.V.wide_net
    monkeypatch.setattr(Y, "portfolio_ew", lambda d, rf: po(d, rf, comm8))
    monkeypatch.setattr(Y, "stats_table", lambda d: st_(d, comm=comm8))
    monkeypatch.setattr(O.V, "wide_net", lambda d, comm=comm8: wn(d, comm8))
    _, _, row, _ = O.ocenit(pos, _rf(dni), "S6", Y.LAST)
    ploh = _rashozhdeniya(row, _ozhidaemoe(pos, dni))
    assert {"dohodnost_pct", "sharpe_ew", "sharpe_pechat"} <= set(ploh)


def test_l7_mutaciya_delitel_sdelok_lovitsya(monkeypatch):
    pos, dni = _pozicii()
    st_ = Y.stats_table

    def razdelen(d, **kw):
        t = st_(d, **kw)
        t["trades_yr"] = t["entries"] / 4.0  # делитель «4 года» вместо n/252
        return t
    monkeypatch.setattr(Y, "stats_table", razdelen)
    _, _, row, _ = O.ocenit(pos, _rf(dni), "S6", Y.LAST)
    assert "sdelok_vhodov_v_god" in _rashozhdeniya(row, _ozhidaemoe(pos, dni))


def test_l7_mutaciya_stavka_hvosta_nol_lovitsya():
    pos, dni = _pozicii()
    _, _, row, _ = O.ocenit(pos, _rf(dni) * 0.0, "S6", Y.LAST)
    assert "sharpe_ew" in _rashozhdeniya(row, _ozhidaemoe(pos, dni))


def _pozicii_s_hvostom():
    """Две бумаги с 01.10.2025 по 03.02.2026: позиция +1 в январе 2026."""
    dni = pd.bdate_range("2025-10-01", "2026-02-03")
    lr = np.random.default_rng(3).normal(0.0004, 0.01, (len(dni), 2))
    rows = []
    for j, tk in enumerate(("A", "B")):
        p = np.where((dni >= "2026-01-12") & (dni <= "2026-01-23"), 1.0, 0.0)
        p = p if tk == "A" else np.where(dni >= "2025-11-03", 1.0, 0.0)
        rows += [(tk, d, p[i], p[i] * lr[i, j]) for i, d in enumerate(dni)]
    pos = pd.DataFrame(rows, columns=["ticker", "date", "position", "daily_gross_return"])
    pos.insert(0, "strategy", "S6_VWAP")
    pos.insert(0, "variant", "V0")
    return pos, dni


def test_l7_tablicy_stolbcy_sdelok_i_hvost_2026():
    pos, dni = _pozicii_s_hvostom()
    svod, godam, tikeram = O.tablicy(pos, _rf(dni))
    assert "sdelok_za_period" not in svod.columns and "sdelok" not in tikeram.columns
    assert {"sdelok_vhodov", "sdelok_otrezkov", "bumagi_bez_pozicij"} <= set(svod.columns)
    assert {"sdelok_vhodov", "sdelok_otrezkov"} <= set(tikeram.columns)
    assert (svod["prosadka_pct"] <= 0).all()
    hv = godam[godam["god"] == 2026]
    n26 = len(pd.bdate_range("2026-01-01", "2026-02-03"))
    assert len(hv) == 1 and hv["primechanie"].iloc[0] == f"{n26} дней, не годовой показатель"
    assert int(hv["dnej"].iloc[0]) == n26
    assert (godam[godam["god"] != 2026]["primechanie"].fillna("") == "").all()
