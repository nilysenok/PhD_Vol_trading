"""K1: известные ответы метрик (ручной расчёт) и мутации metriki.py. Без сети, без записи боевых файлов."""
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "moex_volatility" / "kontr" / "metriki.py"


def zagruzit(zameny=()):
    """Загрузить metriki.py, применив текстовые замены (каждая обязана сработать ровно раз)."""
    text = SRC.read_text(encoding="utf-8")
    for a, b in zameny:
        assert text.count(a) == 1, f"мутация не применилась: {a!r}"
        text = text.replace(a, b)
    m = types.ModuleType("metriki_mut")
    exec(compile(text, "metriki_mut", "exec"), m.__dict__)
    return m


def proverki(m):
    """Все известные ответы; любое расхождение — AssertionError."""
    # чистая доходность: комиссия 0,05 % за сторону на |Δpos|
    net = m.chistaya([0, 1, 1, 0], [0.0, 0.01, 0.02, 0.0], 0.0005)
    np.testing.assert_allclose(net, [0.0, 0.0095, 0.02, -0.0005], atol=1e-15)
    # позиция уже открыта на первом баре: комиссия входа берётся (prepend 0)
    net = m.chistaya([-1, -1, 0], [0.01, 0.0, 0.0], 0.0005)
    np.testing.assert_allclose(net, [0.0095, 0.0, -0.0005], atol=1e-15)
    # плечо: экспозиция 2 → ФДР 0 (не отрицательный), маржа (ставка + 2 %)/365 · (2 − 1)
    one = pd.DataFrame({"A": [0.0]}, index=pd.date_range("2022-01-03", periods=1))
    pl = m.portfel(one, one + 2.0, [0.001], [0.1])
    assert pl["total_ret"].iloc[0] == pytest.approx(-0.12 / 365.0, abs=1e-15)
    # Шарп [1,2,3,4]: 2,5·√252/√(5/3) при ddof=1
    assert m.sharpe([1, 2, 3, 4]) == pytest.approx(30.740852297878796, abs=1e-9)
    # показатели бумаги: 8 баров, три входа 0→≠0, просадка 0,5 %, 3 из 4 дней в позиции прибыльны
    pos = [0, 1, 1, 0, -1, 0, 0, 1]
    net = [0, 0.01, -0.005, 0, 0.02, 0, 0, 0.01]
    r = m.metriki_bumagi(pos, net)
    assert r["dohodnost_pct"] == pytest.approx(0.035 * 252 / 8 * 100, abs=1e-9)   # 110,25
    assert r["ekspoziciya_pct"] == pytest.approx(50.0, abs=1e-9)
    assert r["sdelok_v_god"] == pytest.approx(3 * 252 / 8, abs=1e-9)              # 94,5
    assert r["prosadka_pct"] == pytest.approx(0.5, abs=1e-9)
    assert r["pribylnyh_pct"] == pytest.approx(75.0, abs=1e-9)
    # портфель 1/2: экспозиция [1; 0; 0,5], ФДР [0; 0,001; 0,0015], excess = total − rf_cd
    idx = pd.date_range("2022-01-03", periods=3)
    nw = pd.DataFrame({"A": [0.01, 0.0, -0.02], "B": [0.03, 0.0, 0.0]}, index=idx)
    aw = pd.DataFrame({"A": [1.0, 0.0, 1.0], "B": [1.0, 0.0, 0.0]}, index=idx)
    p = m.portfel(nw, aw, [0.001, 0.001, 0.003], [0.1, 0.1, 0.1])
    np.testing.assert_allclose(p["total_ret"], [0.02, 0.001, -0.0085], atol=1e-15)
    np.testing.assert_allclose(p["excess_ret"], [0.019, 0.0, -0.0115], atol=1e-15)
    k = m.pokazateli_portfelya(p)
    assert k["sharpe_izbytochnyj"] == pytest.approx(2.7348170645824377, abs=1e-9)
    assert k["sharpe_torgovyj"] == pytest.approx(3.464101615137755, abs=1e-9)
    assert k["ekspoziciya_portfelya_pct"] == pytest.approx((1.0 + 0.0 + 0.5) / 3 * 100, abs=1e-9)
    # корреляция
    assert m.korrelyaciya([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0, abs=1e-12)
    assert m.korrelyaciya([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0, abs=1e-12)


def test_izvestnye_otvety():
    proverki(zagruzit())


def test_nulevoj_razbros_daet_nol_a_ne_nan():
    m = zagruzit()
    assert m.sharpe([0.01, 0.01, 0.01]) == 0.0
    assert m.metriki_bumagi([0, 0, 0], [0.0, 0.0, 0.0])["pribylnyh_pct"] == 0.0   # нет дней в позиции


def test_pustaya_lenta_v_sharpe():
    m = zagruzit()
    assert m.sharpe(np.array([])) == 0.0
    assert m.sharpe([0.01]) == 0.0


MUTACII = {
    "komissiya_ne_vzyata": [("np.abs(dp) * comm", "np.abs(dp) * 0.0")],
    "ddof0_v_sharpe": [("def sharpe(x, ddof=1, bpy=BPY)", "def sharpe(x, ddof=0, bpy=BPY)")],
    "ddof0_v_izbytochnom": [('np.std(port["total_ret"], ddof=1)', 'np.std(port["total_ret"], ddof=0)')],
    "sharpe_po_torgovoj_vmesto_izbytochnoj": [('np.mean(port["excess_ret"])', 'np.mean(port["trading_ret"])')],
    "perepytan_znak_pozicii_v_komissii": [("dp = np.diff(pos, prepend=0.0)", "dp = np.diff(pos, prepend=pos[0])")],
    "fdr_bez_maksimuma": [("np.maximum(0.0, 1.0 - eksp) * rf_cd", "(1.0 - eksp) * rf_cd")],
    "vhody_schitayut_pervyj_bar": [("(np.abs(pos[1:]) > 0) & (np.abs(pos[:-1]) == 0)", "(np.abs(pos[1:]) > 0)")],
    "godovaya_shkala_365": [("BPY = 252", "BPY = 365")],
}


@pytest.mark.parametrize("name", sorted(MUTACII))
def test_mutaciya_lovitsya(name):
    mut = zagruzit(MUTACII[name])
    with pytest.raises(AssertionError):
        proverki(mut)
