"""K29: регресс на данных РАЗРАБОТКИ (27.03.2015–30.12.2021; ≥ 2022 не читается), пробная сборка вне списка W (`ZZ29`, три бумаги): сумма отдельных прогонов членов
(E02 — 1d, I04 — 1d, H02 — 1d, N13 — 1w, T03 — 10m, блок `razryv_otkr`; карточки — настоящие `varianty/*.json`) = независимый pandas-расчёт; сборка из одного члена = сам вариант.
Числа результатов не записываются. Нет данных разработки — тест пропускается."""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import kontr_pr_k29 as K
from moex_volatility.kontr.pravila import dannye_tf, krug, para, pokazateli_schet as ps, sborka_zagruzka as sz
from test_kontr_pr_k29_summa import _summa

BUM = ("SBER", "LKOH", "MTLR")
REAL = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila" / "varianty"


@pytest.fixture(scope="module")
def ist():
    if not (dannye_tf.KATALOG / "razrabotka" / "bars_10m.parquet").exists():
        pytest.skip("нет out/pravila/razrabotka (сборка K12)")
    return krug.istochnik_razrabotki()


def _kat(tmp_path, *karty):
    for i in ("E02", "I04", "H02", "N13", "T03"):
        shutil.copy(REAL / f"{i}.json", tmp_path / f"{i}.json")
    return K.napisat(tmp_path, *karty)


@pytest.mark.parametrize("div", [False, True])
def test_probnaya_sborka_ravna_summe_otdelnyh_progonov_na_razrabotke(tmp_path, ist, div):
    s1 = [K.chlen("E02", "S1", 1.0), K.chlen("I04", "S1", 0.5), K.chlen("H02", "S1", 1.0), K.chlen("N13", "S1", 0.3), K.chlen("T03", "S1", 2.0)]
    s2 = [K.chlen("E02", "S2", 1.0), K.chlen("I04", "S2", 0.5), K.chlen("N13", "S2", 0.3)]
    sb = sz.zagruzit(_kat(tmp_path, K.sborka("ZZ29", s1, s2)) / "ZZ29.json")
    rez = K.schitat(ist, sb, div, bumagi=BUM, per=ps.RAZRABOTKA)
    for e in K.ES:
        for sid in ("S1", "S2"):
            ref = _summa(ist, getattr(sb, sid), e, div, ps.RAZRABOTKA, BUM)
            rs = getattr(rez[e], sid)
            for t in BUM:
                r, z = rs.ryady[t], ref[t]
                assert r["dni"].max() <= np.datetime64("2021-12-30") and len(r["dni"]) == len(z) > 1500
                for k in ("net", "kom", "poz"):
                    assert np.allclose(r[k], z[k].values, rtol=1e-11, atol=1e-14), (div, e, sid, t, k)
            assert rs.sdelki.shape[1] == 5 and len(rs.sdelki) > 50


def test_sborka_iz_odnogo_chlena_ravna_variantu_na_razrabotke(tmp_path, ist):
    var = _kat(tmp_path, K.sborka("ZZ29", [K.chlen("E02", "S1")], [K.chlen("E02", "S2")]))
    sb, v = sz.zagruzit(var / "ZZ29.json"), sz.zagruzit(var / "E02.json")
    a, b = K.schitat(ist, v, True, bumagi=BUM, per=ps.RAZRABOTKA), K.schitat(ist, sb, True, bumagi=BUM, per=ps.RAZRABOTKA)
    for e in K.ES:
        for sid in ("S1", "S2"):
            assert getattr(a[e], sid).shest == getattr(b[e], sid).shest and getattr(a[e], sid).port.equals(getattr(b[e], sid).port)
        assert a[e].korr == b[e].korr and a[e].gody == b[e].gody and a[e].period == b[e].period
    for f in (lambda r: para.momenty("X", r, "o"), lambda r: para.poloviny("X", r)):                   # моменты и половины разработки — те же
        pd.testing.assert_frame_equal(pd.DataFrame(f(a)), pd.DataFrame(f(b)), check_exact=True)
