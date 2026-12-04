"""K7, якорь: V01 через счётчик (`krug_schet`) = честный К-013. Нужны куб и якоря K6 (не коммитятся); нет их — тест пропускается.

Позиции `positions_do_goda_Y.parquet` — 136 клеток из 136 (стратегия × бумага × год); Шарпы К-013 −0,1307 / −0,0223 (закрытие d); при d+1 равны R5
(`razbor/R5_ispolnenie.csv`): закрытие d+1 0,08 / 0,30, открытие d+1 −0,21 / −0,12; все 13 чисел R5 воспроизведены.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr.chestnyj import dvizhok, krug_mera, krug_schet, krug_varianty as kv, portfel_e
from moex_volatility.kontr.chestnyj.kub_chtenie import Kub

KUB = Path("moex_volatility/kontr/out/kub/k6_2026-12-04")
YAKOR = Path("moex_volatility/kontr/out/k6_yakor/positions_do_goda_Y.parquet")
R5 = Path("docs/plany/kontr/chestnyj/razbor/R5_ispolnenie.csv")
pytestmark = pytest.mark.skipif(not (KUB.exists() and YAKOR.exists()), reason="нет куба K6 или якорей")
V01 = kv.KARTA_1[0]


@pytest.fixture(scope="module")
def schet(tmp_path_factory):
    kesh = tmp_path_factory.mktemp("kesh")
    kub = Kub(KUB)
    per = portfel_e.Period(kub)
    out = {}
    for e in range(3):
        vyb = krug_schet.vybory_klyucha(KUB, V01.klyuch_vybora, e, kesh, processy=4, log=lambda *_: None)
        poz = krug_schet.pozicii_varianta(kub, V01, vyb)
        out[e] = {"vyb": vyb, "poz": poz, "zn": krug_mera.pokazateli(per, poz, e)}
    return kub, per, out


def test_yakor_V01_pozicii_136_iz_136(schet):
    kub, per, out = schet
    ank = pd.read_parquet(YAKOR)
    ok = vsego = 0
    for sid in dvizhok.STRATEGII:
        for t in per.bumagi:
            for g in (2022, 2023, 2024, 2025):
                a, b = kub.granicy_goda(t, g)
                mine = out[0]["poz"][sid][t][a - per.a[t]:b - per.a[t]]
                ref = ank[(ank.strategy == sid) & (ank.ticker == t) & (ank.year == g)].sort_values("date")["position"].values
                vsego += 1
                ok += bool(len(ref) == len(mine) and np.array_equal(np.round(mine, 6), ref))
    print(f"якорь V01 через счётчик: {ok} из {vsego}")
    assert (ok, vsego) == (136, 136)


def test_yakor_V01_sharpe_K013_i_R5(schet):
    _, _, out = schet
    z0, z1, z2 = (out[e]["zn"] for e in range(3))
    assert round(z0[("S1", "sharpe_izbytochnyj")], 4) == -0.1307 and round(z0[("S2", "sharpe_izbytochnyj")], 4) == -0.0223
    assert [round(z[(s, "sharpe_izbytochnyj")], 2) for z in (z2,) for s in ("S1", "S2")] == [0.08, 0.30]
    assert [round(z[(s, "sharpe_izbytochnyj")], 2) for z in (z1,) for s in ("S1", "S2")] == [-0.21, -0.12]


def test_yakor_V01_vse_chisla_R5_vosproizvedeny(schet):
    _, _, out = schet
    r5 = pd.read_csv(R5)
    r5 = r5[r5.variant == "do_goda_Y"]
    for e, nm in enumerate(("zakrytie_d", "otkrytie_d1", "zakrytie_d1")):
        for r in r5[r5.ispolnenie == nm].itertuples():
            assert out[e]["zn"][(r.strategiya, r.pokazatel)] == pytest.approx(r.znachenie, abs=1e-9), (nm, r.strategiya, r.pokazatel)


@pytest.mark.parametrize("e", (0, 1, 2))
def test_V01_vybor_raven_klejke_k6_vseh_136_kletok(schet, e):
    """Выбор счётчика = кэш отбора K6 (`otbor_kuba.klejka`, до года Y): порядок топ-10 и флаг резерва во всех 136 клетках, все три исполнения."""
    import pickle
    kl = pickle.loads((KUB / f"klejka_chest_e{e}.pkl").read_bytes())
    vyb = schet[2][e]["vyb"]
    assert set(vyb) == set(kl) and len(kl) == 136
    assert all([k for k, _ in vyb[c]["top10"]] == [k for k, _ in kl[c]["top10"]] and vyb[c]["rezerv"] == kl[c]["rezerv"] for c in kl)


def test_V08_odin_eto_rang_1_bazy(schet):
    kub, per, out = schet
    by = {v.nomer: v for v in kv.KARTA_1}
    from moex_volatility.kontr.chestnyj import krug_sborka
    for sid, t, g in (("S1", "SBER", 2023), ("S2", "LKOH", 2025)):
        k1 = out[0]["vyb"][(sid, t, g)]["top10"][0][0]
        a, b = kub.granicy_goda(t, g)
        mine = krug_sborka.pozicii_goda(kub, sid, t, g, [k for k, _ in out[0]["vyb"][(sid, t, g)]["top10"][:by["V08"].top]], by["V08"].sborka)
        assert np.array_equal(mine, np.asarray(kub.poz(sid, t)[k1, a:b], float))


def test_V11_polnaya_setka_na_nastoyashchej_kletke_ravna_pryamomu_pereboru():
    """S2, SBER, год 2023, закрытие d: полная сетка по ячейкам = перебор 23 328 комбинаций на лету (Шарп до 9 знаков, фильтр, резерв, порядок)."""
    from moex_volatility.kontr.chestnyj import krug_okno as ko, krug_vybor as kvy
    kub = Kub(KUB)
    m = ko.OknoOkno(kub, "S2", "SBER", 2023, ("rash",), 0, 0)
    res = [(k, round(m(k)[0], 9), m(k)[1], m(k)[2]) for k in range(23328)]
    ok = [r for r in res if r[1] > 0 and r[2] > -0.3 and r[3] > 5]
    pul = ok if ok else res
    ozhid = [k for k, *_ in sorted(pul, key=lambda r: r[1], reverse=True)[:10]]
    r = kvy.polnaya(kub, "S2", "SBER", 2023, ("rash",), 0, 0, "sharpe", True)
    assert [k for k, _ in r["top10"]] == ozhid and r["rezerv"] == (not ok)


def test_yakor_V01_mera_razbora(schet):
    _, _, out = schet
    assert krug_mera.mera(krug_mera.otkloneniya(out[0]["zn"])) == pytest.approx(119.378994, abs=1e-5)
    assert krug_mera.planka(119.4) == "нет"
