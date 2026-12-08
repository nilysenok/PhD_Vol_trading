"""K45: корреляция пары из одного варианта — из `VOROTA_<id>.csv` (по исполнению пары); условия «отвечает правилу» — из `KRUG_N.csv`;
условие «сделок ≥ 50» в сводке сдвигов точной устойчивости (замечание V37) — на синтетике, с мутантами. Только синтетика, открытый период не читается."""
import inspect
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kontr_pr_k40 import SLED, ZAKR, katalog_par, rez_sint, znach
from moex_volatility.kontr.pravila import para_smesh as pm, paket_ustoj2226 as u26

Z = znach(0.9, 1.5, 3.3, 71.8)


def _kat(tmp_path, kor=None):
    """Каталог одного варианта Q (внутридневной) со столбцом `korrelyaciya` в `VOROTA_Q.csv`: по (срез, исполнение)."""
    kat = katalog_par(tmp_path, {"Q": ("10m", {(s, e): (Z, Z) for s in ("osnovnoj", "2022_2025") for e in (ZAKR, SLED)})})
    t = pd.read_csv(kat / "VOROTA_Q.csv")
    t["korrelyaciya"] = [(kor or {}).get((s, e), np.nan) for s, e in zip(t.srez, t.ispolnenie)]
    t.to_csv(kat / "VOROTA_Q.csv", index=False)
    return kat


KOR = {("osnovnoj", SLED): 0.9, ("osnovnoj", ZAKR): 0.6, ("2022_2025", SLED): 0.8, ("2022_2025", ZAKR): 0.5}


def proverit_korr(kat):
    assert pm.korr_odnogo(kat, "Q", "osnovnoj", (SLED, SLED)) == 0.9 and pm.korr_odnogo(kat, "Q", "2022_2025", (SLED, SLED)) == 0.8
    assert pm.korr_odnogo(kat, "Q", "osnovnoj", (ZAKR, ZAKR)) == 0.6                                    # исполнение пары, не «первая строка»
    assert np.isnan(pm.korr_odnogo(kat, "Q", "osnovnoj", (SLED, ZAKR)))                                 # исполнения S1 и S2 разные — «не посчитано»
    assert np.isnan(pm.korr_odnogo(kat, "Z", "osnovnoj", (SLED, SLED)))                                 # файла нет
    assert pm.korr_otkrytogo(kat, "Q", "Q", "po_karte", "osnovnoj", isp=(SLED, SLED)) == 0.9
    assert np.isnan(pm.korr_otkrytogo(kat, "Q", "Q", "po_karte", "osnovnoj", "korrelyaciya_polnyj", (SLED, SLED)))      # полного ряда в файле ворот нет


def test_korrelyaciya_odnogo_varianta_iz_vorot(tmp_path):
    proverit_korr(_kat(tmp_path, KOR))


def test_mutant_korrelyaciya_ne_po_ispolneniyu(monkeypatch, tmp_path):
    kat = _kat(tmp_path, KOR)
    orig = pm.korr_odnogo
    monkeypatch.setattr(pm, "korr_odnogo", lambda k, v, s, isp: orig(k, v, s, (SLED, SLED)))           # исполнение зашито
    with pytest.raises(AssertionError):
        proverit_korr(kat)


def test_mutant_korrelyaciya_ne_po_srezu(monkeypatch, tmp_path):
    kat = _kat(tmp_path, KOR)
    orig = pm.korr_odnogo
    monkeypatch.setattr(pm, "korr_odnogo", lambda k, v, s, isp: orig(k, v, "osnovnoj", isp))           # срез потерян
    with pytest.raises(AssertionError):
        proverit_korr(kat)


def test_para_odnogo_varianta_v_tablice(tmp_path):
    kat = _kat(tmp_path, KOR)
    rez = rez_sint()
    row = pm.sobrat(kat, "Q", "Q", pm.ispolneniya(kat, "Q", "Q"), lambda isp: pm.razrabotka(rez, rez, isp))
    r = row[("osnovnoj", "po_karte")]
    assert r["korrelyaciya"] == 0.9 and np.isnan(r["korrelyaciya_polnyj"])
    assert pm._kor(r, "korrelyaciya_polnyj", "Q", "Q") == pm.NET_V_VOROTAH and pm._kor(r, "korrelyaciya_polnyj", "Q", "R") == pm.NE_POSCHITANO


# ---------- условия «отвечает правилу» ----------
def _krug(tmp_path, s1, s2, n1=80, n2=80):
    kat = _kat(tmp_path)
    pd.DataFrame([{"variant": "Q", "ispolnenie": e, "S1_sharpe_izbytochnyj": s1, "S2_sharpe_izbytochnyj": s2, "sdelok_vsego_S1": n1, "sdelok_vsego_S2": n2}
                  for e in (ZAKR, SLED)]).to_csv(kat / "KRUG_1.csv", index=False)
    return kat


@pytest.mark.parametrize("s1,s2,n1,n2,ok", [(0.9, 0.8, 80, 80, True), (0.4, 0.8, 80, 80, False), (0.9, 0.4, 80, 80, False),
                                              (0.9, 0.8, 49, 80, False), (0.9, 0.8, 80, 49, False), (0.9, 0.8, 50, 50, True)])
def test_otvechaet_po_usloviyam_razrabotki(tmp_path, s1, s2, n1, n2, ok):
    assert pm._otvechaet(_krug(tmp_path, s1, s2, n1, n2), "Q", SLED) == (ok, s2)


# ---------- пробел V37: «сделок ≥ 50» в своде шагов ----------
def _D(rows):
    t = pd.DataFrame(rows).assign(ispolnenie=SLED)
    return SimpleNamespace(vid="T", csv=lambda n: t)


def _r(imya, parametr, s1, n1, s2, n2):
    return {"sdvig": imya, "parametr": parametr, "sharpe_izbytochnyj_S1": s1, "sdelok_S1": n1, "sharpe_izbytochnyj_S2": s2, "sdelok_S2": n2}


def _s2_rows():
    """Предмет S2: S1 равна базе во всех сдвигах; Шарп S2 > 0,5 у всех четырёх, сделок ≥ 50 — у двух."""
    b = _r("baza", "", 0.8, 80, 0.9, 80)
    return [b] + [_r(f"porog@S2={i}", "porog@S2", 0.8, 80, 0.8, n) for i, n in enumerate((60, 60, 40, 30))]


def _s1_rows():
    """Предмет S1: два сдвига S1 (Шарп > 0,5; сделок 60 и 40) и один сдвиг порога S2 (S1 равна базе)."""
    b = _r("baza", "", 0.8, 80, 0.9, 80)
    return [b, _r("okno@S1=10", "okno@S1", 0.8, 60, 0.8, 60), _r("okno@S1=60", "okno@S1", 0.8, 40, 0.8, 40), _r("porog@S2=1.5", "porog@S2", 0.8, 80, 0.8, 40)]


def proverit_50():
    fr2 = u26.sdvigi_sled_s2(_D(_s2_rows()))[1]
    assert "Знак Шарпа S2 сохраняют 4 из 4" in fr2 and "условие (б) (Шарп > 0,5, сделок ≥ 50) — 2 из 4" in fr2
    fr1 = u26.sdvigi_sled(_D(_s1_rows()))[1]
    assert "знак Шарпа S1 сохраняют 2 из 2, условие (б) (Шарп > 0,5, сделок ≥ 50) — 1 из 2" in fr1
    assert "S2 (справочно), все 3 сдвигов: знак сохраняют 3 из 3, (б) — 1 из 3" in fr1


def test_uslovie_sdelok_50_v_svode_shagov():
    proverit_50()


@pytest.mark.parametrize("func", ["sdvigi_sled_s2", "sdvigi_sled"])
def test_mutant_ubrano_uslovie_sdelok_50(func, monkeypatch):
    """Мутант: из исходной функции убрано условие `sdelok >= 50` (замена на «всегда»); тест обязан упасть."""
    src = inspect.getsource(getattr(u26, func))
    assert 'sdelok_S2"] >= 50' in src or 'sdelok_S1"] >= 50' in src
    mut = src.replace('sdelok_S2"] >= 50', 'sdelok_S2"] >= 0').replace('sdelok_S1"] >= 50', 'sdelok_S1"] >= 0')
    ns = dict(vars(u26))
    exec(mut, ns)
    monkeypatch.setattr(u26, func, ns[func])
    with pytest.raises(AssertionError):
        proverit_50()
