"""K43: `PARA_LUCHSHAYA.md` — подписи по содержимому пары (не «зашито I06»), таблица «рядом», пометка о парах из одного варианта по Шарпу S2 на разработке, ширина и повтор побайтно."""
import re

import pandas as pd
import pytest

from kontr_pr_k40 import PRAVILA, SLED, ZAKR, katalog_par, znach
from moex_volatility.kontr.pravila import para_smesh as pm
from test_kontr_pr_k40_para import bloki, razr_zaglushka

S1A, S2A = znach(0.9, 1.5, 3.3, 71.8), znach(0.8, 1.6, 3.9, 70.0, 130)
S1B, S2B = znach(0.4, 0.8, 4.5, 41.8, 66), znach(0.5, 0.9, 4.7, 41.8, 66)
SOSEDI = (("Q2", "Q3"), ("Q1", "Q1"), ("Q2", "Q2"), ("Q3", "Q3"))


def _kat(tmp_path):
    zn = lambda a, b: {(s, e): (a, b) for s in ("osnovnoj", "2022_2025") for e in (ZAKR, SLED)}
    kat = katalog_par(tmp_path, {"Q1": ("10m", zn(S1A, S2A)), "Q2": ("10m", zn(S1B, S2B)), "Q3": ("1d", zn(S1A, S2B))})
    so = pd.DataFrame({"variant": ["Q1", "Q2", "Q3"], "krug_razrabotki": [7, 8, 9], "S1_sharpe_razr": [1.0, 1.2, 0.6], "S2_sharpe_razr": [0.12, 1.1, 0.55]})
    so.to_csv(kat / "SVOD_OTKRYTIJ.csv", index=False)
    for krug, (vid, a, b) in zip((7, 8, 9), (("Q1", 1.0, 0.12), ("Q2", 1.2, 1.1), ("Q3", 0.6, 0.55))):        # K45: условия разработки — из `KRUG_N.csv` варианта
        pd.DataFrame([{"variant": vid, "ispolnenie": e, "S1_sharpe_izbytochnyj": a, "S2_sharpe_izbytochnyj": b, "sdelok_vsego_S1": 80, "sdelok_vsego_S2": 80}
                      for e in (ZAKR, SLED)]).to_csv(kat / f"KRUG_{krug}.csv", index=False)
    pd.DataFrame([{"s1": "Q1", "s2": "Q3", "rezhim": "po_karte", "srez": "osnovnoj", "isp_S1": SLED, "isp_S2": ZAKR, "korrelyaciya": 0.25, "korrelyaciya_polnyj": 0.5, "dnej": 9}]
                 ).to_csv(kat / "PARA_Q1_Q3_korr_2226.csv", index=False)
    return kat


def _sobrat(tmp_path, papka):
    (tmp_path / papka).mkdir()
    kat = _kat(tmp_path / papka)
    out = tmp_path / (papka + "_out")
    pm.postroit(kat, out, "Q1", "Q3", razr_zaglushka)
    pm.luchshaya(kat, out, "Q1", "Q3", SOSEDI)
    return (out / "PARA_LUCHSHAYA.md").read_text(encoding="utf-8")


def proverit(md):
    assert "# Лучшая пара по правилу К-034: S1 Q1 + S2 Q3" in md and "I06" not in md and "AD06" not in md and "AF05" not in md
    assert "S1 — Q1 (" in md and "круг 7)" in md and "S2 — Q3." in md
    assert "выборка отбора Q1 и Q3 (Шарп S1 " in md


def test_podpisi_po_soderzhaniyu_pary(tmp_path):
    proverit(_sobrat(tmp_path, "a"))


def test_mutant_zashito_i06(tmp_path):
    md = _sobrat(tmp_path, "a").replace("выборка отбора Q1 и Q3", "выборка отбора I06")
    with pytest.raises(AssertionError):
        proverit(md)


def test_tablica_ryadom_i_otvechaet_pravilu(tmp_path):
    md = _sobrat(tmp_path, "a")
    b = bloki(md)
    stroki = [s for s in b if s.startswith("Q")]
    assert [s.split()[0] for s in stroki] == ["Q1/Q3", "Q2/Q3", "Q1/Q1", "Q2/Q2", "Q3/Q3"]       # сама пара — первой, затем соседи в заданном порядке
    assert stroki[0].split()[-1] == "0.250" and stroki[1].split()[-1] == "—"                       # корреляция открытого периода — только у посчитанной пары
    assert "в скобках Шарп S2): Q1 (0.12). Отвечают: Q2 (1.10), Q3 (0.55)." in md
    assert all(len(s) <= 60 for s in b)


def test_povtor_pobajtno(tmp_path):
    assert _sobrat(tmp_path, "a") == _sobrat(tmp_path, "b")


def proverit_luchshuyu(md):
    """K45/K45b: `PARA_LUCHSHAYA.md` — по содержимому: пара из заголовка = параметры пересборки (`PARA_<s1>_<s2>.csv`), пометки «отвечает» выводятся из `KRUG_N.csv`,
    таблица «рядом» = лучшая пара + константа `para_smesh.SOSEDI` без неё, в её порядке, только с файлами ворот; корреляция пары из одного варианта — из `VOROTA_<id>.csv`.
    Только выпущенные файлы, открытый период не читается."""
    m = re.match(r"# Лучшая пара по правилу К-034: S1 (\S+) \+ S2 (\S+)\n", md)
    assert m, "заголовок"
    s1, s2 = m.groups()
    t = pd.read_csv(PRAVILA / f"PARA_{s1}_{s2}.csv")
    assert set(t.s1) == {s1} and set(t.s2) == {s2} and (PRAVILA / f"VOROTA_{s1}.csv").exists()          # параметры пересборки = пара из заголовка
    assert f"выборка отбора {s1 if s1 == s2 else s1 + ' и ' + s2} (Шарп S1" in md and "выборка отбора I06" not in md
    stroki = [s for s in bloki(md) if "/" in s.split()[0] and s.split()[0] != "S1/S2"]
    ryadom = [f"{s1}/{s2}"] + [f"{a}/{b}" for a, b in pm.SOSEDI if (a, b) != (s1, s2) and all((PRAVILA / f"VOROTA_{x}.csv").exists() for x in (a, b))]
    assert [s.split()[0] for s in stroki][0] == f"{s1}/{s2}" and [s.split()[0] for s in stroki] == ryadom
    odin = [a for a, b in (s.split("/") for s in (x.split()[0] for x in stroki)) if a == b]
    ok = {a: pm._otvechaet(PRAVILA, a, pm.ispolneniya(PRAVILA, a, a)["po_karte"][0]) for a in odin}
    net = ", ".join(f"{a} ({z:.2f})" for a, (o, z) in ok.items() if not o) or "таких нет"
    da = ", ".join(f"{a} ({z:.2f})" for a, (o, z) in ok.items() if o) or "таких нет"
    assert "не отвечает пара" in md and f"{net}. Отвечают: {da}." in md        # пометки — из данных разработки, не из текста
    assert ok["AG11"][0] and "AG11 (0.89)" in da                                  # AG11: S1 0,97 / 79 сделок, S2 0,89 / 83 на следующем баре
    k = [x for x in stroki if x.startswith("AG11/AG11")][0].split()
    assert k[-1] == "0.901"                                                        # корреляция AG11/AG11 из ворот
    proverit_korrelyacii(md, s1, s2)
    assert all(len(s) <= 60 for s in bloki(md))


OTKRYTYE = (("Период 2022–03.02.2026:", "osnovnoj"), ("Период 2022–2025:", "2022_2025"))


def _blok_perioda(md, zagolovok):
    """Строки блока кода, идущего сразу за заголовком периода."""
    i = md.index("\n" + zagolovok + "\n") + len(zagolovok) + 2
    return md[i:].split("```")[1].strip("\n").splitlines()


def proverit_korrelyacii(md, s1, s2):
    """T62: строки корреляции в блоках открытых периодов — по виду пары. Один вариант: «не посчитано» (разработка) и «нет в файле ворот» есть, торговый ряд = `korrelyaciya`
    из `VOROTA_<id>.csv` по исполнению карточки. Разные варианты: обе корреляции = числам `PARA_<s1>_<s2>_korr_2226.csv` (режим `po_karte`), «не посчитано» в блоках нет."""
    isp = pm.ispolneniya(PRAVILA, s1, s2)["po_karte"]
    for zag, srez in OTKRYTYE:
        b = _blok_perioda(md, zag)
        torg = [s for s in b if s.startswith("корреляция S1–S2")]
        polnyj = [s for s in b if s.startswith("по полному ряду")]
        assert len(torg) == 1 and len(polnyj) == 1, zag
        if s1 == s2:
            v = pd.read_csv(PRAVILA / f"VOROTA_{s1}.csv")
            z = v[(v["variant"] == s1) & (v["ispolnenie"] == isp[0]) & (v["srez"] == srez)]["korrelyaciya"]
            assert len(z) == 1 and torg[0].split()[-1] == f"{z.iloc[0]:.3f}", zag
            assert polnyj[0].split()[-1:] == ["ворот"], zag
        else:
            p = pd.read_csv(PRAVILA / f"PARA_{s1}_{s2}_korr_2226.csv")
            x = p[(p["rezhim"] == "po_karte") & (p["srez"] == srez)]
            assert len(x) == 1, zag
            assert torg[0].split()[-1] == f"{x['korrelyaciya'].iloc[0]:.3f}" and polnyj[0].split()[-1] == f"{x['korrelyaciya_polnyj'].iloc[0]:.3f}", zag
            assert not any("не посчитано" in s for s in b), zag
    if s1 == s2:
        assert "не посчитано" in md and "нет в файле ворот" in md


def test_nastoyashchaya_luchshaya_pomecheny_pary_i_podpis():
    proverit_luchshuyu((PRAVILA / "PARA_LUCHSHAYA.md").read_text(encoding="utf-8"))
