"""K43: `PARA_LUCHSHAYA.md` — подписи по содержимому пары (не «зашито I06»), таблица «рядом», пометка о парах из одного варианта по Шарпу S2 на разработке, ширина и повтор побайтно."""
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
    assert "Шарп S2 на разработке ≤ 0,5 — в скобках): Q1 (0.12). Отвечают: Q2 (1.10), Q3 (0.55)." in md
    assert all(len(s) <= 60 for s in b)


def test_povtor_pobajtno(tmp_path):
    assert _sobrat(tmp_path, "a") == _sobrat(tmp_path, "b")


def test_nastoyashchaya_luchshaya_pomecheny_pary_i_podpis():
    """Выпущенный `PARA_LUCHSHAYA.md` (пересобран): подпись по паре AD06 + AF05, восемь пар рядом, без чтения открытого периода — только из выпущенных файлов."""
    md = (PRAVILA / "PARA_LUCHSHAYA.md").read_text(encoding="utf-8")
    assert "S1 AD06 + S2 AF05" in md and "выборка отбора AD06 и AF05" in md and "выборка отбора I06" not in md
    pary = [s.split()[0] for s in bloki(md) if "/" in s.split()[0] and s.split()[0][0] == "A" or s.startswith("I06/")]
    assert pary == ["AD06/AF05", "AC01/AF05", "AD05/AF05", "AD06/I06", "AC01/AC01", "AD06/AD06", "AF05/AF05", "I06/I06"]
    assert "не отвечает пара" in md and "AC01 (0.12), AD06 (0.13). Отвечают: AF05 (1.12), I06 (0.55)." in md
    assert all(len(s) <= 60 for s in bloki(md))
