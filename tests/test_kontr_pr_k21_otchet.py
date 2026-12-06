"""K21, замечание проверяющего V15: строка (д) отчёта берёт `USTOJCHIVOST_<id>_div_sdvig.csv`, если он есть, иначе `USTOJCHIVOST_<id>_sdvig.csv`
(у E-вариантов старый файл — без дивидендов). Придуманные csv во временном каталоге + сверка на настоящих файлах E02, E03, E06, E11 (каталог docs, не данные ворот)."""
import pandas as pd
import pytest

from moex_volatility.kontr.pravila import krug, otchet
from test_kontr_pr_k19_otchet import kat, pisat, sdvigi, zapustit  # noqa: F401  (kat — фикстура)


def sdvigi_n(sohranyayut):
    """Те же 7 сдвигов + базовое, сохраняют (б) первые `sohranyayut`."""
    st = sdvigi()
    for s in st:
        if s["bazovoe"] == 0:
            s["b_vypolneno"] = int(s["znachenie"] - 100 < sohranyayut)
    return st


def stroka_d(kat_, tmp_path, imya="o"):
    tekst, _ = zapustit(kat_, tmp_path / imya)
    return [ln.strip() for ln in tekst.splitlines() if ln.strip().startswith("(д) сохраняют")]


def test_otchet_beret_div_sdvig_esli_est(kat, tmp_path):
    assert stroka_d(kat, tmp_path) == ["(д) сохраняют (б): 3 из 7 сдвигов"]             # только старый файл — читается он
    pisat(kat, "USTOJCHIVOST_X1_div_sdvig", sdvigi_n(6))
    assert stroka_d(kat, tmp_path, "o2") == ["(д) сохраняют (б): 6 из 7 сдвигов"]       # есть оба — читается с дивидендами


def test_otchet_div_sdvig_bez_starogo_faila(kat, tmp_path):
    (kat / "USTOJCHIVOST_X1_sdvig.csv").unlink()
    assert not stroka_d(kat, tmp_path)
    pisat(kat, "USTOJCHIVOST_X1_div_sdvig", sdvigi_n(2))
    assert stroka_d(kat, tmp_path, "o2") == ["(д) сохраняют (б): 2 из 7 сдвигов"]


def test_otchet_mutant_vsegda_staryj_fajl_pojman(kat, tmp_path, monkeypatch):
    pisat(kat, "USTOJCHIVOST_X1_div_sdvig", sdvigi_n(6))
    assert stroka_d(kat, tmp_path) == ["(д) сохраняют (б): 6 из 7 сдвигов"]
    ish = otchet.Vhod.csv
    monkeypatch.setattr(otchet.Vhod, "csv", lambda self, imya: ish(self, imya.replace("_div_sdvig", "_sdvig")))
    assert stroka_d(kat, tmp_path, "o2") == ["(д) сохраняют (б): 3 из 7 сдвигов"]       # на мутанте строка (д) — по старому файлу, тест это различает


@pytest.mark.parametrize("vid", ["E02", "E03", "E06", "E11"])
def test_e_varianty_na_nastoyashchih_faylah_beret_div(vid):
    d = otchet.Dannye(krug.KOREN / "docs" / "plany" / "kontr" / "pravila")
    k, n = d.sdvigi(vid)
    div = pd.read_csv(krug.KOREN / "docs" / "plany" / "kontr" / "pravila" / f"USTOJCHIVOST_{vid}_div_sdvig.csv")
    sd = div[div["bazovoe"] == 0].groupby(["parametr", "znachenie"])["b_vypolneno"].min()
    assert (k, n) == (int(sd.sum()), int(len(sd))) and n > 0
