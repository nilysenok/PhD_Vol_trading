"""K67: текст пакета пары целиком на синтетическом каталоге — ширина блоков, числа таблицы = числа csv (и мутант «не тот срез»), доступ только к каталогу, `PROSMOTRY.csv` не меняется,
повтор побайтно, подложенные ошибки."""
import builtins
import hashlib
import io
import os
from pathlib import Path

import pandas as pd
import pytest

import test_kontr_pr_k67_sint as S
from moex_volatility.kontr.pravila import para_paket_tekst as pp, para_paket_tekst_r12 as r12

PRAVILA = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"


def postroit(kat):
    S.katalog(kat)
    return pp.postroit(kat, kat, S.S1, S.S2)


def shirina_bloka(tekst):
    """Наибольшая длина строки внутри блоков кода (``` … ```)."""
    vnutri, m = False, 0
    for s in tekst.splitlines():
        if s.startswith("```"):
            vnutri = not vnutri
        elif vnutri:
            m = max(m, len(s))
    return m


def tablica_s1_sharpe(tekst):
    """Числа строки «Шарп» первой таблицы S1 раздела 1: [цель, разраб., осн., 22-25, статус]."""
    stroki = tekst.split("## 1.")[1].split("## 2.")[0].splitlines()
    i = next(j for j, s in enumerate(stroki) if s.startswith(f"S1 {S.S1}"))
    return stroki[i + 1].split()[-5:]


def podmenit_sharpe_osnovnoj(kat):
    """Разные Шарпы S1 основной строки по срезам: разраб. 1,10; осн. 2,50; 22-25 2,40 (иначе подмена среза незаметна)."""
    p = kat / f"PARA_{S.S1}_{S.S2}_paket_stroki.csv"
    t = pd.read_csv(p)
    for z, v in (("razrabotka", 1.10), ("osnovnoj", 2.50), ("2022_2025", 2.40)):
        t.loc[(t["imya"] == "osnovnaya") & (t["srez"] == z), "S1_sharpe_izbytochnyj"] = v
    t["ne_vypolneny"] = [S.ne_vypolneny(r) for r in t.to_dict("records")]              # текстовый столбец — по новым числам
    t.to_csv(p, index=False)


def proverit_chisla(tekst):
    assert tablica_s1_sharpe(tekst) == ["2.00", "1.10", "2.50", "2.40", "вып."]


def test_shirina_sinteticheskij(tmp_path):
    tekst, _ = postroit(tmp_path)
    assert 0 < shirina_bloka(tekst) <= 60


def test_shirina_nastoyaschij_fajl():
    p = PRAVILA / "PARA_BG11_BI03_paket.md"
    if not p.exists():
        pytest.skip("готового PARA_BG11_BI03_paket.md нет")
    assert 0 < shirina_bloka(p.read_text(encoding="utf-8")) <= 60


def test_shirina_oshibka_na_shirokoj_tablice():
    with pytest.raises(ValueError):
        r12.blok(["x" * 61])


def test_chisla_tablicy_ravny_csv(tmp_path):
    S.katalog(tmp_path)
    podmenit_sharpe_osnovnoj(tmp_path)
    tekst, _ = pp.postroit(tmp_path, tmp_path, S.S1, S.S2)
    proverit_chisla(tekst)
    assert "## 6. Счётчики и поправка" in tekst and "## 5. Сделки" in tekst


def test_mutant_ne_tot_srez_lovitsya(tmp_path, monkeypatch):
    S.katalog(tmp_path)
    podmenit_sharpe_osnovnoj(tmp_path)
    real = r12.strochka
    monkeypatch.setattr(r12, "strochka", lambda df, imya, srez, **kw: real(df, imya, "2022_2025" if srez == "osnovnoj" and imya == "osnovnaya" else srez, **kw))
    tekst, _ = pp.postroit(tmp_path, tmp_path, S.S1, S.S2)
    with pytest.raises(AssertionError):
        proverit_chisla(tekst)


def test_tolko_fajly_kataloga_i_prosmotry_ne_menyayutsya(tmp_path, monkeypatch):
    S.katalog(tmp_path)
    do = {p.name for p in tmp_path.iterdir()}
    hesh = hashlib.sha256((tmp_path / "PROSMOTRY.csv").read_bytes()).hexdigest()
    kasaniya, real_open = [], builtins.open

    def shpion(f, *a, **k):
        kasaniya.append(str(f))
        return real_open(f, *a, **k)
    monkeypatch.setattr(builtins, "open", shpion)
    monkeypatch.setattr(io, "open", shpion)
    pp.postroit(tmp_path, tmp_path, S.S1, S.S2)
    monkeypatch.undo()
    dannye = [p for p in kasaniya if Path(p).suffix in (".csv", ".md", ".json")]
    assert len(dannye) >= 15, "шпион не видит чтений"
    assert all(Path(p).resolve().parent == tmp_path.resolve() for p in dannye), [p for p in dannye if Path(p).resolve().parent != tmp_path.resolve()]
    assert not any("out" in Path(p).parts for p in dannye)
    assert {p.name for p in tmp_path.iterdir()} - do == {f"PARA_{S.S1}_{S.S2}_paket.md", f"PARA_{S.S1}_{S.S2}_paket_schetchiki.csv"}
    assert hashlib.sha256((tmp_path / "PROSMOTRY.csv").read_bytes()).hexdigest() == hesh


def test_povtor_pobajtno(tmp_path):
    postroit(tmp_path)
    a = [(tmp_path / f"PARA_{S.S1}_{S.S2}_paket{x}").read_bytes() for x in (".md", "_schetchiki.csv")]
    pp.postroit(tmp_path, tmp_path, S.S1, S.S2)
    assert a == [(tmp_path / f"PARA_{S.S1}_{S.S2}_paket{x}").read_bytes() for x in (".md", "_schetchiki.csv")]


def test_net_fajla_oshibka_ne_tishina(tmp_path):
    S.katalog(tmp_path)
    os.remove(tmp_path / f"PARA_{S.S1}_{S.S2}_paket_butstrap.csv")
    with pytest.raises(FileNotFoundError):
        pp.postroit(tmp_path, tmp_path, S.S1, S.S2)


def test_dni_ryada_ne_sovpali_s_butstrapom(tmp_path):
    """Ряд пары и бутстрап — об одних и тех же днях; расхождение — ошибка, не молчание."""
    S.katalog(tmp_path)
    p = tmp_path / f"PARA_{S.S1}_{S.S2}_paket_butstrap.csv"
    t = pd.read_csv(p)
    t["dnej"] = t["dnej"] + 1
    t.to_csv(p, index=False)
    with pytest.raises(ValueError):
        pp.postroit(tmp_path, tmp_path, S.S1, S.S2)
