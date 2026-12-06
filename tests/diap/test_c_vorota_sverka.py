"""Ц7а, К2 (ревизор Ц9к): `c.py --check` сверяет результаты открытий — с последним коммитом (строки не исчезают и не меняются), пересчётом
показателей из `vorota/<№>/dni.parquet`, печатью sha256 файлов папки. Каждый тест портит ОДНО и проверяет, что красит именно сверка, а не
соседние проверки (`sverit_vorota` и прочие остаются чистыми). Подмены модулей — `test_c_progon`, git — словарь «файл → текст коммита»."""
import csv
import shutil
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c as C  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_vorota as VO  # noqa: E402
import c_vorota_sverka as SV  # noqa: E402
import test_c_progon as P  # noqa: E402
import test_c_vorota as TV  # noqa: E402


def dva_otkrytiya(tmp_path):
    """Два открытия (S5 № 1, S6 № 3) на подменах; печать файлов пишет сама `otkryt`."""
    m = TV.gotov(tmp_path)
    VO.otkryt(1, papka=tmp_path, **m)
    TV.propusk(tmp_path, nomer=3)
    VO.otkryt(3, papka=tmp_path, **m)


def snimok(papka):
    """«Последний коммит»: текст файлов проверки как сейчас."""
    return {n: (Path(papka) / n).read_text(encoding="utf-8") for n in SV.FAJLY_GIT if (Path(papka) / n).exists()}


def proverka(tmp_path, monkeypatch, snim=None):
    """(код, вывод) `c.check`; корень проекта — tmp, чтобы сверка с git работала; `snim` None — файла в коммите нет (сверка пропущена)."""
    monkeypatch.setattr(RE, "ROOT", tmp_path)
    kod, vyv = C.check(tmp_path, tmp_path / "net", git_show=lambda otn: (snim or {}).get(otn), **P.mody())
    return kod, "\n".join(vyv)


def pravit_vorota(papka, nomer_otk, kolonka, novoe):
    rows = RE.chitat_csv(VO.put_vorot(papka))
    for r in rows:
        if r["nomer_otkrytiya"] == str(nomer_otk):
            r[kolonka] = novoe
    with open(VO.put_vorot(papka), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, VO.KOLONKI, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def bez_strok(put, nachalo):
    """Файл без строк, начинающихся с `nachalo` (заголовок остаётся)."""
    Path(put).write_text("".join(s for s in Path(put).read_text(encoding="utf-8").splitlines(True) if not s.startswith(nachalo)), encoding="utf-8")


# ---------- чистый случай ----------

def test_chistoe_sostoyanie_kod_0_i_pechat_pisetsya_otkrytiem(tmp_path, monkeypatch):
    dva_otkrytiya(tmp_path)
    pech = RE.chitat_csv(SV.put_pechati(tmp_path))
    assert [(r["nomer_otkrytiya"], r["fajl"]) for r in pech] == [(n, f) for n in ("1", "2") for f in ("dni.parquet", "opisanie.json", "pozicii.parquet", "sdelki.csv")]
    assert all(r["sha256"] == SV._sha(tmp_path / "vorota" / r["nomer_otkrytiya"] / r["fajl"]) and len(r["sha256"]) == 64 for r in pech)
    kod, vyv = proverka(tmp_path, monkeypatch, snimok(tmp_path))
    assert kod == 0 and "открытия и последний коммит: vorota.csv: 3 строк коммита — начало текущих (новых 0)" in vyv
    assert "пересчитано 2" in vyv and "открытия, печать файлов: цела" in vyv and "ворота: согласованы" in vyv.splitlines()[-1]


# ---------- (а) git: строки не исчезают и не меняются ----------

def test_udalenie_otkrytiya_celikom_lovit_tolko_git(tmp_path, monkeypatch):
    """Удалены строка `vorota.csv`, замка, пропуска, печати и папка открытия № 2 — все остальные проверки молчат, `--check` даёт код 1 по git."""
    dva_otkrytiya(tmp_path)
    snim = snimok(tmp_path)
    for im, nach in (("vorota.csv", "1,2,"), ("vorota_zamok.csv", "1,"), ("propuska.csv", "1,")):
        stroki = Path(tmp_path / im).read_text(encoding="utf-8").splitlines(True)
        Path(tmp_path / im).write_text("".join(stroki[:-1]), encoding="utf-8")                  # последняя строка — открытие № 2
    bez_strok(SV.put_pechati(tmp_path), "2,")
    shutil.rmtree(tmp_path / "vorota" / "2")
    assert VO.sverit_vorota(tmp_path) == [] and SV.sverit_pechat(tmp_path) == [] and SV.sverit_peresch(tmp_path, dannye=P.Dannye(), pokaz=P.Pokaz()) == []
    kod, vyv = proverka(tmp_path, monkeypatch, snim)
    assert kod == 1 and "открытия и последний коммит: НЕ СОВПАДАЕТ" in vyv and "строки исчезли" in vyv
    kod0, _ = proverka(tmp_path, monkeypatch, None)                                              # без коммита для сверки (нет в HEAD) красного нет
    assert kod0 == 0


def test_pravka_stroki_zamka_i_propuska_lovit_git(tmp_path, monkeypatch):
    dva_otkrytiya(tmp_path)
    snim = snimok(tmp_path)
    for im, staroe, novoe in (("vorota_zamok.csv", ",S5,", ",S6,"), ("propuska.csv", "proveryayushchiy", "kto-to")):
        stroki = (tmp_path / im).read_text(encoding="utf-8").splitlines(True)
        stroki[1] = stroki[1].replace(staroe, novoe)                                            # первая строка данных — открытие № 1
        (tmp_path / im).write_text("".join(stroki), encoding="utf-8")
    monkeypatch.setattr(RE, "ROOT", tmp_path)
    plohie, _ = SV.sverit_s_git(tmp_path, lambda otn: snim.get(otn))
    assert len(plohie) == 2 and all("изменена после коммита" in p for p in plohie)


def test_novye_stroki_posle_kommita_ne_krasyat(tmp_path, monkeypatch):
    """Дописанное после коммита (новое открытие) — не расхождение: прежние строки остаются началом текущих."""
    m = TV.gotov(tmp_path)
    VO.otkryt(1, papka=tmp_path, **m)
    snim = snimok(tmp_path)
    TV.propusk(tmp_path, nomer=3)
    VO.otkryt(3, papka=tmp_path, **m)
    kod, vyv = proverka(tmp_path, monkeypatch, snim)
    assert kod == 0 and "новых" in vyv


# ---------- (б) пересчёт из dni.parquet ----------

@pytest.mark.parametrize("kolonka, novoe", [("V_sharpe_ew", "1.330000"), ("V_mera", "0.100000"), ("V25_dohodnost_pct", "9.000000"), ("V26_n_dnej", "99"),
                                            ("V_kurtosis", "7.000000")])
def test_ispravlennoe_chislo_lovit_tolko_pereschet(tmp_path, monkeypatch, kolonka, novoe):
    dva_otkrytiya(tmp_path)
    pravit_vorota(tmp_path, 1, kolonka, novoe)
    assert VO.sverit_vorota(tmp_path) == [] and SV.sverit_pechat(tmp_path) == []
    kod, vyv = proverka(tmp_path, monkeypatch, None)
    assert kod == 1 and "открытия, пересчёт из dni.parquet: НЕ СОВПАДАЕТ" in vyv and f"открытие 1: {kolonka}" in vyv


def test_pereschet_dopusk_1e6_granica(tmp_path):
    dva_otkrytiya(tmp_path)
    ok = float(RE.chitat_csv(VO.put_vorot(tmp_path))[0]["V_sharpe_ew"])
    args = {"dannye": P.Dannye(), "pokaz": P.Pokaz()}
    pravit_vorota(tmp_path, 1, "V_sharpe_ew", f"{ok + 5e-7:.7f}")                       # в пределах 1e-6 — равно
    assert SV.sverit_peresch(tmp_path, **args) == []
    pravit_vorota(tmp_path, 1, "V_sharpe_ew", f"{ok + 3e-6:.7f}")                       # за пределом — расхождение
    assert any("V_sharpe_ew" in p for p in SV.sverit_peresch(tmp_path, **args))


# ---------- (в) печать файлов ----------

def test_podmenennyj_dni_parquet_lovit_tolko_pechat(tmp_path, monkeypatch):
    """В `dni.parquet` дописана строка вне окон V (показатели те же): пересчёт молчит, печать sha256 — красная."""
    dva_otkrytiya(tmp_path)
    put = tmp_path / "vorota" / "2" / "dni.parquet"
    dni = pd.read_parquet(put)
    pd.concat([dni, dni.iloc[:1].assign(den=pd.Timestamp("2021-06-01"))], ignore_index=True).to_parquet(put, index=False)
    assert SV.sverit_peresch(tmp_path, dannye=P.Dannye(), pokaz=P.Pokaz()) == [] and VO.sverit_vorota(tmp_path) == []
    kod, vyv = proverka(tmp_path, monkeypatch, None)
    assert kod == 1 and "открытия, печать файлов: НЕ СОВПАДАЕТ" in vyv and "открытие 2: файл dni.parquet изменён после печати" in vyv


def test_lishnij_i_udalennyj_fajl_papki_lovit_pechat(tmp_path):
    dva_otkrytiya(tmp_path)
    (tmp_path / "vorota" / "1" / "lishnij.txt").write_text("x", encoding="utf-8")
    (tmp_path / "vorota" / "1" / "sdelki.csv").unlink()
    p = SV.sverit_pechat(tmp_path)
    assert any("lishnij.txt добавлен" in x for x in p) and any("sdelki.csv удалён" in x for x in p)


def test_pechat_bez_otkrytiya_i_otkrytie_bez_pechati(tmp_path):
    dva_otkrytiya(tmp_path)
    bez_strok(SV.put_pechati(tmp_path), "1,")
    assert any("открытие 1: печати файлов нет" in x for x in SV.sverit_pechat(tmp_path))
    bez_strok(VO.put_vorot(tmp_path), "1,2,")
    assert any("печать открытия 2 есть, а открытия" in x for x in SV.sverit_pechat(tmp_path))


def test_komanda_pechat_vorot_odin_raz(tmp_path, capsys):
    """Печать для уже сделанных открытий — командой, один раз: пишет только отсутствующие, повтор отказан (код 2), файл не меняется."""
    dva_otkrytiya(tmp_path)
    pech = SV.put_pechati(tmp_path)
    polnaya = pech.read_text(encoding="utf-8")
    pech.unlink()
    assert C.main(["--pechat-vorot"], papka=tmp_path) == 0 and "1, 2" in capsys.readouterr().out
    assert pech.read_text(encoding="utf-8") == polnaya
    assert C.main(["--pechat-vorot"], papka=tmp_path) == 2 and "печать уже записана" in capsys.readouterr().err
    assert pech.read_text(encoding="utf-8") == polnaya
    bez_strok(pech, "2,")                                                                       # у № 1 печать есть и не трогается, у № 2 — дописывается
    do = pech.read_text(encoding="utf-8")
    assert SV.pechat_vorot(tmp_path) == ["2"] and pech.read_text(encoding="utf-8").startswith(do) and pech.read_text(encoding="utf-8") == polnaya
    with pytest.raises(SV.PechatUzheEst):
        SV.zapisat_pechat(tmp_path, 1)


def test_check_krasnyj_do_pechati_dlya_staryh_otkrytij(tmp_path, monkeypatch):
    """Открытия без печати (сделаны до Ц7а) — красный `--check` до команды `--pechat-vorot`; после неё — зелёный."""
    dva_otkrytiya(tmp_path)
    SV.put_pechati(tmp_path).unlink()
    kod, vyv = proverka(tmp_path, monkeypatch, None)
    assert kod == 1 and "печати файлов нет" in vyv
    assert C.main(["--pechat-vorot"], papka=tmp_path) == 0
    assert proverka(tmp_path, monkeypatch, None)[0] == 0
