"""K12: замок ворот. Только временные каталоги и поддельный реестр; настоящие файлы ворот и настоящий реестр не читаются."""
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from moex_volatility.kontr.pravila import dannye_tf as T
from moex_volatility.kontr.pravila import sborka_dannyh as S
from test_kontr_pr_dannye_tf import den_osnovnoj, zapisat_istochnik


@pytest.fixture(autouse=True)
def tolko_vremennye_fajly(tmp_path_factory, monkeypatch):
    """Настоящие каталог данных и реестр недоступны: любая попытка прочитать их упадёт."""
    zapret = tmp_path_factory.mktemp("zapret") / "net_takogo"
    monkeypatch.setattr(T, "KATALOG", zapret)
    monkeypatch.setattr(T, "REESTR", zapret / "VOROTA_REESTR.csv")
    monkeypatch.setattr(T, "DOC_PRAVILA", zapret / "doc")
    monkeypatch.delenv(T.TOKEN_ENV, raising=False)


@pytest.fixture(scope="module")
def katalog(tmp_path_factory):
    p = tmp_path_factory.mktemp("vorota_dannye")
    akcii, ind, dnev = zapisat_istochnik(p)
    out = p / "out"
    S.sobrat(out, akcii=akcii, indeks=ind, dnevnoj=dnev, bumagi=["AAA", "BBB"])
    return out


def git(doc, *args):
    subprocess.run(["git", "-C", str(doc), *args], check=True, capture_output=True)


@pytest.fixture
def doc(tmp_path):
    """Каталог документов-правил: git-репозиторий; карточка V1 в git, проверка V1 подтверждена; карточка V3 не добавлена в git."""
    d = tmp_path / "pravila"
    d.mkdir()
    git(d, "init", "-q")
    (d / "KARTOCHKA_1.md").write_text("# Карточка круга 1\nВарианты: V1, V4\n", encoding="utf-8")
    (d / "KARTOCHKA_3.md").write_text("# Карточка круга 3\nВарианты: V3\n", encoding="utf-8")
    git(d, "add", "KARTOCHKA_1.md")                      # KARTOCHKA_3.md в git не добавлен
    (d / "VERIFY_V1.md").write_text("Проверка\n\n**ВЕРДИКТ: подтверждено**\n", encoding="utf-8")
    (d / "VERIFY_V3.md").write_text("ВЕРДИКТ: подтверждено\n", encoding="utf-8")
    (d / "VERIFY_V4.md").write_text("ВЕРДИКТ: не подтверждено\n", encoding="utf-8")
    return d


def vydat(variant, doc, katalog, reestr):
    return T.vydat_token(variant, reestr=reestr, doc=doc, kod="kod-sha", dannye_=T.sha_dannyh(katalog))


def bez_tokena_otkazyvaet(katalog, reestr):
    for tf in T.TF:
        with pytest.raises(PermissionError):
            T.zagruzit(tf, "vorota", katalog=katalog, reestr=reestr)
        with pytest.raises(PermissionError):
            T.zagruzit_indeks(tf, "vorota", katalog=katalog, reestr=reestr)


def test_vorota_bez_tokena_otkaz(katalog, tmp_path):
    bez_tokena_otkazyvaet(katalog, tmp_path / "reestr.csv")


def test_vorota_s_chuzhim_tokenom_otkaz(katalog, tmp_path, monkeypatch):
    monkeypatch.setenv(T.TOKEN_ENV, "0" * 64)
    with pytest.raises(PermissionError):
        T.zagruzit("1h", "vorota", katalog=katalog, reestr=tmp_path / "reestr.csv")


def test_razrabotka_otkryta_bez_tokena(katalog):
    assert list(T.zagruzit("1d", "razrabotka", katalog=katalog)) == ["AAA", "BBB"]


def test_neizvestnaya_chast_i_tf(katalog):
    with pytest.raises(ValueError):
        T.zagruzit("1h", "test", katalog=katalog)
    with pytest.raises(ValueError):
        T.zagruzit("5m", "razrabotka", katalog=katalog)


def test_token_vypushchen_vorota_chitayutsya(katalog, doc, tmp_path, monkeypatch):
    reestr = tmp_path / "reestr.csv"
    tok = vydat("V1", doc, katalog, reestr)
    monkeypatch.setenv(T.TOKEN_ENV, tok)
    d = T.zagruzit("1h", "vorota", katalog=katalog, reestr=reestr)
    assert list(d) == ["AAA", "BBB"]
    assert d["AAA"]["datetime"].max() < pd.Timestamp("2026-02-04")
    assert d["AAA"]["datetime"].max() >= pd.Timestamp("2026-02-03")
    assert T.zagruzit_indeks("4h", "vorota", katalog=katalog, reestr=reestr)["datetime"].max() < pd.Timestamp("2026-02-04")


def test_reestr_pishetsya_do_vydachi(katalog, doc, tmp_path, monkeypatch):
    reestr = tmp_path / "reestr.csv"
    nastoyashchaya = T._token

    def sledim(stroka):
        zapis = reestr.read_text(encoding="utf-8").splitlines()
        assert zapis[0] == "variant,vremya,sha_koda,sha_dannyh" and zapis[-1].startswith("V1,"), "строка реестра должна быть до выдачи"
        return nastoyashchaya(stroka)

    monkeypatch.setattr(T, "_token", sledim)
    vydat("V1", doc, katalog, reestr)
    zapis = reestr.read_text(encoding="utf-8").splitlines()
    assert len(zapis) == 2 and zapis[1].split(",")[0] == "V1" and zapis[1].split(",")[2] == "kod-sha"


def test_sboj_pri_vydache_variant_ne_vozvrashchaetsya(katalog, doc, tmp_path, monkeypatch):
    """Сбой при выдаче (после записи в реестр): вариант уже в реестре, повторно токен не выдаётся.
    Реализация, пишущая реестр после выдачи, оставила бы реестр пустым — тест её ловит."""
    reestr = tmp_path / "reestr.csv"
    nastoyashchaya = T._token
    monkeypatch.setattr(T, "_token", lambda s: (_ for _ in ()).throw(RuntimeError("сбой выдачи")))
    with pytest.raises(RuntimeError):
        vydat("V1", doc, katalog, reestr)
    assert reestr.read_text(encoding="utf-8").splitlines()[1].startswith("V1,")
    monkeypatch.setattr(T, "_token", nastoyashchaya)
    with pytest.raises(PermissionError, match="уже есть в реестре"):
        vydat("V1", doc, katalog, reestr)


def test_povtornaya_vydacha_otkaz(katalog, doc, tmp_path):
    reestr = tmp_path / "reestr.csv"
    vydat("V1", doc, katalog, reestr)
    with pytest.raises(PermissionError, match="уже есть в реестре"):
        vydat("V1", doc, katalog, reestr)
    assert len(reestr.read_text(encoding="utf-8").splitlines()) == 2


def test_otkaz_bez_kartochki_v_git(katalog, doc, tmp_path):
    reestr = tmp_path / "reestr.csv"
    with pytest.raises(PermissionError, match="KARTOCHKA"):
        vydat("V3", doc, katalog, reestr)       # карточка есть на диске, но не в git
    with pytest.raises(PermissionError, match="KARTOCHKA"):
        vydat("V9", doc, katalog, reestr)       # варианта нет ни в одной карточке
    assert not reestr.exists()


def test_otkaz_bez_podtverzhdeniya(katalog, doc, tmp_path):
    reestr = tmp_path / "reestr.csv"
    git(doc, "add", "KARTOCHKA_3.md")
    (doc / "VERIFY_V3.md").unlink()
    with pytest.raises(PermissionError, match="VERIFY_V3"):
        vydat("V3", doc, katalog, reestr)       # файла проверки нет
    with pytest.raises(PermissionError, match="VERIFY_V4"):
        vydat("V4", doc, katalog, reestr)       # вердикт «не подтверждено»
    assert not reestr.exists()


def test_imya_varianta_proverka(katalog, doc, tmp_path):
    for plohoe in ("", "../V1", "V 1", "V1;rm"):
        with pytest.raises(ValueError):
            vydat(plohoe, doc, katalog, tmp_path / "reestr.csv")


def test_token_ne_otkryvaet_pri_drugom_reestre(katalog, doc, tmp_path, monkeypatch):
    tok = vydat("V1", doc, katalog, tmp_path / "reestr.csv")
    monkeypatch.setenv(T.TOKEN_ENV, tok)
    with pytest.raises(PermissionError):         # токен не записан в этом реестре
        T.zagruzit("1h", "vorota", katalog=katalog, reestr=tmp_path / "drugoj.csv")


def test_podmena_fajla_vorot_lovitsya_hashem(katalog, doc, tmp_path, monkeypatch):
    kopiya = tmp_path / "kopiya"
    import shutil
    shutil.copytree(katalog, kopiya)
    reestr = tmp_path / "reestr.csv"
    monkeypatch.setenv(T.TOKEN_ENV, T.vydat_token("V1", reestr=reestr, doc=doc, kod="k", dannye_=T.sha_dannyh(kopiya)))
    f = kopiya / "vorota" / "bars_1h.parquet"
    x = pd.read_parquet(f)
    x.loc[0, "close"] += 1.0
    x.to_parquet(f, index=False)
    with pytest.raises(RuntimeError, match="хэш"):
        T.zagruzit("1h", "vorota", katalog=kopiya, reestr=reestr)


def test_bar_posle_granicy_v_fajle_vorot_lovitsya(katalog, doc, tmp_path, monkeypatch):
    kopiya = tmp_path / "kopiya"
    import shutil
    shutil.copytree(katalog, kopiya)
    (kopiya / "SHA256SUMS.txt").unlink()
    f = kopiya / "vorota" / "bars_10m.parquet"
    x = pd.read_parquet(f)
    plus = x.iloc[:1].assign(datetime=pd.Timestamp("2026-02-04 10:00"))
    pd.concat([x, plus]).to_parquet(f, index=False)
    reestr = tmp_path / "reestr.csv"
    tok = T.vydat_token("V1", reestr=reestr, doc=doc, kod="k", dannye_="d")
    monkeypatch.setenv(T.TOKEN_ENV, tok)
    with pytest.raises(AssertionError):
        T.zagruzit("10m", "vorota", katalog=kopiya, reestr=reestr)


def test_myutant_zamok_bez_proverki_tokena_lovitsya(katalog, tmp_path, monkeypatch):
    """Мутант: замок отключён (`_dostup` ничего не проверяет) — тест «без токена отказ» его ловит."""
    monkeypatch.setattr(T, "_dostup", lambda *a, **k: None)
    with pytest.raises(pytest.fail.Exception):   # внутри проверки pytest.raises: «DID NOT RAISE» (Failed)
        bez_tokena_otkazyvaet(katalog, tmp_path / "reestr.csv")


def test_nastoyashchij_reestr_i_dannye_ne_tronuty():
    """Подмена в фикстуре: настоящие пути в модуле заменены на несуществующие."""
    assert not Path(T.KATALOG).exists() and not Path(T.REESTR).exists()
