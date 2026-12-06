"""G7: сценарий ворот отказывает без токена, без карточки, без проверки, при повторе; открытие записывается в реестр ДО чтения данных.
Всё — на синтетике во временном каталоге (поддельные «ворота», поддельный реестр, временный git); настоящие файлы ворот и реестр не читаются."""
import json
import os
import subprocess

import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import dannye_tf, vorota

BAZA = {"vhod": {"okno": 20, "porog": 1.5}, "vyhod": {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 10, "stop_atr": 1.5, "cel_atr": 3.0}}
VID = "vv1"
POLYA_REESTRA = ["variant", "vremya", "sha_koda", "sha_dannyh"]
KOD, DANNYE = "ab" * 32, "cd" * 32                                          # K19: хэши кода и данных в окружении теста (hex, как в настоящем замке)


def sobytiya_sint(start="2015-01-05", n=3000, s="2022-01-10", dlina=800, shag=25, summa=3.0):
    """K19: синтетическая таблица выплат {тикер: [(последний день с дивидендом, сумма)]} вместо `dividendy.csv`; цены S ≈ 100–116, сумма ≈ 3 %."""
    daty = pd.bdate_range(start, periods=n)
    i0 = int(np.searchsorted(daty, pd.Timestamp(s)))
    return {t: [(np.datetime64(daty[i], "D"), summa) for i in range(i0, i0 + dlina, shag)] for t in S.BUMAGI}


def napisat_verify(doc, vid, kart, kod=KOD, dannye=DANNYE, verdikt="ВЕРДИКТ: подтверждено"):
    """K19: `VERIFY_<id>.md` с тремя строками хэшей, равными текущим (код и данные — как в источнике теста, карточка — хэш её файла)."""
    (doc / f"VERIFY_{vid}.md").write_text(
        f"Проверка\nsha_koda: {kod}\nsha_dannyh: {dannye}\nsha_varianta_json: {dannye_tf.hash_fajla(kart)}\n{verdikt}\n", encoding="utf-8")


def _parquet(katalog):
    (katalog / "vorota").mkdir(parents=True, exist_ok=True)
    b = S.bary_1d(3000, 5, start="2015-01-05")
    fr = []
    for t, df in b.items():
        d = df[df["datetime"] <= pd.Timestamp("2026-02-03")].assign(ticker=t)
        fr.append(d)
    pd.concat(fr, ignore_index=True).to_parquet(katalog / "vorota" / "bars_1d.parquet")
    i = S.indeks_1d(3000, start="2015-01-05")
    i = i[i["datetime"] <= pd.Timestamp("2026-02-03")].assign(ticker="IMOEX")
    i.to_parquet(katalog / "vorota" / "indeks_1d.parquet")


@pytest.fixture
def sreda(tmp_path):
    doc, kat, var = tmp_path / "doc", tmp_path / "kat", tmp_path / "var"
    for d in (doc, kat, var):
        d.mkdir()
    _parquet(kat)
    subprocess.run(["git", "init", "-q"], cwd=doc, check=True)
    (doc / "KARTOCHKA_9.md").write_text(f"Карточка круга 9\nВарианты: {VID}\n", encoding="utf-8")
    subprocess.run(["git", "add", "KARTOCHKA_9.md"], cwd=doc, check=True)
    (var / f"{VID}.json").write_text(json.dumps({"id": VID, "S1": BAZA, "S2": BAZA}), encoding="utf-8")
    napisat_verify(doc, VID, var / f"{VID}.json")
    reestr = tmp_path / "VOROTA_REESTR.csv"
    ist = vorota.realnyj_istochnik(katalog=kat, reestr=reestr, doc=doc, kod=KOD, dannye_=DANNYE)
    return dict(doc=doc, kat=kat, var=var, reestr=reestr, ist=ist, out=tmp_path / "out", sob=sobytiya_sint())


def _zapusk(s, vid=VID, **kw):
    return vorota.zapusk(vid, s["out"], istochnik=s["ist"], varianty_dir=s["var"], stavka_fn=S.stavka_const, sobytiya_tablica=s["sob"], **kw)


def _strok_reestra(s):
    return len(pd.read_csv(s["reestr"])) if s["reestr"].exists() else 0


def test_bez_tokena_vorota_ne_chitayutsya(sreda):
    os.environ.pop(dannye_tf.TOKEN_ENV, None)
    with pytest.raises(PermissionError):
        dannye_tf.zagruzit("1d", "vorota", katalog=sreda["kat"], reestr=sreda["reestr"])
    os.environ[dannye_tf.TOKEN_ENV] = "podelnyj-token"
    try:
        with pytest.raises(PermissionError):
            dannye_tf.zagruzit_indeks("1d", "vorota", katalog=sreda["kat"], reestr=sreda["reestr"])
    finally:
        os.environ.pop(dannye_tf.TOKEN_ENV, None)


def test_otkaz_bez_kartochki_varianta(sreda):
    with pytest.raises(vorota.Otkaz, match="нет карточки"):
        _zapusk(sreda, vid="net_takogo")
    assert _strok_reestra(sreda) == 0 and not sreda["out"].exists()


def test_otkaz_kartochka_ne_v_git(sreda):
    subprocess.run(["git", "rm", "-q", "--cached", "KARTOCHKA_9.md"], cwd=sreda["doc"], check=True)
    with pytest.raises(PermissionError, match="KARTOCHKA"):
        _zapusk(sreda)
    assert _strok_reestra(sreda) == 0


def test_otkaz_bez_proverki_i_s_otricatelnym_verdiktom(sreda):
    v = sreda["doc"] / f"VERIFY_{VID}.md"
    v.write_text("ВЕРДИКТ: не подтверждено\n", encoding="utf-8")
    with pytest.raises(PermissionError, match="VERIFY"):
        _zapusk(sreda)
    v.unlink()
    with pytest.raises(PermissionError, match="VERIFY"):
        _zapusk(sreda)
    assert _strok_reestra(sreda) == 0


def test_uspeshnoe_otkrytie_pishet_reestr_i_tablicy_i_ne_ostavlyaet_token(sreda):
    os.environ.pop(dannye_tf.TOKEN_ENV, None)
    rez = _zapusk(sreda)
    assert os.environ.get(dannye_tf.TOKEN_ENV) is None                      # токен снят после прогона
    rs = pd.read_csv(sreda["reestr"])
    assert list(rs.columns) == POLYA_REESTRA and list(rs["variant"]) == [VID] and rs["sha_koda"][0] == KOD and rs["sha_dannyh"][0] == DANNYE
    t = pd.read_csv(sreda["out"] / f"VOROTA_{VID}.csv")                     # K20: строка = срез × исполнение (три среза)
    assert list(t["srez"]) == ["osnovnoj"] * 2 + ["2022_2025"] * 2 + ["2026_01_02"] * 2
    assert list(t["ispolnenie"]) == ["zakrytie_t", "otkrytie_t1"] * 3
    assert (t[t["srez"] == "osnovnoj"]["period_pokazatelej"] == "03.01.2022-03.02.2026").all()
    g = pd.read_csv(sreda["out"] / f"VOROTA_{VID}_gody.csv")
    assert set(g["god"]) == {2022, 2023, 2024, 2025, 2026}                  # 2026 — январь–3 февраля
    tk = pd.read_csv(sreda["out"] / f"VOROTA_{VID}_tikery.csv")
    assert len(tk) == 2 * 2 * 17 * 2 and set(tk["srez"]) == {"osnovnoj", "2022_2025"}      # K20: по бумагам — два среза
    ty = pd.read_csv(sreda["out"] / f"VOROTA_{VID}_tikery_gody.csv")
    assert set(ty["god"]) == {2022, 2023, 2024, 2025, 2026} and len(ty) == 2 * 2 * 17 * 5
    assert {p.name for p in sreda["out"].iterdir()} >= {f"VOROTA_{VID}{x}.csv" for x in ("", "_bezdiv", "_momenty", "_div_sverka")}   # K19: оба определения
    assert set(rez) == {0, 1} and rez[0].S1.port.index.min() >= pd.Timestamp("2022-01-03") and rez[0].S1.port.index.max() <= pd.Timestamp("2026-02-03")


def test_povtornoe_otkrytie_otkazyvaet_i_ne_perezapisyvaet(sreda):
    _zapusk(sreda)
    fajl = sreda["out"] / f"VOROTA_{VID}.csv"
    do = fajl.read_bytes()
    with pytest.raises(PermissionError, match="уже есть в реестре"):
        _zapusk(sreda)
    assert _strok_reestra(sreda) == 1 and fajl.read_bytes() == do


def test_stroka_reestra_pishetsya_do_chteniya_dannyh(sreda):
    (sreda["kat"] / "vorota" / "bars_1d.parquet").unlink()                  # данных нет: чтение упадёт, но открытие уже записано
    with pytest.raises(Exception) as e:
        _zapusk(sreda)
    assert not isinstance(e.value, PermissionError)
    assert _strok_reestra(sreda) == 1
    with pytest.raises(PermissionError, match="уже есть в реестре"):
        _zapusk(sreda)                                                      # открытие считано: повторить нельзя


def test_vybor_2026_po_dannym_do_konca_2025_okno_otbora():
    """Окно отбора года 2026 заканчивается 31.12.2025 (ни одного дня 2026)."""
    from moex_volatility.kontr.pravila import otbor_bumag
    assert otbor_bumag.okno(2026, 2)[1] == pd.Timestamp("2025-12-31")


def test_cli_otkaz_kod_2_bez_kartochki(tmp_path, capsys):
    assert vorota.main(["--variant", "net_takogo_varianta_zzz", "--out", str(tmp_path / "o")]) == 2
    assert "ОТКАЗ" in capsys.readouterr().err and not (tmp_path / "o").exists()
