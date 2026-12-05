"""M6a, раздел А: замечания аналитика кода круга 2 (`krugi/ch2_kod.md`) — тесты, которые ловят настоящие правки кода (мутации в
копии кода: test_m_mutacii_integr.py). Каждый тест назван номером замечания задания M6a: А1 ключ статистик окон (настоящий класс
Statistiki, в том числе по одной бумаге, как в настоящем прогоне); А3 ключ входов (m_kesh.py, legacy_c22a4b3/, манифест кэша —
текущие файлы); А4 режим в ключе, запись в реестр в режиме валидации, подстановка столбцов 2018–2021 со сверкой ключей;
А5 пул процессов, просадка и год в крайних случаях, столбец отклонений; А6 позиция на последнем баре; А7 строки «до Д-010»."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import l7_ocenka as O  # noqa: E402
import m_klyuchi as KL  # noqa: E402
import m_krug as K  # noqa: E402
import m_krug_tablicy as T  # noqa: E402
import m_otbor as M  # noqa: E402
import m_rezhim as R  # noqa: E402
import m_tablicy2 as T2  # noqa: E402
import m_validaciya as VD  # noqa: E402
import m_vhody as V  # noqa: E402
import m_yadro as YD  # noqa: E402
import test_m_krug2_oblochka as OBL  # noqa: E402
import test_m_krug2_rezhim as RZ  # noqa: E402
import test_m_sintez as S  # noqa: E402

TIKERY = ("AAA", "BBB", "CCC")


@pytest.fixture(autouse=True)
def karta_podmena(monkeypatch):
    monkeypatch.setattr(K, "zagruzit_kartochku", lambda kartochka: OBL.KART)


def kesh3(seed=710):
    return S.kesh_iz_cen({t: S.ceny(seed + i) for i, t in enumerate(TIKERY)})


# --- А1. Ключ статистик окон ------------------------------------------------------------------------------------------------------
def test_m_krug3_a1_statistiki_kluch_razlichaet_komissiyu_i_strategiyu():
    k = kesh3()
    for t in TIKERY:  # S6 — те же ряды с обратным знаком: статистики S5 и S6 различны
        k._poz[("S6", t)] = ((-np.asarray(k.poz("S5", t)[0])).astype(np.int8), k.poz("S5", t)[1])
    k.razmery["S6"], k.strategii = (3, 2, 2), ["S5", "S6"]
    stat = M.Statistiki(emkost=2)
    t = "AAA"

    def pryamo(s, comm):
        return YD.statistiki_okna(np.asarray(k.poz(s, t)[0]), k.lr(t), k.god_id(t), 30, 700, comm)
    a, b, c = (stat.poluchit(k, s, t, 30, 700, comm) for s, comm in (("S5", 0.0005), ("S5", 0.0040), ("S6", 0.0005)))
    assert np.array_equal(a, pryamo("S5", 0.0005)) and np.array_equal(b, pryamo("S5", 0.0040)) and np.array_equal(c, pryamo("S6", 0.0005))
    assert not np.array_equal(a, b) and not np.array_equal(a, c)  # предпосылка: статистики действительно различаются


def test_m_krug3_a1_chasti_po_odnoj_bumage_ravny_otdelnomu_schetu_pri_dvuh_komissiyah(tmp_path):
    """Как в настоящем прогоне: задача по одной бумаге, ёмкость 8, общий Statistiki на варианты группы с разной комиссией."""
    k = kesh3()
    v1, v2 = (M.normirovat({"strategiya": "S5", "ansambl": 1, "komissiya_otbora": c}) for c in (0.0005, 0.0040))
    pk = K.papka_kruga(tmp_path, 1)
    for t in TIKERY:
        K.vypolnit_zadachu(k, pk, "S5", [t], [(M.hash_opisaniya(v), v) for v in (v1, v2)], 8)
    razlichny = False
    for v in (v1, v2):
        itog, _ = K.prochitat_chasti(pk, M.hash_opisaniya(v), TIKERY)
        for t in TIKERY:
            ozh = M.pozicii_strategii(k, "S5", v, M.Statistiki(), tikery=[t])[t]
            assert itog[t][0] == ozh[0] and np.array_equal(itog[t][1], ozh[1]), (v["komissiya_otbora"], t)
    a, b = (K.prochitat_chasti(pk, M.hash_opisaniya(v), TIKERY)[0] for v in (v1, v2))
    razlichny = any(not np.array_equal(a[t][1], b[t][1]) for t in TIKERY)
    assert razlichny, "предпосылка: комиссии отбора дают разные позиции"


# --- А3. Ключ входов: код кэша, исходный код стратегий и сетки, манифест ----------------------------------------------------------
OBYAZATELNYJ_KOD = ("m_otbor.py", "m_yadro.py", "m_chtenie.py", "m_blok.py", "m_obshchij.py", "m_reestr.py", "m_rezhim.py", "m_vhody.py",
                    "m_krug.py", "m_kesh.py", "l7_ocenka.py", "a_obshchee.py", "l2_yadro.py", "l2_vesa.py")


def test_m_krug3_a3_klyuch_pokryvaet_kod_dvizhka_m_kesh_legacy_i_tekushchie_fajly_manifesta():
    vh = V.vhody(M.KESH_PO_UMOLCHANIYU, None)
    for f in OBYAZATELNYJ_KOD:
        assert vh.get(f"kod/{f}", "нет файла") != "нет файла", f
    legacy = sorted(p.name for p in (V.PAPKA_KODA / V.PAPKA_LEGACY).glob("*.py"))
    assert len(legacy) >= 5 and all(vh[f"kod/{V.PAPKA_LEGACY}/{n}"] != "нет файла" for n in legacy)
    kod_manifesta = json.loads((M.KESH_PO_UMOLCHANIYU / "manifest.json").read_text())["sha256_kod"]
    assert kod_manifesta and all(vh[f"kod/kesh/{p}"] != "нет файла" for p in kod_manifesta)
    assert vh["rezhim"] == "test" and "нет файла" not in vh.values()


def _kopiya_koda(tmp_path):
    kod = tmp_path / "kod"
    kod.mkdir()
    shutil.copy(V.PAPKA_KODA / "m_kesh.py", kod / "m_kesh.py")
    shutil.copytree(V.PAPKA_KODA / V.PAPKA_LEGACY, kod / V.PAPKA_LEGACY, ignore=shutil.ignore_patterns("__pycache__"))
    return kod


@pytest.mark.parametrize("fajl,staroe,novoe", [
    ("m_kesh.py", "ex = v41.expand_grid(v41.EXEC_GRID_DAILY)", "ex = v41.expand_grid(v41.EXEC_GRID_DAILY)[::-1]"),
    (f"{V.PAPKA_LEGACY}/strategies_walkforward_v4.py", "    min_hold=[0, 5],\n    cooldown_bars=[0, 10],",
     "    min_hold=[5, 0],\n    cooldown_bars=[0, 10],")])
def test_m_krug3_a3_izmenen_poryadok_setki_klyuch_drugoj(tmp_path, monkeypatch, fajl, staroe, novoe):
    kod = _kopiya_koda(tmp_path)
    monkeypatch.setattr(V, "PAPKA_KODA", kod)
    papka = tmp_path / "kesh"
    papka.mkdir()
    (papka / "manifest.json").write_text("{}")
    do = V.vhody(papka, None)
    tekst = (kod / fajl).read_text(encoding="utf-8")
    assert tekst.count(staroe) == 1, "предпосылка: мутируемое место сетки найдено"
    (kod / fajl).write_text(tekst.replace(staroe, novoe), encoding="utf-8")
    posle = V.vhody(papka, None)
    assert V.klyuch(do) != V.klyuch(posle) and V.izmenilos(do, posle) == [f"kod/{fajl}"]


def test_m_krug3_a3_klyuch_beryot_tekushchie_fajly_manifesta_a_ne_ego_hashi(tmp_path, monkeypatch):
    monkeypatch.setattr(M, "ROOT", tmp_path)
    (tmp_path / "x.py").write_text("a = 1")
    papka = tmp_path / "kesh"
    papka.mkdir()
    (papka / "manifest.json").write_text(json.dumps({"sha256_kod": {"x.py": "хэш на момент сборки кэша"}}))
    do = V.vhody(papka, None)
    (tmp_path / "x.py").write_text("a = 2")  # файл изменён после сборки кэша, манифест тот же
    posle = V.vhody(papka, None)
    assert V.izmenilos(do, posle) == ["kod/kesh/x.py"] and V.klyuch(do) != V.klyuch(posle)


# --- А4. Режим в ключе, запись в реестр в режиме валидации, подстановка столбцов 2018–2021 ----------------------------------------
def test_m_krug3_a4_rezhim_v_klyuche_vhody_bez_rezhima_ravny():
    t, v = V.vhody(M.KESH_PO_UMOLCHANIYU, None, rezhim="test"), V.vhody(M.KESH_PO_UMOLCHANIYU, None, rezhim="validaciya")
    assert V.klyuch(t) != V.klyuch(v) and V.izmenilos(t, v) == ["rezhim"] and V.bez_rezhima(t) == V.bez_rezhima(v)


def test_m_krug3_a4_zapis_v_reestr_v_rezhime_validacii_otkaz_na_urovne_funkcii_zapisi(tmp_path):
    """Режим выводится из кэша: обрезанный по 31.12.2021 — validaciya. Вызов ocenit_i_zapisat без параметра режима отказывает."""
    kesh_v, kesh_t = RZ.kesh_iz(False), RZ.kesh_iz(False, obrezat=False)
    v = M.normirovat({"strategiya": "S5", "ansambl": 5})
    h, put = M.hash_opisaniya(v), tmp_path / "reestr.csv"
    rf, celi = M.stavka_klyuchevaya(), M.prochitat_celi()
    pk = K.papka_kruga(tmp_path / "kesh", 1)
    K.vypolnit_zadachu(kesh_v, pk, "S5", kesh_v.tikery, [(h, v)], 8, "", R.REZHIM_VALIDACIYA)
    with pytest.raises(M.ZapisVRezhimeValidacii):
        K.ocenit_i_zapisat(kesh_v, rf, celi, 1, pk, v, h, put, "k")
    assert not put.exists()
    pk_t = K.papka_kruga(tmp_path / "kesh_test", 1)  # части обычного режима — отдельно от частей режима валидации
    K.vypolnit_zadachu(kesh_t, pk_t, "S5", kesh_t.tikery, [(h, v)], 8, "", None, True)  # обычный режим пишет
    K.ocenit_i_zapisat(kesh_t, rf, celi, 1, pk_t, v, h, put, "k")
    assert len(K.chitat_reestr(put)) == 1


def test_m_krug3_a4_tablica_validacii_stolbec_rezhim_migraciya_sprava(tmp_path):
    put = tmp_path / "m_validaciya.csv"
    put.write_bytes(b"krug,nomer,strategiya,hash,vhodov_vsego,pustoj,klyuch_vhodov\r\n1,1,S5,h1,5,\xd0\xbd\xd0\xb5\xd1\x82,k1\r\n")
    assert VD.migrirovat_tablicu(put) and not VD.migrirovat_tablicu(put)
    # M8a: справа добавлен и sharpe_obratnye_vol (пустой у прежних строк; заполняет пересборка из частей); rezhim — прежнее место
    assert put.read_bytes() == b"krug,nomer,strategiya,hash,vhodov_vsego,pustoj,klyuch_vhodov,rezhim,sharpe_obratnye_vol\r\n1,1,S5,h1,5,\xd0\xbd\xd0\xb5\xd1\x82,k1,validaciya,\r\n"
    assert VD.KOLONKI[-2:] == ["rezhim", "sharpe_obratnye_vol"]
    assert VD.stroka_validacii(1, "01", "S5", "h", {**{k: 0.0 for k in M.POKAZ}, "vhodov_vsego": 1}, "k")["rezhim"] == "validaciya"


def _tablica_s_validaciej(tmp_path, kl_reestra, kl_validacii):
    """(kart, spisok, реестр, папка круга, таблица валидации): один вариант, ключ в реестре и в таблице валидации заданы."""
    v = M.normirovat({"strategiya": "S5", "ansambl": 5})
    tmp_path.mkdir(parents=True, exist_ok=True)
    h, reestr, papka = M.hash_opisaniya(v), tmp_path / "reestr.csv", tmp_path / "kesh"
    M.zapisat_reestr(v, {"S5": [0.1, 0.1, 0.5, 0.5, -3.0, 40.0]}, [0.1] * 6, 0.9, "нет", 1, reestr, kl_reestra)
    K._put_dop(K.papka_kruga(papka, 1), h).write_text(json.dumps({"bumag_bez_pozicij": 0, "vhodov_vsego": 9}))
    val = pd.DataFrame([{"hash": h, **{k: 0.2 for k in M.POKAZ}, "vhodov_vsego": 20, "klyuch_vhodov": kl_validacii}])
    kart = {"varianty": {"01": {"gruppa": "г", "otlichie": "о", "pole": {"ansambl": 5}}}}
    return kart, [("01", "S5", v, h)], reestr, papka / "krug1", val


TEK = {"test": "T0", "validaciya": "V0"}


def test_m_krug3_a4_podstanovka_stolbcov_2018_2021_so_sverkoj_klyucha(tmp_path):
    kart, spisok, reestr, pk, val = _tablica_s_validaciej(tmp_path, "T0", "V0")
    df = T2.tablica_variantov(kart, 1, spisok, reestr, pk, tmp_path / "t", validaciya=val, klyuchi=(TEK, []))
    assert df["sharpe_ew_2018_2021"].iloc[0] == 0.2  # ключи действуют — столбцы подставлены
    for kl_r, kl_v, ozh in (("T0", "STAROJ", "validaciya"), ("STAROJ", "V0", "реестр"), ("", "V0", "пусто")):
        kart, spisok, reestr, pk, val = _tablica_s_validaciej(tmp_path / f"{kl_r}{kl_v}", kl_r, kl_v)
        with pytest.raises(V.OtkazVhodov, match=ozh):
            T2.tablica_variantov(kart, 1, spisok, reestr, pk, tmp_path / "t", validaciya=val, klyuchi=(TEK, []))


def test_m_krug3_a4_staryj_klyuch_podtverzhdyonnyj_pereschyotom_dejstvuet(tmp_path):
    kart, spisok, reestr, pk, val = _tablica_s_validaciej(tmp_path, "T_STAROJ", "V_STAROJ")
    h = spisok[0][3]
    stroka = {"rezhim": "test", "krug": "1", "nomer": "1", "strategiya": "S5", "hash": h, "staryj_klyuch": "T_STAROJ",
              "tekushchij_klyuch": "T0", "maks_raznost": "0.0", "pozicii_sovpali": "да", "data": "x"}
    podtv = [stroka, {**stroka, "rezhim": "validaciya", "staryj_klyuch": "V_STAROJ", "tekushchij_klyuch": "V0"}]
    T2.tablica_variantov(kart, 1, spisok, reestr, pk, tmp_path / "t", validaciya=val, klyuchi=(TEK, podtv))
    for plohoe in ({"pozicii_sovpali": "нет"}, {"maks_raznost": "0.01"}, {"tekushchij_klyuch": "DRUGOJ"}):
        with pytest.raises(V.OtkazVhodov):
            T2.tablica_variantov(kart, 1, spisok, reestr, pk, tmp_path / "t", validaciya=val,
                                 klyuchi=(TEK, [{**stroka, **plohoe}, podtv[1]]))


def test_m_krug3_a4_chast_s_chuzhim_klyuchom_otkaz_ili_yavnyj_pereschet(tmp_path):
    k = kesh3()
    v = M.normirovat({"strategiya": "S5", "ansambl": 5})
    h, pk = M.hash_opisaniya(v), K.papka_kruga(tmp_path, 1)
    K.vypolnit_zadachu(k, pk, "S5", k.tikery, [(h, v)], 8, "KLYUCH_A")
    assert K._gotova(pk, h, k.tikery, "KLYUCH_A", False) is True
    with pytest.raises(V.OtkazVhodov, match="других входах"):
        K._gotova(pk, h, k.tikery, "KLYUCH_B", False)  # часть с чужим ключом без отказа принять нельзя
    assert K._gotova(pk, h, k.tikery, "KLYUCH_B", True) is False  # явный пересчёт — часть считается заново


def test_m_krug3_a4_validaciya_povtornaya_stroka_hasha_beryotsya_posledniaya():
    f = pd.DataFrame([{"hash": "h", **{k: 1.0 for k in M.POKAZ}, "vhodov_vsego": 1, "klyuch_vhodov": "staryj"},
                      {"hash": "h", **{k: 2.0 for k in M.POKAZ}, "vhodov_vsego": 2, "klyuch_vhodov": "novyj"}])
    r = T2.chitat_validaciyu(tablica=f)
    assert len(r) == 1 and r["sharpe_ew_2018_2021"].iloc[0] == 2.0 and r["klyuch_vhodov"].iloc[0] == "novyj"


# --- А5. Пул процессов (2 процесса, синтетика на диске) -----------------------------------------------------------------------------
def zapisat_kesh_na_disk(papka):
    """Синтетический кэш на диске: 3 бумаги, S5 с реальной сеткой по размеру (145152 конфигурации → 12 рядов игрушечной стратегии)."""
    papka.mkdir(parents=True, exist_ok=True)
    nconf = 145152
    for i, t in enumerate(TIKERY):
        c = S.ceny(900 + i)
        np.save(papka / f"ryad_{t}.npy", np.vstack([S.DNI.astype(np.int64).astype(np.float64), c, S.lr_iz_cen(c)]))
        np.save(papka / f"pos_S5_{t}.npy", S.pozicii_igr(c))
        np.save(papka / f"idx_S5_{t}.npy", (np.arange(nconf) % 12).astype(np.int32))
    (papka / "manifest.json").write_text(json.dumps({"max_data": "2026-02-03", "konfiguracij_na_bumagu": {"S5": nconf},
                                                     "ryady": [{"ticker": t} for t in TIKERY]}))


VARIANTY_PULA = ({"strategiya": "S5", "ansambl": 5, "komissiya_otbora": 0.0005},
                 {"strategiya": "S5", "ob_ekt": "obshchie", "ansambl": 5, "komissiya_otbora": 0.0005})


def chasti_progona(tmp_path, imya, rezhim, processy):
    from m_chtenie import Kesh
    papka = tmp_path / "kesh"
    pk = tmp_path / imya
    for p in ("chast", "dop"):
        (pk / p).mkdir(parents=True, exist_ok=True)
    spisok = [(str(i), "S5", M.normirovat(v), M.hash_opisaniya(M.normirovat(v))) for i, v in enumerate(VARIANTY_PULA)]
    zad = K.sostavit_zadachi(papka, pk, spisok, list(TIKERY), "KL", rezhim, False)
    # эталон в одном процессе — кэш режима из m_rezhim напрямую (не через K.kesh_rezhima, которую мутирует рабочий пула)
    kesh = (R.kesh_validacii(papka) if rezhim == "validaciya" else Kesh(papka)) if processy <= 0 else Kesh(papka)
    K.vypolnit_zadachi(zad, kesh, processy, "KL")
    itog = {}
    for _, _, _, h in spisok:
        i, karta = K.prochitat_chasti(pk, h, list(TIKERY))
        itog[h] = ({t: (a, p.tobytes()) for t, (a, p) in i.items()}, karta)
    return itog


@pytest.mark.parametrize("rezhim", ["test", "validaciya"])
def test_m_krug3_a5_pul_processov_daet_te_zhe_chasti_chto_odin_process(tmp_path, rezhim):
    """Пул (2 процесса, spawn): рабочий берёт даты и кэш СВОЕГО режима. Мутации аналитика: рабочий в режиме validaciya берёт даты
    теста; рабочий не обрезает кэш по 31.12.2021 — части отличаются от счёта в одном процессе."""
    zapisat_kesh_na_disk(tmp_path / "kesh")
    odin = chasti_progona(tmp_path, f"odin_{rezhim}", rezhim, 0)
    pul = chasti_progona(tmp_path, f"pul_{rezhim}", rezhim, 2)
    assert list(odin.values()) == list(pul.values())
    if rezhim == "validaciya":
        any_h = next(iter(pul.values()))
        assert all(i0 == 0 + any_h[0][t][0] for t, (i0, _) in any_h[0].items()) and any_h[1][0][2] == "2018-01-01"  # даты режима


# --- А5. Просадка и год в крайних случаях -------------------------------------------------------------------------------------------
def test_m_krug3_a5_nizhnyaya_granica_prosadki_v_kriterii():
    st = np.zeros((4, 8))
    st[:, 2] = 0.01  # сумма
    st[:, 3] = [0.0, 0.0005, 0.002, 0.001]  # просадка
    assert list(YD.ocenki(st, 500, "dohodnost_k_prosadke")[0]) == pytest.approx([10.0, 10.0, 5.0, 10.0])  # пол 1e-3 включительно


def test_m_krug3_a5_god_v_statistikah_schitaetsya_s_60_bar():
    """Год с 59 барами не считается, с 60 — считается; год с нулевой доходностью (позиции нет) считается, но не прибыльный."""
    def stat(dlina_pervogo, pos_vtoroj=1):
        n = dlina_pervogo + 80
        god = np.concatenate([np.full(dlina_pervogo, 30), np.full(80, 31)]).astype(np.int64)
        lr = np.full(n, 0.001)
        pos = np.ones((1, n), dtype=np.int8)
        pos[0, dlina_pervogo:] = pos_vtoroj
        return YD.statistiki_okna(pos, lr, god, 0, n, 0.0)[0]
    assert (stat(59)[6], stat(59)[7]) == (1.0, 1.0)  # короткий год не входит ни в прибыльные, ни в число лет
    assert (stat(60)[6], stat(60)[7]) == (2.0, 2.0)
    assert (stat(60, pos_vtoroj=0)[6], stat(60, pos_vtoroj=0)[7]) == (1.0, 2.0)  # ровно нулевой год — не прибыльный (строго «> 0»)


# --- А5. Столбец отклонений в таблице круга ---------------------------------------------------------------------------------------
def test_m_krug3_a5_tablica_variantov_otkloneniya_ravny_nezavisimomu_raschyotu(tmp_path):
    celi = M.prochitat_celi()["S5"]
    znach = [0.3, 0.4, 0.5, 0.6, -2.5, 45.0]
    otkl = [abs(z - c) / abs(c) for z, c in zip(znach, celi)]
    v = M.normirovat({"strategiya": "S5", "ansambl": 5})
    reestr, papka = tmp_path / "reestr.csv", tmp_path / "kesh"
    M.zapisat_reestr(v, {"S5": znach}, otkl, max(otkl), "нет", 1, reestr, "k")
    h = M.hash_opisaniya(v)
    K._put_dop(K.papka_kruga(papka, 1), h).write_text(json.dumps({"bumag_bez_pozicij": 1, "vhodov_vsego": 7}))
    kart = {"varianty": {"01": {"gruppa": "г", "otlichie": "о", "pole": {"ansambl": 5}}}}
    df = T2.tablica_variantov(kart, 1, [("01", "S5", v, h)], reestr, papka / "krug1", tmp_path / "t")
    for k, o in zip(M.POKAZ, otkl):
        assert df[f"otkl_{k}"].iloc[0] == pytest.approx(round(o, 6), abs=1e-9), k
    assert df["mera_strategii"].iloc[0] == pytest.approx(round(max(otkl), 6), abs=1e-9)
    assert max(df[f"otkl_{k}"].iloc[0] for k in M.POKAZ) == pytest.approx(df["mera_strategii"].iloc[0], abs=1e-6)


# --- А6. Позиция на последнем баре периода ----------------------------------------------------------------------------------------
def test_m_krug3_a6_poziciya_na_poslednem_bare_chislo_bumag():
    k = kesh3()
    d = k.daty("AAA")
    i30 = int(np.searchsorted(d, np.datetime64("2025-12-30"), side="right")) - 1
    assert d[i30] == np.datetime64("2025-12-30") and len(d) > i30 + 5  # в кэше есть бары 2026 года
    i0, n = 100, len(d)

    def ryad(v30, v29, posle):
        p = np.zeros(n - i0, dtype=np.int8)
        p[i30 - i0], p[i30 - 1 - i0], p[i30 + 1 - i0:] = v30, v29, posle
        return (i0, p)
    itog = {"AAA": ryad(1, 0, 0), "BBB": ryad(-1, 0, 0), "CCC": ryad(0, 1, 1)}
    assert T.poziciya_na_poslednem_bare(k, itog) == 2  # короткая позиция считается, бар 2026 и предпоследний бар — нет
    assert T.poziciya_na_poslednem_bare(k, {"AAA": (i30 + 1, np.ones(3, dtype=np.int8))}) == 0  # ряд начинается после периода


def test_m_krug3_a6_stolbec_sprava_prezhnie_znacheniya_te_zhe(tmp_path):
    k = OBL.kesh_dve()
    OBL.progon(tmp_path, 1, kesh=k)
    pk = tmp_path / "kesh" / "krug1"
    kart = OBL.KART
    spisok = K.spisok_variantov(kart)
    bez = T2.tablica_variantov(kart, 1, spisok, tmp_path / "reestr.csv", pk, tmp_path / "tabl")
    s = T2.tablica_variantov(kart, 1, spisok, tmp_path / "reestr.csv", pk, tmp_path / "tabl", kesh=k)
    novye = ["poziciya_na_poslednem_bare", "sharpe_obratnye_vol", "sharpe_obratnye_vol_2018_2021"]  # M8a: два столбца справа
    assert list(s.columns) == list(bez.columns) + novye
    assert s[list(bez.columns)].equals(bez)  # прежние столбцы и значения те же
    assert s["poziciya_na_poslednem_bare"].between(0, 3).all()
    fajl = pd.read_csv(tmp_path / "tabl" / "m_krug1_varianty.csv")
    assert list(fajl.columns)[-3:] == novye  # прогон круга пишет столбцы справа


# --- А7. Строки «до Д-010» воспроизводятся командой ---------------------------------------------------------------------------------
def test_m_krug3_a7_stroki_do_d010_iz_tablic_a_ne_iz_fajla(tmp_path):
    df = pd.DataFrame([{"krug": 1, "nomer": n, "strategiya": s, "mera_strategii": m, "sharpe_ew": sh, "vhodov_vsego": v, "pustoj": "да" if v == 0 else "нет"}
                       for s, n, m, sh, v in (("S5", 5, 0.98, 0.02, 40), ("S5", 6, 1.2, -0.1, 9), ("S6", 8, 1.0, 0.0, 0), ("S6", 9, 1.07, -0.15, 29))])
    p = T.pary_iz_tablic({1: df}, df)
    assert list(p["pravilo"]) == ["до Д-010", "до Д-010", "Д-010", "Д-010"] and list(p["krug"]) == ["1", "все", "1", "все"]
    assert list(p["nomer_S6"]) == [8, 8, 9, 9]  # по прежнему правилу лучший S6 — пустой № 8, по Д-010 — торгующий № 9
    assert list(p["mera"]) == pytest.approx([1.0, 1.0, 1.07, 1.07])
    assert T.luchshij_staroe(df)["S6"]["nomer"] == 8 and T.luchshij_po_strategii(df)["S6"]["nomer"] == 9
