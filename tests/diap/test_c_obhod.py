"""Ц5а (Д-018, п. 6 и 8; ревизор Ц8к, Ч3 и К3): выходные дни исключены при чтении; пять путей обхода ворот — каждый теперь отказ;
`sha_koda` покрывает все файлы счёта. Синтетические файлы в tmp_path; настоящих файлов данных тест не читает (в обходах настоящие
пути подменены на «чтение — ошибка»: отказ обязан прийти раньше любого чтения)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_dannye as C  # noqa: E402
import test_c_dannye as T  # noqa: E402

TS = pd.Timestamp


def _bary_nedeli():
    """Пятница 05.03.2021 (H 110, L 90, C 100), суббота 06.03 (тонкая сессия: 99,5…100,5), понедельник 08.03 — длинная таблица одной бумаги."""
    def stroka(t, o, h, lo, c):
        return {"ticker": "AAA", "vremya": TS(t), "open": o, "high": h, "low": lo, "close": c, "volume": 5}
    return pd.DataFrame([stroka("2021-03-05 10:00", 100.0, 105.0, 95.0, 102.0), stroka("2021-03-05 11:00", 102.0, 110.0, 90.0, 100.0),
                         stroka("2021-03-06 10:00", 100.0, 100.5, 99.5, 100.2), stroka("2021-03-06 11:00", 100.2, 100.4, 99.6, 100.0),
                         stroka("2021-03-08 10:00", 100.0, 101.0, 99.0, 100.0)])


# ---------------------------------------------------------------- п. 1: выходные

def test_vyhodnye_otbrasyvayutsya_urovni_ponedelnika_po_pyatnice():
    """Суббота с тонкой сессией не бар: уровни понедельника — по пятнице (P 100, R1 110, S1 90, R2 120, S2 80), субботы нет в `rynok`."""
    st = pd.Series(0.07, index=pd.date_range("2021-02-01", "2021-03-30"))
    r = C.sobrat_rynok(_bary_nedeli(), pd.Series([1.0], index=pd.DatetimeIndex(["2021-03-01"])), st, "H1", "razrabotka", TS("2021-03-08"))
    x = r["bary"]["AAA"]
    assert TS("2021-03-06") not in set(x["den"]) and TS("2021-03-06") not in set(r["dni"]) and len(x) == 3
    pn = x[x["den"] == TS("2021-03-08")].iloc[0]
    assert (pn["P"], pn["R1"], pn["S1"], pn["R2"], pn["S2"]) == pytest.approx((100.0, 110.0, 90.0, 120.0, 80.0))


def test_vyhodnye_ne_chitayutsya_iz_faylov(tmp_path):
    """`chitat_bary` (H1, M10) и `chitat_imoex`: суббота и воскресенье из файлов не попадают в результат."""
    b = _bary_nedeli()
    b2 = pd.concat([b, b.iloc[:1].assign(vremya=TS("2021-03-07 12:00"))], ignore_index=True)       # воскресенье
    b2.rename(columns={"vremya": "datetime"}).to_parquet(tmp_path / "h1.parquet")
    (tmp_path / "m10").mkdir()
    b2.drop(columns="ticker").rename(columns={"vremya": "timestamp"}).to_parquet(tmp_path / "m10" / "AAA.parquet")
    for tf in ("H1", "M10"):
        x = C.chitat_bary(tf, C.GRANICA_RAZRABOTKI, {"H1": tmp_path / "h1.parquet", "M10": tmp_path / "m10"}, ["AAA"])
        assert len(x) == 3 and set(x["vremya"].dt.dayofweek) <= {0, 1, 2, 3, 4}
    pd.DataFrame({"begin": ["2021-03-05 18:40:00", "2021-03-06 12:00:00", "2021-03-07 12:00:00", "2021-03-08 18:40:00"],
                  "close": [3000.0, 3999.0, 3998.0, 3001.0]}).to_parquet(tmp_path / "im.parquet")
    s = C.chitat_imoex(tmp_path / "im.parquet", C.GRANICA_RAZRABOTKI)
    assert list(s.index) == [TS("2021-03-05"), TS("2021-03-08")] and list(s) == [3000.0, 3001.0]


# ---------------------------------------------------------------- п. 2: пять путей обхода ворот

def _fajly_2023(tmp):
    """Часовой файл и IMOEX марта 2023 года (позже границы разработки, раньше 03.02.2026)."""
    t = pd.date_range("2023-03-01 10:00", periods=9, freq="h")
    pd.DataFrame({"ticker": "AAA", "datetime": t, "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 10.0}).to_parquet(tmp / "h1.parquet")
    pd.DataFrame({"begin": t.strftime("%Y-%m-%d %H:%M:%S"), "close": 3000.0}).to_parquet(tmp / "im.parquet")
    return {"H1": tmp / "h1.parquet", "imoex": tmp / "im.parquet"}


def _zapret_chteniya(monkeypatch):
    """Любое чтение parquet и хэширование файла — ошибка: отказ ворот обязан прийти раньше чтения."""
    def net(*a, **k):
        raise AssertionError("файл прочитан до отказа ворот")
    for obj, imya in ((C.pq, "read_table"), (C.pq, "ParquetFile"), (C, "_sha_fajla")):
        monkeypatch.setattr(obj, imya, net)


def test_obhod_1_chitat_bary_vne_vorot_i_za_granicej(tmp_path):
    """Путь 1: `chitat_bary` с `konec` = 03.02.2026 без ворот — отказ; `konec` позже 03.02.2026 — отказ и внутри ворот."""
    puti = _fajly_2023(tmp_path)
    with pytest.raises(C.OtkazVorot):
        C.chitat_bary("H1", C.KONEC, puti, ["AAA"])
    with pytest.raises(C.Otkaz):
        C.chitat_bary("H1", TS("2026-06-01"), puti, ["AAA"])
    with C.vorota("S5", "aaa", put_zamka=T._zamok(tmp_path / "z.csv", [("S5", "aaa")]), put_vorot=T._zamok(tmp_path / "v.csv")):
        assert len(C.chitat_bary("H1", C.KONEC, puti, ["AAA"])) == 9
        with pytest.raises(C.Otkaz):
            C.chitat_bary("H1", TS("2026-06-01"), puti, ["AAA"])


def test_obhod_2_chitat_imoex_vne_vorot_i_za_granicej(tmp_path):
    """Путь 2: то же для `chitat_imoex` (файл IMOEX длиннее границы — до 27.02.2026)."""
    puti = _fajly_2023(tmp_path)
    with pytest.raises(C.OtkazVorot):
        C.chitat_imoex(puti["imoex"], C.KONEC)
    with pytest.raises(C.Otkaz):
        C.chitat_imoex(puti["imoex"], TS("2026-02-27"))
    with C.vorota("S5", "aaa", put_zamka=T._zamok(tmp_path / "z.csv", [("S5", "aaa")]), put_vorot=T._zamok(tmp_path / "v.csv")):
        assert len(C.chitat_imoex(puti["imoex"], C.KONEC)) == 1
        with pytest.raises(C.Otkaz):
            C.chitat_imoex(puti["imoex"], TS("2026-02-27"))


def test_obhod_3_sobrat_rynok_proverka_vne_vorot(tmp_path):
    """Путь 3: `sobrat_rynok(rezhim="proverka")` без ворот — отказ; внутри ворот собирает."""
    b, im = T._dlinnaya(T.TK, T.DNI_V[:3]), T._imoex_ryad(T.DNI_V[:3])
    st = pd.Series(0.07, index=pd.date_range("2026-01-01", "2026-02-03"))
    with pytest.raises(C.OtkazVorot):
        C.sobrat_rynok(b, im, st, "H1", "proverka", C.KONEC)
    with C.vorota("S5", "aaa", put_zamka=T._zamok(tmp_path / "z.csv", [("S5", "aaa")]), put_vorot=T._zamok(tmp_path / "v.csv")):
        assert C.sobrat_rynok(b, im, st, "H1", "proverka", C.KONEC)["rezhim"] == "proverka"


def test_obhod_4_chuzhoj_zamok_pri_nastoyashchih_putyah(tmp_path, monkeypatch):
    """Путь 4: ворота со своим файлом замка и настоящие пути данных (без подмены) — отказ до чтения любого файла; настоящий замок
    `F_ZAMOK` открывает настоящие пути (положительный случай на подмене `F_ZAMOK`)."""
    zam, vor = T._zamok(tmp_path / "z.csv", [("S5", "aaa")]), T._zamok(tmp_path / "v.csv")
    _zapret_chteniya(monkeypatch)
    with C.vorota("S5", "aaa", put_zamka=zam, put_vorot=vor):
        with pytest.raises(C.OtkazVorot):
            C.zagruzit("proverka", "H1", kesh=False)
        with pytest.raises(C.OtkazVorot):
            C.zagruzit("proverka", "H1", kesh=False, puti={"H1": C.PUTI["H1"]})
        with pytest.raises(C.OtkazVorot):
            C.chitat_bary("H1", C.KONEC, C.PUTI, ["SBER"])
        with pytest.raises(C.OtkazVorot):
            C.chitat_imoex(C.PUTI["imoex"], C.KONEC)
        with pytest.raises(C.OtkazVorot):
            C.stavka("proverka", "dissertacii")  # настоящий ряд печати 2022–2025
    monkeypatch.setattr(C, "F_ZAMOK", zam)
    with C.vorota("S5", "aaa", put_zamka=zam, put_vorot=vor):
        assert C._vorota_otkryty(True) is True
    with pytest.raises(C.OtkazVorot):
        C._vorota_otkryty(True)


def test_obhod_5_sost_vruchnuyu(tmp_path, monkeypatch):
    """Путь 5: `_SOST["otkryto"] = 1` и поддельная запись об открытых воротах — отказ: запись сверяется со строкой замка в файле,
    а настоящие данные требуют настоящего замка."""
    puti = T._sozdat(tmp_path / "d")
    monkeypatch.setitem(C._SOST, "vorota", [])
    monkeypatch.setitem(C._SOST, "otkryto", 1)
    with pytest.raises(C.OtkazVorot):
        T._zagr(puti, "proverka")
    pusto = T._zamok(tmp_path / "pusto.csv")
    C._SOST["vorota"].append({"strategiya": "S5", "hash": "aaa", "zamok": pusto})          # строки в файле замка нет
    with pytest.raises(C.OtkazVorot):
        T._zagr(puti, "proverka")
    C._SOST["vorota"][:] = [{"strategiya": "S5", "hash": "aaa", "zamok": T._zamok(tmp_path / "svoj.csv", [("S5", "aaa")])}]
    _zapret_chteniya(monkeypatch)
    with pytest.raises(C.OtkazVorot):                                                      # своя строка замка, но настоящие пути
        C.zagruzit("proverka", "H1", kesh=False, bumagi=T.TK)


# ---------------------------------------------------------------- sha_koda

def test_sha_koda_pokryvaet_vse_fajly_scheta(tmp_path, monkeypatch):
    """Контракт ст. 6 (Ц5а): 13 обязательных файлов (`c.py`, `c_*.py` Ц1–Ц3) и любой другой `c_*.py` рядом меняют хэш; чужие имена — нет."""
    assert len(C.FAJLY_SCHETA) == 13 and {"c", "c_vorota", "c_progon", "c_reestr", "c_otchet"} <= set(C.FAJLY_SCHETA)
    monkeypatch.setattr(C, "__file__", str(tmp_path / "c_dannye.py"))
    for im in C.FAJLY_SCHETA:
        (tmp_path / (im + ".py")).write_text("x = 0\n", encoding="utf-8")
    h0 = C.sha_koda()
    (tmp_path / "check_l1.py").write_text("y = 1\n", encoding="utf-8")                     # не `c_*.py` — не входит
    assert C.sha_koda() == h0
    for im in ("c_vorota", "c_progon", "c_reestr", "c_otchet", "c"):
        (tmp_path / (im + ".py")).write_text("x = 1\n", encoding="utf-8")
        assert C.sha_koda() != h0, im
        (tmp_path / (im + ".py")).write_text("x = 0\n", encoding="utf-8")
        assert C.sha_koda() == h0
    (tmp_path / "c_novyj.py").write_text("z = 1\n", encoding="utf-8")                      # новый файл счёта (например `c_dvojniki.py`)
    assert C.sha_koda() != h0
    (tmp_path / "c_vorota.py").unlink()
    with pytest.raises(C.Otkaz):
        C.sha_koda()


# ---------------------------------------------------------------- Ц7а, К1: пути обхода 6 и 7 после первого открытия

def _otkrytaya_para():
    """Пара из НАСТОЯЩЕГО `cel/vorota.csv` (замок и результат записаны — пара уже открыта; файлы читаются, данных проверки здесь нет)."""
    import csv
    with open(C.F_VOROTA, encoding="utf-8", newline="") as f:
        stroki = list(csv.DictReader(f))
    assert stroki, "в настоящем vorota.csv нет открытий — тест путей 6 и 7 нечем проверять"
    return stroki[0]["strategiya"], stroki[0]["hash"]


def _nastoyashchie_v_tmp(tmp_path, monkeypatch, zamok, vorota=(), ustoj=()):
    """Подмена НАСТОЯЩИХ файлов проекта (`F_ZAMOK`, `F_VOROTA`, `F_USTOJ`) на tmp: пути по умолчанию у `vorota()` — они."""
    zam, vor = T._zamok(tmp_path / "zamok.csv", zamok), T._zamok(tmp_path / "vorota.csv", vorota)
    ust = T._zamok(tmp_path / "ustoj.csv", ustoj)
    for imya, put in (("F_ZAMOK", zam), ("F_VOROTA", vor), ("F_USTOJ", ust)):
        monkeypatch.setattr(C, imya, put)
    return zam, vor, ust


def test_obhod_6_podmena_put_vorot_pri_nastoyashchem_zamke(tmp_path, monkeypatch):
    """Путь 6 (ревизор Ц9к, К1): `vorota(пара, put_vorot=<несуществующий или пустой файл>)` при настоящем замке с уже открытой парой — отказ;
    чтение не начато, записи об открытых воротах не осталось."""
    s, h = _otkrytaya_para()
    _zapret_chteniya(monkeypatch)
    pusto = T._zamok(tmp_path / "pusto.csv")
    for put in (tmp_path / "net_takogo.csv", pusto):
        with pytest.raises(C.OtkazVorot, match="уже открывалась"):
            with C.vorota(s, h, put_vorot=put):
                raise AssertionError("ворота открылись при уже записанном результате")
        assert C._SOST["vorota"] == []
    with pytest.raises(C.OtkazVorot):
        C.zagruzit("proverka", "H1", kesh=False)


def test_obhod_6_rezultat_v_ustoj_prosmotrah_tozhe_zakryvaet_paru(tmp_path, monkeypatch):
    """Сосед с результатом в `ustoj_prosmotry.csv` — открыт; пара с замком и без результата — открывается (ход `--vorota`)."""
    _nastoyashchie_v_tmp(tmp_path, monkeypatch, zamok=[("S5", "a1"), ("S5", "b2"), ("S6", "c3")], vorota=[("S6", "c3")], ustoj=[("S5", "b2")])
    for s, h in (("S6", "c3"), ("S5", "b2")):
        with pytest.raises(C.OtkazVorot, match="уже открывалась"):
            with C.vorota(s, h):
                raise AssertionError("ворота открылись")
    with C.vorota("S5", "a1", put_vorot=tmp_path / "svoj_rezultat.csv"):
        assert C._vorota_otkryty(True) is True


def test_obhod_7_sost_s_nastoyashchim_zamkom_i_otkrytoj_paroj(tmp_path, monkeypatch):
    """Путь 7: в `_SOST["vorota"]` вручную добавлена запись уже открытой пары с настоящим `F_ZAMOK` — чтение отказано, файлы не читались."""
    s, h = _otkrytaya_para()
    monkeypatch.setitem(C._SOST, "vorota", [{"strategiya": s, "hash": h, "zamok": C.F_ZAMOK}])
    _zapret_chteniya(monkeypatch)
    with pytest.raises(C.OtkazVorot):
        C._vorota_otkryty(True)
    with pytest.raises(C.OtkazVorot):
        C.zagruzit("proverka", "H1", kesh=False)
    with pytest.raises(C.OtkazVorot):
        C.stavka("proverka", "dissertacii")


def test_obhod_7_rezultat_poyavilsya_vnutri_vorot(tmp_path, monkeypatch):
    """Ворота открыты законно (замок есть, результата нет), затем результат записан (в настоящий `vorota.csv`, `ustoj_prosmotry.csv` или в
    `put_vorot` этих ворот) — дальнейшее чтение отказано; запись в памяти результата не отменяет."""
    zam, vor, ust = _nastoyashchie_v_tmp(tmp_path, monkeypatch, zamok=[("S5", "a1"), ("S5", "b2"), ("S5", "c3")])
    svoj = T._zamok(tmp_path / "svoj.csv")
    with C.vorota("S5", "a1"):
        assert C._vorota_otkryty(True) is True
        vor.write_text(vor.read_text(encoding="utf-8") + "1,t,1,S5,a1\n", encoding="utf-8")
        with pytest.raises(C.OtkazVorot):
            C._vorota_otkryty(True)
    with C.vorota("S5", "b2"):
        ust.write_text(ust.read_text(encoding="utf-8") + "1,t,1,S5,b2\n", encoding="utf-8")
        with pytest.raises(C.OtkazVorot):
            C._vorota_otkryty(True)
    with C.vorota("S5", "c3", put_vorot=svoj):
        svoj.write_text(svoj.read_text(encoding="utf-8") + "1,t,1,S5,c3\n", encoding="utf-8")
        with pytest.raises(C.OtkazVorot):
            C._vorota_otkryty(True)
