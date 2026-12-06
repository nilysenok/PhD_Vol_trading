"""Ц5а (Д-018, п. 2–3): двойники (размер по точной мере на R) и кандидаты (мера, корреляция < 0,9). Подмены модулей с известным ответом;
сквозная проверка на настоящих Ц1 и Ц2 и синтетическом рынке: мера по умноженному ряду = мера движка при `razmer = s`. Только окно R."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c as C  # noqa: E402
import c_dvojniki as DJ  # noqa: E402
import c_progon as PR  # noqa: E402
import c_reestr as RE  # noqa: E402
import test_c_integr as I  # noqa: E402

DNI = pd.bdate_range("2018-01-01", periods=300)


def _dni(net, eksp=1.0, vhody=1):
    n = len(net)
    return pd.DataFrame({"ticker": "A", "den": DNI[:n], "net": net, "eksp": eksp, "vhody": vhody, "oborot": 0.5, "komissiya": 0.01})


# ---------------------------------------------------------------- размер: известный ответ

def test_umnozhit_masshtabiruet_chetyre_stolbca_a_vhody_net():
    d = _dni([0.1, -0.2], eksp=0.8, vhody=3)
    x = DJ.umnozhit(d, 0.25)
    assert x["net"].tolist() == pytest.approx([0.025, -0.05]) and x["eksp"].tolist() == pytest.approx([0.2, 0.2])
    assert x["oborot"].tolist() == pytest.approx([0.125] * 2) and x["komissiya"].tolist() == pytest.approx([0.0025] * 2)
    assert x["vhody"].tolist() == [3, 3] and d["net"].tolist() == [0.1, -0.2]          # входы целые, исходная таблица не тронута


class Lin:
    """Подмена `c_pokazateli`: показатель x = Σnet; мера задаётся функцией от x."""
    def __init__(self, mera):
        self._mera = mera

    @staticmethod
    def pokazateli(dni, stavka, okno, bumagi):
        return {"x": float(dni["net"].sum())}

    def mera(self, strategiya, pok):
        return self._mera(pok["x"])


def _lr(dni, mera):
    return DJ.luchshij_razmer(dni, None, None, None, "S5", Lin(mera))


def test_luchshij_razmer_izvestnyj_otvet():
    s, m = _lr(_dni([1.0]), lambda x: abs(x - 0.37))
    assert s == 0.37 and m == pytest.approx(0.0, abs=1e-12)
    s, _ = _lr(_dni([2.0]), lambda x: abs(x - 0.37))        # 2·0,18 и 2·0,19 равноудалены от 0,37 (до 1e-12) — берётся больший s
    assert s == 0.19


def test_luchshij_razmer_ravenstvo_beret_bolshij_s():
    """Мера плоская при s ≥ 0,5: берётся 1,00, а не 0,50 (мутация «меньший s при равенстве» обязана упасть)."""
    s, m = _lr(_dni([1.0]), lambda x: 0.2 if x >= 0.5 else 0.7 - x)
    assert s == 1.0 and m == 0.2
    s, _ = _lr(_dni([1.0]), lambda x: 0.2 + 1e-13 * x)       # разница меньше 1e-12 — равенство
    assert s == 1.0
    s, _ = _lr(_dni([1.0]), lambda x: 0.2 + 1e-9 * x)        # разница больше 1e-12 — различие: лучшая — наименьшая мера
    assert s == 0.01


def test_luchshij_razmer_nan_propuskaetsya():
    s, _ = _lr(_dni([1.0]), lambda x: math.nan if x < 0.3 else abs(x - 0.5))
    assert s == 0.5
    assert _lr(_dni([1.0]), lambda x: math.nan) is None


# ---------------------------------------------------------------- кандидаты: подмены

SERII = {}


class Dannye:
    OKNA = {"R": (pd.Timestamp("2018-01-01"), pd.Timestamp("2019-12-31"))}

    @staticmethod
    def sha_koda():
        return "sha-1"

    @staticmethod
    def zagruzit(rezhim="razrabotka", tf="H1", kesh=True, puti=None):
        assert rezhim == "razrabotka"
        return {"stavka": None, "bumagi": ["A"], "klyuch": "k"}


class Dvizhok:
    schetchik = []

    @classmethod
    def poschitat(cls, rynok, op, s_poziciyami=False):
        cls.schetchik.append(op["razmer"])
        return {"dni": op["razmer"]}


class Pokaz:
    @staticmethod
    def ryad_portfelya(dni, stavka, okno, bumagi):
        return pd.DataFrame({"r": SERII[dni]})


def mody():
    return {"dannye": Dannye(), "dvizhok": Dvizhok(), "pokaz": Pokaz(), "variant": None}


def _stroka(razmer, mera, sharpe=1.0, s="S5", kart="C7d", sha="sha-1", dop=1, nomer_k=None):
    return {"krug": 7, "kartochka": kart, "nomer_v_kartochke": nomer_k or round(razmer * 100), "strategiya": s, "hash": f"{razmer:.2f}{s}{kart}".ljust(16, "0"),
            "opisanie": json.dumps({"strategiya": s, "razmer": razmer, "tf": "H1"}), "R_sharpe_ew": sharpe, "R_n_dnej": 1000, "R_vhodov": 250, "R_mera": mera,
            "pustoj": 0, "dopushchen": dop, "sha_koda": sha, "klyuch_vhodov": "kl"}


def _ryady():
    """Ряды портфеля: x — база; 0,11 = x + малый шум (корреляция ≈ 1); 0,12 = y независим; 0,13 = y + шум; 0,14 = z независим."""
    rng = np.random.default_rng(5)
    x, y, z = (pd.Series(rng.normal(0, 0.01, 250), index=DNI[:250]) for _ in range(3))
    SERII.clear()
    SERII.update({0.11: x, 0.12: y, 0.13: y + rng.normal(0, 0.0005, 250), 0.14: z, 0.15: x + rng.normal(0, 0.0005, 250), 0.16: z})
    SERII[0.101] = x + rng.normal(0, 0.0005, 250)
    return x, y, z


def _kand(tmp_path, stroki, **kw):
    for r in stroki:
        RE.dopisat(r, tmp_path)
    Dvizhok.schetchik = []
    return DJ.kandidaty(kw.pop("kartochki", ["C7d"]), papka=tmp_path, **kw, **mody())


def _vzyato(res, s="S5"):
    return [z["nomer_v_kartochke"] for z in res["stroki"][s] if z["vzyat"]]


def test_kandidaty_dva_pohozhih_i_nezavisimyj(tmp_path):
    """Три ряда: № 11 и № 15 почти одинаковы (корреляция ≈ 1), № 12 независим: берутся 11 и 12; № 13 коррелирует с уже взятым 12."""
    _ryady()
    res = _kand(tmp_path, [_stroka(0.15, 0.33), _stroka(0.12, 0.40), _stroka(0.11, 0.30), _stroka(0.13, 0.50)])
    assert [z["nomer_v_kartochke"] for z in res["stroki"]["S5"]] == [11, 15, 12, 13]           # порядок — по возрастанию меры
    assert _vzyato(res) == [11, 12]
    z = {z["nomer_v_kartochke"]: z for z in res["stroki"]["S5"]}
    assert z[11]["korr"] is None and z[15]["korr"] > 0.99 and abs(z[12]["korr"]) < 0.3 and z[13]["korr"] > 0.9
    assert "корреляция ≥ 0,9" in res["tekst"] and "взят" in res["tekst"] and "S6: открытых вариантов 0" in res["tekst"]


def test_kandidaty_sravnenie_s_kazhdym_vzyatym_a_ne_tolko_s_poslednim(tmp_path):
    """№ 16 (z) независим от последнего взятого № 12 (y), но коррелирует с первым взятым № 14 (z): не берётся."""
    _ryady()
    res = _kand(tmp_path, [_stroka(0.14, 0.30), _stroka(0.12, 0.35), _stroka(0.16, 0.40)])
    assert _vzyato(res) == [14, 12]


def test_kandidaty_sravnenie_s_otkrytymi(tmp_path):
    """Уже открытый вариант той же стратегии (`vorota.csv`; ряд пересчитывается по описанию реестра) блокирует коррелирующего кандидата."""
    _ryady()
    RE.dopisat(_stroka(0.11, 0.9, kart="C7", nomer_k=1), tmp_path)                                  # строка № 1 — открытый вариант (x)
    (tmp_path / "vorota.csv").write_text("v,nomer_otkrytiya,nomer,strategiya,hash\n1,1,1,S5,x\n", encoding="utf-8")
    res = _kand(tmp_path, [_stroka(0.15, 0.20), _stroka(0.12, 0.30)])
    assert _vzyato(res) == [12] and res["stroki"]["S5"][0]["korr"] > 0.99 and "открытых вариантов 1" in res["tekst"]
    assert res["stroki"]["S6"] == []


def test_kandidaty_porog_rovno_09_ne_beretsya(tmp_path, monkeypatch):
    """Корреляция строго меньше 0,9: ровно 0,9 — не берётся; чуть меньше — берётся."""
    _ryady()
    for k, ozh in ((0.9, [14]), (0.8999999, [14, 12])):
        monkeypatch.setattr(DJ, "korrelyaciya", lambda a, b, k=k: k)
        p = tmp_path / str(k)
        assert _vzyato(_kand(p, [_stroka(0.14, 0.30), _stroka(0.12, 0.35)])) == ozh


def test_kandidaty_limit_poryadok_i_otbor_strok(tmp_path):
    """`maks` ограничивает число взятых (остальные «лимит», ряд не считается); равенство меры — больший Шарп, затем меньший номер; чужие
    карточки, прежний sha_koda, строки без меры не берутся; корреляция между стратегиями не учитывается."""
    _ryady()
    stroki = [_stroka(0.11, 0.30, sharpe=0.5), _stroka(0.12, 0.30, sharpe=0.9), _stroka(0.14, 0.30, sharpe=0.9, nomer_k=5),     # мера равна
              _stroka(0.13, 0.10, kart="C7"), _stroka(0.15, 0.10, sha="sha-0"), _stroka(0.16, math.nan),
              _stroka(0.11, 0.35, s="S6")]
    res = _kand(tmp_path, stroki, maks=2)
    z5 = res["stroki"]["S5"]
    assert [z["nomer_v_kartochke"] for z in z5] == [12, 5, 11]                                      # Шарп 0,9 (меньший номер реестра — у № 12), потом Шарп 0,5
    assert [z["vzyat"] for z in z5] == [True, True, False] and z5[2]["prichina"] == "лимит" and z5[2]["korr"] is None
    assert Dvizhok.schetchik == [0.12, 0.14, 0.11]                                                  # ряды только у рассмотренных: S5 № 11 (лимит) не считался
    assert _vzyato(res, "S6") == [11] and res["stroki"]["S6"][0]["korr"] is None                  # S6: один ряд, S5-взятые не мешают


def test_korrelyaciya_vyravnivanie_i_postoyannyj_ryad():
    a = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0], index=DNI[:5])
    assert DJ.korrelyaciya(a, a * 2 + 1) == pytest.approx(1.0) and DJ.korrelyaciya(a, -a) == pytest.approx(-1.0)
    assert DJ.korrelyaciya(a, pd.Series(0.0, index=DNI[:5])) == 0.0                                # постоянный ряд — не коррелирует
    b = pd.Series([1.0, 2.0, 3.0], index=DNI[:3])                                                   # нет значений на 4–5 день: нули
    assert DJ.korrelyaciya(a, b) == pytest.approx(np.corrcoef([1, 2, 3, 4, 5], [1, 2, 3, 0, 0])[0, 1])


# ---------------------------------------------------------------- двойники: подмены

class DvizhokDvojnikov:
    """Движок-подмена: дневной ряд размера 1 — одна строка с `net` = цель варианта из `opisanie["cel"]`."""
    @staticmethod
    def poschitat(rynok, op, s_poziciyami=False):
        return {"dni": _dni([op["cel"]])}


def _karta_istochnik(kd):
    kd.mkdir(exist_ok=True)
    kart = {"v": 1, "kartochka": "C7", "krug": 7, "dopusk": [["R_vhodov", ">=", 200]],
            "varianty": [{"nomer": 1, "opisanie": {"strategiya": "S5"}}]}
    (kd / "C7_varianty.json").write_text(json.dumps(kart), encoding="utf-8")
    return kd


def _stroka_c7(nomer, cel, dop=1, razmer=1.0, sha="sha-1"):
    r = _stroka(0.5, 0.5, kart="C7", dop=dop, nomer_k=nomer, sha=sha)
    r["opisanie"] = json.dumps({"strategiya": "S5", "razmer": razmer, "cel": cel, "tf": "H1"})
    r["hash"] = f"c7-{nomer}".ljust(16, "0")
    return r


def test_dvojniki_izvestnyj_otvet_nomera_dopusk_i_otbor_strok(tmp_path):
    kd = _karta_istochnik(tmp_path / "kart")
    stroki = [_stroka_c7(3, 1.0), _stroka_c7(7, 2.0), _stroka_c7(8, 1.0, dop=0), _stroka_c7(9, 1.0, razmer=0.5), _stroka_c7(10, 1.0, sha="sha-0")]
    for r in stroki:
        RE.dopisat(r, tmp_path / "cel")
    m = mody()
    m["dvizhok"] = DvizhokDvojnikov()
    m["pokaz"] = Lin(lambda x: abs(x - 0.37))
    res = DJ.dvojniki("C7", "C7d", papka=tmp_path / "cel", papka_kart=kd, **m)
    k = json.loads((kd / "C7d_varianty.json").read_text(encoding="utf-8"))
    assert k == res["kartochka"] and k["kartochka"] == "C7d" and k["krug"] == 7 and k["dopusk"] == [["R_vhodov", ">=", 200]] and "luchshij" not in k
    assert [(v["nomer"], v["opisanie"]["razmer"]) for v in k["varianty"]] == [(1003, 0.37), (1007, 0.19)]   # № 7: 2·0,18 и 2·0,19 равны — больший
    assert all(v["opisanie"]["cel"] in (1.0, 2.0) for v in k["varianty"]) and "0,37" in res["tekst"] and "0,19" in res["tekst"]
    with pytest.raises(ValueError, match="уже есть"):                                                 # карточку не перезаписывает
        DJ.dvojniki("C7", "C7d", papka=tmp_path / "cel", papka_kart=kd, **m)
    with pytest.raises(ValueError, match="иначе"):
        DJ.dvojniki("C7", "C7", papka=tmp_path / "cel", papka_kart=kd, **m)
    with pytest.raises(ValueError, match="нет допущенных"):
        DJ.dvojniki("C7", "C7x", papka=tmp_path / "pusto", papka_kart=kd, **m)


# ---------------------------------------------------------------- сквозной на настоящих модулях

@pytest.fixture(scope="module")
def mir(tmp_path_factory):
    k = tmp_path_factory.mktemp("dvojniki")
    mp = pytest.MonkeyPatch()
    for imya in ("c_signaly", "c_ispolnenie", "c_variant"):          # как в test_c_integr: соседний тест мог оставить подмены в sys.modules
        mp.delitem(sys.modules, imya, raising=False)
    puti = I.sintez_puti(k / "dannye")
    kd = k / "kart"
    kd.mkdir()
    kart = {"v": 1, "kartochka": "C7", "krug": 7, "dopusk": [["R_vhodov", ">", 0]], "varianty": [{"nomer": i + 1, "opisanie": o} for i, o in enumerate(I.OPISANIYA)]}
    (kd / "C7_varianty.json").write_text(json.dumps(kart), encoding="utf-8")
    yield {"puti": puti, "kd": kd, "cel": k / "cel"}
    mp.undo()


def test_skvoznoj_dvojniki_mera_po_ryadu_ravna_mere_dvizhka(mir):
    """Мера на умноженном ряду равна мере движка при `razmer = s` (до 1e-9); выбранный s не хуже соседей по сетке; карточка — через `--run`."""
    import c_dannye as D
    import c_dvizhok as DV
    import c_pokazateli as PK
    kw = {"puti": mir["puti"], "papka_kart": mir["kd"]}
    assert C.main(["--run", "C7", "--processov", "1"], papka=mir["cel"], **kw) == 0
    res = DJ.dvojniki("C7", "C7d", papka=mir["cel"], papka_kart=mir["kd"], puti=mir["puti"])
    k = res["kartochka"]
    dopushcheny = [r for r in RE.chitat(mir["cel"]) if r["dopushchen"] == "1"]
    assert len(k["varianty"]) == len(dopushcheny) >= 1
    rynok = D.zagruzit("razrabotka", "H1", kesh=False, puti=mir["puti"])
    for v in k["varianty"]:
        op, s = v["opisanie"], v["opisanie"]["razmer"]
        assert v["nomer"] > 1000 and 0.01 <= s <= 1.0 and round(s, 2) == s
        mera = lambda razmer: PR.schitat({**op, "razmer": razmer}, rynok, DV, PK, D.OKNA)["R_mera"]   # noqa: E731
        ms = mera(s)
        for sosed in (round(s - 0.01, 2), round(s + 0.01, 2)):
            if 0.01 <= sosed <= 1.0:
                assert mera(sosed) >= ms - 1e-9, (v["nomer"], s, sosed)
        n = v["nomer"] - 1000
        z = next(x for x in res["tekst"].splitlines() if x.split()[:1] == [str(n)])
        assert f"{100 * ms:.1f}".replace(".", ",") in z                                              # в таблице — мера движка при s


# ---------------------------------------------------------------- Ц7а: К4 (пул по хэшам карточки), D2, --dopusk

def _stroka_h(razmer, mera, kart, s="S5", sha="sha-1", **op_dop):
    """Строка реестра с настоящим хэшем описания (как у строк, записанных `--run`)."""
    import c_variant as VA
    r = _stroka(razmer, mera, kart=kart, s=s, sha=sha)
    op = {"strategiya": s, "tf": "H1", "razmer": razmer, **op_dop}
    r["opisanie"] = json.dumps(op)
    r["hash"] = VA.hash_opisaniya(VA.normalizovat(op))
    return r


def _karta(kd, imya, stroki):
    """`<imya>_varianty.json` с вариантами — описаниями данных строк."""
    kd.mkdir(exist_ok=True)
    k = {"v": 1, "kartochka": imya, "krug": 8, "dopusk": DJ.DOPUSK_DVOJNIKA,
         "varianty": [{"nomer": 1000 + i, "opisanie": json.loads(r["opisanie"])} for i, r in enumerate(stroki, 1)]}
    (kd / f"{imya}_varianty.json").write_text(json.dumps(k), encoding="utf-8")


def _hashi(res, s="S5"):
    return sorted(z["hash"] for z in res["stroki"][s])


def test_kandidaty_pul_po_hasham_kartochki_a_ne_po_polyu_kartochka(tmp_path):
    """Двойник записан в реестре под другой карточкой (хэш уже был) — он в пуле; строка с `kartochka` = карточке, но хэшем вне карточки, и строка
    прежнего `sha_koda` — нет (ревизор Ц9к, К4)."""
    _ryady()
    kd, cel = tmp_path / "kart", tmp_path / "cel"
    a, b, c, d = _stroka_h(0.11, 0.30, "C7r"), _stroka_h(0.12, 0.31, "C7d"), _stroka_h(0.14, 0.32, "C8d"), _stroka_h(0.16, 0.33, "C7d", sha="sha-0")
    _karta(kd, "C7d", [a, d])
    _karta(kd, "C8d", [c])
    for r in (a, b, c, d):
        RE.dopisat(r, cel)
    res = DJ.kandidaty(["C7d", "C8d"], papka=cel, papka_kart=kd, **mody())
    assert _hashi(res) == sorted([a["hash"], c["hash"]]) and b["hash"] not in _hashi(res)
    res2 = DJ.kandidaty(["C7d"], papka=cel, papka_kart=kd, **mody())                                # одна карточка — только её хэши
    assert _hashi(res2) == [a["hash"]]


def test_kandidaty_pul_odna_stroka_na_hash(tmp_path):
    """Хэш записан дважды (прогон C7r и C7d): в пуле одна строка — последняя; хэш не считается дважды и не блокирует сам себя корреляцией 1."""
    _ryady()
    kd, cel = tmp_path / "kart", tmp_path / "cel"
    a1, a2 = _stroka_h(0.11, 0.30, "C7r"), _stroka_h(0.11, 0.30, "C7d")
    _karta(kd, "C7d", [a2])
    RE.dopisat(a1, cel)
    RE.dopisat(a2, cel)
    res = DJ.kandidaty(["C7d"], papka=cel, papka_kart=kd, **mody())
    assert len(res["stroki"]["S5"]) == 1 and res["stroki"]["S5"][0]["nomer"] == 2 and res["stroki"]["S5"][0]["vzyat"]


def test_kandidaty_chuzhaya_strategiya_otkrytyh_ne_blokiruet(tmp_path):
    """D2 (ревизор Ц9к): открытый вариант S6, почти равный по ряду кандидату S5, корреляцию S5 не портит; открытый S5 — портит."""
    _ryady()
    RE.dopisat(_stroka(0.11, 0.9, s="S6", kart="C7", nomer_k=1), tmp_path)                           # строка № 1 — открытый S6 (ряд x)
    (tmp_path / "vorota.csv").write_text("v,nomer_otkrytiya,nomer,strategiya,hash\n1,1,1,S6,x\n", encoding="utf-8")
    res = _kand(tmp_path, [_stroka(0.15, 0.20)])                                                     # S5, ряд ≈ x
    z = res["stroki"]["S5"][0]
    assert z["vzyat"] and z["korr"] is None and "S5: открытых вариантов 0" in res["tekst"] and "S6: открытых вариантов 1" in res["tekst"]
    RE.dopisat(_stroka(0.11, 0.9, s="S5", kart="C7", nomer_k=2), tmp_path)                           # теперь открыт и S5 со своим рядом x
    (tmp_path / "vorota.csv").write_text("v,nomer_otkrytiya,nomer,strategiya,hash\n1,1,1,S6,x\n2,2,3,S5,y\n", encoding="utf-8")
    Dvizhok.schetchik = []
    z2 = DJ.kandidaty(["C7d"], papka=tmp_path, **mody())["stroki"]["S5"][0]
    assert not z2["vzyat"] and z2["korr"] > 0.99


def _dopusk_csv(put, stroki, kolonki="hash_originala,strategiya,dopushchen_d9"):
    put.write_text(kolonki + "\n" + "".join(",".join(map(str, s)) + "\n" for s in stroki), encoding="utf-8")
    return put


def _original(**op_dop):
    import c_variant as VA
    return VA.hash_opisaniya(VA.normalizovat({"strategiya": "S5", "tf": "H1", **op_dop}))


def _tri_dvojnika(tmp_path):
    _ryady()
    kd, cel = tmp_path / "kart", tmp_path / "cel"
    t = [_stroka_h(0.11, 0.30, "C7d", top_n=1), _stroka_h(0.12, 0.31, "C7d", top_n=2), _stroka_h(0.14, 0.32, "C7d", top_n=3)]
    _karta(kd, "C7d", t)
    for r in t:
        RE.dopisat(r, cel)
    return kd, cel, t


def test_kandidaty_dopusk_po_originalu_dvojnika(tmp_path):
    """Двойник в пуле, только если хэш его оригинала (описание без `razmer`) есть в файле с `dopushchen_d9 = 1`: 1 — берётся, 0 и нет в файле — нет."""
    kd, cel, t = _tri_dvojnika(tmp_path)
    f = _dopusk_csv(tmp_path / "d9.csv", [(_original(top_n=1), "S5", 1), (_original(top_n=2), "S5", 0), (_original(top_n=9), "S5", 1)])
    assert _hashi(DJ.kandidaty(["C7d"], papka=cel, papka_kart=kd, **mody())) == sorted(r["hash"] for r in t)       # без опции — все три
    res = DJ.kandidaty(["C7d"], papka=cel, papka_kart=kd, dopusk=f, **mody())
    assert _hashi(res) == [t[0]["hash"]] and "Допуск D9 по оригиналу" in res["tekst"] and "вне допуска: S5 2, S6 0" in res["tekst"]
    f1 = _dopusk_csv(tmp_path / "d9_s6.csv", [(_original(top_n=1), "S6", 1)])                                      # допуск другой стратегии не в счёт
    assert _hashi(DJ.kandidaty(["C7d"], papka=cel, papka_kart=kd, dopusk=f1, **mody())) == []


def test_kandidaty_dopusk_zadan_a_fajla_net_otkaz(tmp_path, capsys):
    kd, cel, _ = _tri_dvojnika(tmp_path)
    net = tmp_path / "net_takogo.csv"
    with pytest.raises(DJ.DopuskOtkaz, match="не найден"):
        DJ.kandidaty(["C7d"], papka=cel, papka_kart=kd, dopusk=net, **mody())
    plohoj = _dopusk_csv(tmp_path / "plohoj.csv", [(1, 2)], kolonki="a,b")
    with pytest.raises(DJ.DopuskOtkaz, match="нет столбцов"):
        DJ.kandidaty(["C7d"], papka=cel, papka_kart=kd, dopusk=plohoj, **mody())
    assert C.main(["--kandidaty", "C7d", "--dopusk", str(net)], papka=cel, papka_kart=kd, **mody()) == 2
    assert "отказ:" in capsys.readouterr().err
    horoshij = _dopusk_csv(tmp_path / "d9.csv", [(_original(top_n=2), "S5", 1)])
    assert C.main(["--kandidaty", "C7d", "--dopusk", str(horoshij)], papka=cel, papka_kart=kd, **mody()) == 0
    assert "Допуск D9 по оригиналу" in capsys.readouterr().out
