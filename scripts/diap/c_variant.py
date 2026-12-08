"""Ц2а: описание варианта (контракт C_KONTRAKT.md, раздел 2.2): умолчания, проверка, канонический хэш.

normalizovat(opisanie) -> dict канонического вида; hash_opisaniya(opisanie) -> 16 знаков sha256.
Неизвестное или чужое поле и значение вне списка — OtkazVarianta. Нормализация идемпотентна.
"""
from __future__ import annotations

import hashlib
import json
import math
import re

UROVNI = ("S2", "S1", "P", "R1", "R2")
VOLNYE = ("S5", "S6")
OBSHCHIE = {
    "v": 1, "tf": "H1", "rezhim": "otskok", "storony": "obe", "perenos": False,
    "okno_vhoda": ["10:00", "17:00"], "vremya_vyhoda": "18:00", "vyhod_uroven": True,
    "maks_barov": None, "stop_atr": None, "cel_atr": None, "filtr_obem": None,
    "filtr_rynok": None, "filtr_trend": None, "rynok_sma": 200, "trend_sma": 200,
    "top_n": None, "ves": "1/17", "dopusk_bumagi": None, "vybor": None,
    "derzhat_dnej": None, "filtr_shirina": None, "razmer": 1.0,  # раздел 8 контракта (Ц4)
    "vtoroe": None,  # Ц5б: второе правило внутри варианта; None в канон не пишется (хэши прежних вариантов не меняются)
    "vhod_s": None,  # Ц7б: «ЧЧ:ММ» — отложенный вход (раздел 3.1 c9_razbor_S6.md); None в канон не пишется (хэши прежних не меняются)
    "vyhod_okno": None, "stop_pct": None, "predel_nochi": None, "sila_po": "otkl", "filtr_obem_vremya": None,  # Ц11в: ДОП3, раздел 2
}
NOVYE_POLYA = ("vyhod_okno", "stop_pct", "predel_nochi", "sila_po", "filtr_obem_vremya", "urovni_vid", "urovni_period")
# None и умолчание в канон не пишутся (vybor — разбирается отдельно; хэши прежних описаний не меняются)
NE_V_KANON_PO_UMOLCHANIYU = ("vybor", "vtoroe", "vhod_s") + NOVYE_POLYA
UROVNI7 = ("S3", "S2", "S1", "P", "R1", "R2", "R3")  # ДОП3, раздел 2; UROVNI (5 столбцов `rynok`) не менять — его читает ядро
# Ц13в, ДОП4 разделы 1 и 12: не в OBSHCHIE и не в NOVYE_POLYA (их перечисляют прежние тесты); None в канон не пишется
POLYA_C11 = ("propusk_indeks", "propusk_pered_pereryvom", "predel_ubytka_dnya_pct")
# Ц17б, ДОП5 раздел 1: не в OBSHCHIE, NOVYE_POLYA, POLYA_C11 (их перечисляют прежние тесты); None в канон не пишется
POLYA_C12 = ("otbor_bumag", "ves_atr", "tf_sobytij", "chast_vyhod")
# Ц18б, ДОП6 раздел 1: не в OBSHCHIE, NOVYE_POLYA, POLYA_C11, POLYA_C12; None в канон не пишется; проверка — c_portfel
POLYA_C13 = ("portfel",)
# Ц32а, ДОП7: выход по первому растущему бару; не в прежних перечнях; None в канон не пишется
POLYA_C23 = ("vyhod_rost",)
# Ц43а, ДОП8: ряд сигнала «цена / индекс остальных бумаг»; не в прежних перечнях; None в канон не пишется
POLYA_C43 = ("ryad_signala",)
# Ц65а, ДОП9: закрепление плюса утром; не в прежних перечнях; None в канон не пишется
POLYA_C65 = ("vyhod_plyus",)
OTBOR_SHAGI =("mesyac", "kvartal", "polgoda")
UMOLCHANIE_NOVYH = {"sila_po": "otkl", "urovni_vid": "klass", "urovni_period": "den"}
TOLKO_S5 = {"urovni": ["S1", "R1"], "podtverzhdenie": True, "urovni_vid": "klass", "urovni_period": "den"}
TOLKO_S6 = {"vwap": "den", "otkl_atr": 1.0}
# поля, которые нельзя менять заменой кандидата `vybor`
NELZYA_V_ZAMENE = {"v", "strategiya", "tf", "top_n", "ves", "razmer", "dopusk_bumagi", "vybor", "vtoroe", "vhod_s",
                   "vyhod_okno", "stop_pct", "predel_nochi", "sila_po", *POLYA_C11, *POLYA_C12, *POLYA_C43, *POLYA_C65}
VYBOR_KLYUCHI = {"kandidaty", "po", "okno_dnej", "shag", "kriterij"}
# поля, которых нет внутри `vtoroe.opisanie` (раздел 4 отчёта c8_analiz_S6.md): стратегия и tf — базы, остальное — общее
NELZYA_VO_VTOROM = ("strategiya", "tf", "ves", "dopusk_bumagi", "vybor", "razmer", "vtoroe", "vhod_s",
                    "stop_pct", "predel_nochi", "sila_po", "predel_ubytka_dnya_pct", *POLYA_C12, *POLYA_C23, *POLYA_C43, *POLYA_C65)  # `top_n` во втором правиле допустим (умолчание 7, раздел 9 ДОП3)
VTOROE_KLYUCHI = {"opisanie", "ves_pervogo"}
_VREMYA = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


class OtkazVarianta(ValueError):
    """Описание варианта не по контракту."""


def _chislo(x, imya):
    if isinstance(x, bool) or not hasattr(x, "__float__") or isinstance(x, (str, bytes)):
        raise OtkazVarianta(f"{imya}: нужно число, получено {x!r}")
    y = float(x)
    if not math.isfinite(y):
        raise OtkazVarianta(f"{imya}: число не конечное")
    return y


def _celoe(x, imya, nizhe, vyshe=None):
    y = _chislo(x, imya)
    if y != int(y) or y < nizhe or (vyshe is not None and y > vyshe):
        raise OtkazVarianta(f"{imya}: целое в [{nizhe}, {vyshe}], получено {x!r}")
    return int(y)


def _polozh(x, imya):
    y = _chislo(x, imya)
    if y <= 0:
        raise OtkazVarianta(f"{imya}: нужно число > 0, получено {x!r}")
    return y


def _iz_spiska(x, imya, dopustimye):
    if isinstance(x, bool) or x not in dopustimye:
        raise OtkazVarianta(f"{imya}: {x!r} вне списка {list(dopustimye)}")
    return x


def _bool(x, imya):
    if not isinstance(x, bool):
        raise OtkazVarianta(f"{imya}: нужно true/false, получено {x!r}")
    return x


def minuty(tekst, imya="время"):
    """'ЧЧ:ММ' -> минуты от полуночи."""
    m = _VREMYA.match(tekst) if isinstance(tekst, str) else None
    if m is None:
        raise OtkazVarianta(f"{imya}: нужно 'ЧЧ:ММ', получено {tekst!r}")
    return int(m.group(1)) * 60 + int(m.group(2))


def _okno_vhoda(x):
    if not isinstance(x, (list, tuple)) or len(x) != 2:
        raise OtkazVarianta(f"okno_vhoda: нужна пара 'ЧЧ:ММ', получено {x!r}")
    if minuty(x[0], "okno_vhoda") >= minuty(x[1], "okno_vhoda"):
        raise OtkazVarianta(f"okno_vhoda: начало должно быть раньше конца: {x!r}")
    return [x[0], x[1]]


def _urovni(x):
    if not isinstance(x, (list, tuple)) or not x or len(set(x)) != len(x) or any(
            (not isinstance(u, str)) or u not in UROVNI7 for u in x):
        raise OtkazVarianta(f"urovni: непустое подмножество {list(UROVNI7)} без повторов, получено {x!r}")
    return [u for u in UROVNI7 if u in x]


def _polozh_do(x, imya, verh):
    y = _polozh(x, imya)
    if y > verh:
        raise OtkazVarianta(f"{imya}: число в (0, {verh:g}], получено {x!r}")
    return y


def _obem_vremya(x):
    if x is None:
        return None
    if not isinstance(x, dict) or set(x) != {"k", "dnej"}:
        raise OtkazVarianta(f"filtr_obem_vremya: словарь k, dnej; получено {x!r}")
    return {"k": _polozh(x["k"], "filtr_obem_vremya.k"), "dnej": _celoe(x["dnej"], "filtr_obem_vremya.dnej", 5, 60)}


def _propusk_indeks(x):
    """ДОП4, раздел 12, п. 1: {"porog_pct": m} и/или {"rost_pct": M}, числа в [−20, 20]; при обоих m < M."""
    if not isinstance(x, dict) or not x or set(x) - {"porog_pct", "rost_pct"}:
        raise OtkazVarianta(f"propusk_indeks: словарь с ключами porog_pct и/или rost_pct, получено {x!r}")
    y = {}
    for k in ("porog_pct", "rost_pct"):
        if k in x:
            y[k] = _chislo(x[k], f"propusk_indeks.{k}")
            if not -20.0 <= y[k] <= 20.0:
                raise OtkazVarianta(f"propusk_indeks.{k}: число в [-20, 20], получено {x[k]!r}")
    if len(y) == 2 and not y["porog_pct"] < y["rost_pct"]:
        raise OtkazVarianta(f"propusk_indeks: porog_pct должен быть меньше rost_pct, получено {x!r}")
    return y


def _vyhod_okno(x, opisanie, kanon):
    """ДОП3, раздел 2: выход по средней цене окна [a, b); условия на `perenos`, `derzhat_dnej`, явное `vremya_vyhoda` = a."""
    if not isinstance(x, (list, tuple)) or len(x) != 2:
        raise OtkazVarianta(f"vyhod_okno: нужна пара 'ЧЧ:ММ', получено {x!r}")
    a, b, bar = minuty(x[0], "vyhod_okno"), minuty(x[1], "vyhod_okno"), 60 if kanon["tf"] == "H1" else 10
    if not kanon["perenos"] or kanon["derzhat_dnej"] is None:
        raise OtkazVarianta("vyhod_okno возможно только при perenos=true и заданном derzhat_dnej")
    if opisanie.get("vremya_vyhoda") is None or minuty(opisanie["vremya_vyhoda"]) != a:
        raise OtkazVarianta("vyhod_okno: vremya_vyhoda должно быть задано явно и равно началу окна")
    if a % bar or b % bar or b <= a or (b - a) // bar not in range(2, 7):
        raise OtkazVarianta(f"vyhod_okno: границы кратны бару ({bar} мин), баров в окне 2…6, получено {x!r}")
    if minuty(kanon["okno_vhoda"][0]) + bar < b:
        raise OtkazVarianta("vyhod_okno: okno_vhoda[0] + бар должно быть не раньше конца окна")
    return [x[0], x[1]]


def _dopusk(x):
    if x is None:
        return None
    if not isinstance(x, dict) or set(x) != {"okno_dnej", "porog"}:
        raise OtkazVarianta(f"dopusk_bumagi: словарь okno_dnej, porog; получено {x!r}")
    return {"okno_dnej": _celoe(x["okno_dnej"], "dopusk_bumagi.okno_dnej", 20),
            "porog": _chislo(x["porog"], "dopusk_bumagi.porog")}


def _razmer(x, imya):
    y = _chislo(x, imya)
    if not 0 < y <= 1:
        raise OtkazVarianta(f"{imya}: число в (0, 1], получено {x!r}")
    return y


def _slovar(x, imya, obyazat, mozhno):
    if not isinstance(x, dict) or set(x) - set(obyazat) - set(mozhno) or set(obyazat) - set(x):
        raise OtkazVarianta(f"{imya}: словарь с ключами {sorted(obyazat)} (и {sorted(mozhno)}), получено {x!r}")


def _otbor_bumag(x):
    """ДОП5 раздел 1: shag, okno_mes (обязательны), min_mes (6), ровно одно из porog (0.0) | top_k; в канон — все ключи."""
    _slovar(x, "otbor_bumag", ("shag", "okno_mes"), ("min_mes", "porog", "top_k"))
    if "porog" in x and "top_k" in x:
        raise OtkazVarianta("otbor_bumag: porog и top_k вместе нельзя")
    y = {"shag": _iz_spiska(x["shag"], "otbor_bumag.shag", OTBOR_SHAGI),
         "okno_mes": None if x["okno_mes"] is None else _celoe(x["okno_mes"], "otbor_bumag.okno_mes", 1, 120),
         "min_mes": _celoe(x.get("min_mes", 6), "otbor_bumag.min_mes", 1, 60)}
    if y["okno_mes"] is not None and y["okno_mes"] < y["min_mes"]:
        raise OtkazVarianta(f"otbor_bumag: okno_mes {y['okno_mes']} меньше min_mes {y['min_mes']}")
    if "top_k" in x:
        y["top_k"] = _celoe(x["top_k"], "otbor_bumag.top_k", 1, 16)
    else:
        y["porog"] = _chislo(x.get("porog", 0.0), "otbor_bumag.porog")
    return y


def _ves_atr(x):
    _slovar(x, "ves_atr", ("dnej",), ("predel",))
    predel = x.get("predel")
    if predel is not None and _chislo(predel, "ves_atr.predel") < 1:
        raise OtkazVarianta(f"ves_atr.predel: null или число ≥ 1, получено {predel!r}")
    return {"dnej": _celoe(x["dnej"], "ves_atr.dnej", 5, 60), "predel": None if predel is None else float(predel)}


def _chast_vyhod(x):
    _slovar(x, "chast_vyhod", ("cel_atr", "dolya"), ())
    dolya = _chislo(x["dolya"], "chast_vyhod.dolya")
    if not 0 < dolya < 1:
        raise OtkazVarianta(f"chast_vyhod.dolya: число в (0, 1), получено {x['dolya']!r}")
    return {"cel_atr": _polozh(x["cel_atr"], "chast_vyhod.cel_atr"), "dolya": dolya}


def _vyhod_rost(x, opisanie, kanon):
    """ДОП7: {"s", "do"} — 'ЧЧ:ММ' на сетке баров tf, s < do; только S5 с переносом через ночь; без vyhod_okno, dopusk_bumagi, vybor."""
    _slovar(x, "vyhod_rost", ("s", "do"), ())
    s, do, bar = minuty(x["s"], "vyhod_rost.s"), minuty(x["do"], "vyhod_rost.do"), 60 if kanon["tf"] == "H1" else 10
    if s % bar or do % bar or s >= do:
        raise OtkazVarianta(f"vyhod_rost: s < do, оба кратны бару ({bar} мин), получено {x!r}")
    if kanon["strategiya"] != "S5" or not kanon["perenos"] or kanon["derzhat_dnej"] is None:
        raise OtkazVarianta("vyhod_rost: только S5 при perenos=true и заданном derzhat_dnej")
    if opisanie.get("vyhod_okno") is not None or kanon["dopusk_bumagi"] is not None or opisanie.get("vybor") is not None:
        raise OtkazVarianta("vyhod_rost: вместе с vyhod_okno, dopusk_bumagi или vybor нельзя")
    return {"s": x["s"], "do": x["do"]}


def _vyhod_plyus(x, opisanie, kanon):
    """ДОП9: {"porog_pct" ≥ 0, "s", "do"} — 'ЧЧ:ММ' на сетке баров tf, s < do; только S5 с переносом через ночь; без vyhod_rost, vyhod_okno, dopusk_bumagi, vybor."""
    _slovar(x, "vyhod_plyus", ("porog_pct", "s", "do"), ())
    porog = _chislo(x["porog_pct"], "vyhod_plyus.porog_pct")
    s, do, bar = minuty(x["s"], "vyhod_plyus.s"), minuty(x["do"], "vyhod_plyus.do"), 60 if kanon["tf"] == "H1" else 10
    if porog < 0 or s % bar or do % bar or s >= do:
        raise OtkazVarianta(f"vyhod_plyus: porog_pct ≥ 0, s < do, оба кратны бару ({bar} мин), получено {x!r}")
    if kanon["strategiya"] != "S5" or not kanon["perenos"] or kanon["derzhat_dnej"] is None:
        raise OtkazVarianta("vyhod_plyus: только S5 при perenos=true и заданном derzhat_dnej")
    if opisanie.get("vyhod_rost") is not None or opisanie.get("vyhod_okno") is not None or kanon["dopusk_bumagi"] is not None \
            or opisanie.get("vybor") is not None:
        raise OtkazVarianta("vyhod_plyus: вместе с vyhod_rost, vyhod_okno, dopusk_bumagi или vybor нельзя")
    return {"porog_pct": porog, "s": x["s"], "do": x["do"]}


def _ryad_signala(x, opisanie, kanon):
    """ДОП8: {"indeks": "ostalnye16", "sdvig": 0 | 1}; только S5, пробой длинных с подтверждением, классические уровни дня (ряд — не цена)."""
    _slovar(x, "ryad_signala", ("indeks", "sdvig"), ())
    y = {"indeks": _iz_spiska(x["indeks"], "ryad_signala.indeks", ("ostalnye16",)),
         "sdvig": int(_iz_spiska(x["sdvig"], "ryad_signala.sdvig", (0, 1)))}
    if kanon["strategiya"] != "S5" or kanon["rezhim"] != "proboj" or kanon["storony"] != "long" or not kanon["podtverzhdenie"]:
        raise OtkazVarianta("ryad_signala: только S5 с rezhim 'proboj', storony 'long', podtverzhdenie true")
    if opisanie.get("urovni_vid", "klass") != "klass" or opisanie.get("urovni_period", "den") != "den":
        raise OtkazVarianta("ryad_signala: только urovni_vid 'klass' и urovni_period 'den'")
    return y


def _polya_c12(opisanie, kanon):
    """Поля круга 12 (ДОП5 раздел 1): заданное (не None) проверяется и пишется целиком; связи между полями — отказ."""
    s6 = kanon["strategiya"] == "S6"
    if opisanie.get("otbor_bumag") is not None:
        if kanon["dopusk_bumagi"] is not None or opisanie.get("vybor") is not None:
            raise OtkazVarianta("otbor_bumag: вместе с dopusk_bumagi или vybor нельзя")
        kanon["otbor_bumag"] = _otbor_bumag(opisanie["otbor_bumag"])
    if opisanie.get("ves_atr") is not None:
        if kanon["ves"] == "1/N":
            raise OtkazVarianta("ves_atr: вместе с ves '1/N' нельзя")
        kanon["ves_atr"] = _ves_atr(opisanie["ves_atr"])
    if opisanie.get("tf_sobytij") is not None:
        if not s6 or kanon["tf"] != "M10" or kanon.get("sila_po") == "obem" or opisanie.get("sila_po") == "obem" or \
                opisanie.get("filtr_obem_vremya") is not None:
            raise OtkazVarianta("tf_sobytij: только S6 с tf 'M10', без filtr_obem_vremya и sila_po 'obem'")
        kanon["tf_sobytij"] = _iz_spiska(opisanie["tf_sobytij"], "tf_sobytij", ("M30",))
    if opisanie.get("chast_vyhod") is not None:
        if not s6:
            raise OtkazVarianta("chast_vyhod: только S6 (у S5 — vtoroe)")
        kanon["chast_vyhod"] = _chast_vyhod(opisanie["chast_vyhod"])


def _pole(imya, x):
    """Нормализация одного значения поля (база, без `vybor`)."""
    razbor = {
        "v": lambda: _celoe(x, imya, 1, 1),
        "tf": lambda: _iz_spiska(x, imya, ("H1", "M10")),
        "rezhim": lambda: _iz_spiska(x, imya, ("otskok", "proboj")),
        "storony": lambda: _iz_spiska(x, imya, ("obe", "long")),
        "perenos": lambda: _bool(x, imya), "vyhod_uroven": lambda: _bool(x, imya),
        "podtverzhdenie": lambda: _bool(x, imya),
        "okno_vhoda": lambda: _okno_vhoda(x),
        "vremya_vyhoda": lambda: (minuty(x, imya), x)[1],
        "maks_barov": lambda: None if x is None else _celoe(x, imya, 1),
        "stop_atr": lambda: None if x is None else _polozh(x, imya),
        "cel_atr": lambda: None if x is None else _polozh(x, imya),
        "filtr_obem": lambda: None if x is None else _polozh(x, imya),
        "filtr_rynok": lambda: _iz_spiska(x, imya, (None, "po_storone", "vyshe")),
        "filtr_trend": lambda: _iz_spiska(x, imya, (None, "po_trendu", "protiv")),
        "rynok_sma": lambda: _iz_spiska(_celoe(x, imya, 1), imya, (50, 100, 200)),
        "trend_sma": lambda: _iz_spiska(_celoe(x, imya, 1), imya, (50, 100, 200)),
        "top_n": lambda: None if x is None else _celoe(x, imya, 1, 17),
        "derzhat_dnej": lambda: None if x is None else _celoe(x, imya, 1, 20),
        "filtr_shirina": lambda: None if x is None else _celoe(x, imya, 2, 17),
        "razmer": lambda: _razmer(x, imya),
        "ves": lambda: _iz_spiska(x, imya, ("1/17", "1/N")),
        "dopusk_bumagi": lambda: _dopusk(x), "urovni": lambda: _urovni(x),
        "stop_pct": lambda: _polozh_do(x, imya, 50.0), "predel_nochi": lambda: _celoe(x, imya, 1, 17),
        "sila_po": lambda: _iz_spiska(x, imya, ("otkl", "obem")),
        "urovni_vid": lambda: _iz_spiska(x, imya, ("klass", "fibo", "kamarilya", "vudi")),
        "urovni_period": lambda: _iz_spiska(x, imya, ("den", "ned", "mes")),
        "filtr_obem_vremya": lambda: _obem_vremya(x),
        "propusk_indeks": lambda: _propusk_indeks(x),
        "propusk_pered_pereryvom": lambda: _celoe(x, imya, 2, 4),  # целое g ∈ {2, 3, 4}; true/false — отказ (`_chislo` не берёт bool)
        "predel_ubytka_dnya_pct": lambda: _polozh_do(x, imya, 20.0),
        "vwap": lambda: _iz_spiska(x, imya, ("den", "ned", "mes")),
        "otkl_atr": lambda: _polozh(x, imya),
    }
    return razbor[imya]()


def _baza(opisanie):
    """Всё, кроме `vybor`: умолчания подставлены, поля проверены."""
    if not isinstance(opisanie, dict):
        raise OtkazVarianta(f"описание: нужен словарь, получено {type(opisanie).__name__}")
    strategiya = opisanie.get("strategiya")
    if strategiya not in VOLNYE or not isinstance(strategiya, str):
        raise OtkazVarianta(f"strategiya: нужно одно из {list(VOLNYE)}, получено {strategiya!r}")
    umolchaniya = dict(OBSHCHIE, **(TOLKO_S5 if strategiya == "S5" else TOLKO_S6))
    lishnie = set(opisanie) - set(umolchaniya) - {"strategiya"} - set(POLYA_C11) - set(POLYA_C12) - set(POLYA_C23) - set(POLYA_C43) - set(POLYA_C65)
    if lishnie:
        raise OtkazVarianta(f"неизвестное или чужое для {strategiya} поле: {sorted(lishnie)}")
    kanon = {"strategiya": strategiya}
    for imya, umolchanie in umolchaniya.items():
        if imya in NE_V_KANON_PO_UMOLCHANIYU:
            continue
        kanon[imya] = _pole(imya, opisanie.get(imya, umolchanie))
    if kanon["ves"] == "1/N" and kanon["top_n"] is None and opisanie.get("predel_nochi") is None:
        raise OtkazVarianta("ves '1/N' возможен только при заданном top_n или predel_nochi")
    if kanon["derzhat_dnej"] is not None and not kanon["perenos"]:
        raise OtkazVarianta("derzhat_dnej возможен только при perenos=true")
    if opisanie.get("vhod_s") is not None:
        minuty(opisanie["vhod_s"], "vhod_s")
        if not kanon["perenos"] or kanon["derzhat_dnej"] is None:
            raise OtkazVarianta("vhod_s возможен только при perenos=true и заданном derzhat_dnej")
        kanon["vhod_s"] = opisanie["vhod_s"]
    for imya in POLYA_C11:  # Ц13в: None в канон не пишется; значение вне допустимого — отказ (false и true для g тоже)
        if opisanie.get(imya) is not None:
            kanon[imya] = _pole(imya, opisanie[imya])
    for imya in NOVYE_POLYA:  # Ц11в: None и умолчание в канон не пишутся
        x = opisanie.get(imya)
        if x is None or (imya in UMOLCHANIE_NOVYH and x == UMOLCHANIE_NOVYH[imya]):
            continue
        kanon[imya] = _vyhod_okno(x, opisanie, kanon) if imya == "vyhod_okno" else _pole(imya, x)
    _polya_c12(opisanie, kanon)  # Ц17б: ДОП5 раздел 1
    if opisanie.get("vyhod_rost") is not None:  # Ц32а: ДОП7
        kanon["vyhod_rost"] = _vyhod_rost(opisanie["vyhod_rost"], opisanie, kanon)
    if opisanie.get("vyhod_plyus") is not None:  # Ц65а: ДОП9
        kanon["vyhod_plyus"] = _vyhod_plyus(opisanie["vyhod_plyus"], opisanie, kanon)
    if opisanie.get("ryad_signala") is not None:  # Ц43а: ДОП8
        kanon["ryad_signala"] = _ryad_signala(opisanie["ryad_signala"], opisanie, kanon)
    return kanon


def _vybor(vybor, baza):
    if vybor is None:
        return None
    if not isinstance(vybor, dict) or set(vybor) != VYBOR_KLYUCHI:
        raise OtkazVarianta(f"vybor: ключи {sorted(VYBOR_KLYUCHI)}, получено {vybor!r}")
    kand = vybor["kandidaty"]
    if not isinstance(kand, (list, tuple)) or not 2 <= len(kand) <= 20:
        raise OtkazVarianta("vybor.kandidaty: список из 2…20 словарей-замен")
    kanon_kand = []
    for zamena in kand:
        if not isinstance(zamena, dict):
            raise OtkazVarianta(f"vybor.kandidaty: замена — словарь, получено {zamena!r}")
        zapret = set(zamena) & NELZYA_V_ZAMENE
        if zapret:
            raise OtkazVarianta(f"vybor.kandidaty: поля {sorted(zapret)} менять нельзя")
        svodnyj = _baza(dict(baza, **zamena))  # замена нормализуется вместе с базой
        kanon_kand.append({k: svodnyj[k] for k in zamena})
    return {"kandidaty": kanon_kand,
            "po": _iz_spiska(vybor["po"], "vybor.po", ("bumaga", "vse")),
            "okno_dnej": _celoe(vybor["okno_dnej"], "vybor.okno_dnej", 60),
            "shag": _iz_spiska(vybor["shag"], "vybor.shag", ("mesyac", "god")),
            "kriterij": _iz_spiska(vybor["kriterij"], "vybor.kriterij", ("sharp", "summa"))}


def _vtoroe(vtoroe, baza, vybor):
    """`vtoroe` (раздел 4 отчёта c8_analiz_S6.md): `{"opisanie": {...}, "ves_pervogo": (0, 1]}`. Второе правило берёт
    умолчания контракта (поля базы не наследует); в канон идёт без полей из NELZYA_VO_VTOROM (там только умолчания)."""
    if vtoroe is None:
        return None
    if not isinstance(vtoroe, dict) or "opisanie" not in vtoroe or set(vtoroe) - VTOROE_KLYUCHI:
        raise OtkazVarianta(f"vtoroe: ключи opisanie (обязателен), ves_pervogo; получено {vtoroe!r}")
    vo = vtoroe["opisanie"]
    if not isinstance(vo, dict):
        raise OtkazVarianta(f"vtoroe.opisanie: нужен словарь, получено {type(vo).__name__}")
    zapret = sorted(set(vo) & set(NELZYA_VO_VTOROM))
    if zapret:
        raise OtkazVarianta(f"vtoroe.opisanie: поля {zapret} задавать нельзя")
    if baza["dopusk_bumagi"] is not None or vybor is not None:
        raise OtkazVarianta("vtoroe: у базы dopusk_bumagi и vybor запрещены")
    vtoraya = _baza({"strategiya": baza["strategiya"], "tf": baza["tf"], **vo})
    if baza["storony"] != "long" or vtoraya["storony"] != "long":
        raise OtkazVarianta("vtoroe: storony должно быть 'long' у базы и у второго правила")
    return {"opisanie": {k: v for k, v in vtoraya.items() if k not in NELZYA_VO_VTOROM and not (k == "top_n" and v is None)},
            "ves_pervogo": _razmer(vtoroe.get("ves_pervogo", 1.0), "vtoroe.ves_pervogo")}


def _portfel(opisanie):
    """Ц18б, ДОП6 раздел 1: база и `razmer` — обычным путём, поле — канон `c_portfel` (импорт ленивый: модуль зовёт этот)."""
    import c_portfel
    sam = {k: v for k, v in opisanie.items() if k != "portfel"}
    kanon = normalizovat(sam)
    kanon_bazy = normalizovat({k: v for k, v in sam.items() if k != "razmer"})
    kanon["portfel"] = c_portfel.kanon(opisanie, kanon_bazy, normalizovat)
    return kanon


def normalizovat(opisanie):
    """Канонический вид (контракт 2.2): умолчания подставлены, числа приведены к float/int."""
    if isinstance(opisanie, dict) and "portfel" in opisanie:  # Ц18б: None в канон не пишется; заданное — раздел 1 ДОП6
        if opisanie["portfel"] is not None:
            return _portfel(opisanie)
        opisanie = {k: v for k, v in opisanie.items() if k != "portfel"}
    kanon = _baza(opisanie)
    kanon["vybor"] = _vybor(opisanie.get("vybor"), kanon)
    vtoroe = _vtoroe(opisanie.get("vtoroe"), kanon, kanon["vybor"])
    if vtoroe is not None:  # None в канон не пишется: хэши вариантов без `vtoroe` те же, что до Ц5б
        kanon["vtoroe"] = vtoroe
    if "predel_nochi" in kanon:  # ДОП3, раздел 2: нужно ночное правило; выбор по кандидатам с предельным числом бумаг не определён
        nochnye = kanon["perenos"] or (vtoroe is not None and vtoroe["opisanie"]["perenos"])
        if not nochnye or kanon["vybor"] is not None:
            raise OtkazVarianta("predel_nochi: нужно хотя бы одно правило с perenos=true; с vybor не допускается")
    return kanon


def hash_opisaniya(opisanie):
    """sha256 канона (sort_keys, ensure_ascii=False, компактные разделители), первые 16 знаков."""
    tekst = json.dumps(normalizovat(opisanie), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(tekst.encode()).hexdigest()[:16]


if __name__ == "__main__":
    a = normalizovat({"strategiya": "S5"})
    assert normalizovat(a) == a and hash_opisaniya({"strategiya": "S6"}) != hash_opisaniya({"strategiya": "S5"})
    print("c_variant: самопроверка пройдена", hash_opisaniya({"strategiya": "S5"}))
