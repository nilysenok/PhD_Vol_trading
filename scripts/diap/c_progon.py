"""Ц3: карточка, прогон сетки на разработке, строка реестра, допуск по карточке, сверка реестра (стык 21 контракта).

Режим данных здесь только `razrabotka` (≤ 30.12.2021): `RESHIM` — единственное место, где вызывается загрузчик. Модули соседей
(`c_dannye`, `c_variant`, `c_dvizhok`, `c_pokazateli`) импортируются внутри функций; в функции принимаются подмены
`dannye=None, dvizhok=None, pokaz=None, variant=None` (последняя — отступление от текста стыка: нужна для канона и хэша описания).
Строки реестра пишет только родительский процесс, по порядку карточки; счёт — до `MAKS_PROCESSOV` процессов, каждый грузит рынок
один раз на таймфрейм."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_reestr as RE  # noqa: E402

ROOT = RE.ROOT
CEL = RE.CEL
KARTOCHKI = ROOT / "docs/plany/diap/kartochki"
RESHIM = "razrabotka"
MAKS_PROCESSOV = 3
OKNA_R = ("R", "R1", "R2")
OPERACII = {">": lambda a, b: a > b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b, "<=": lambda a, b: a <= b}
_RYNKI = {}  # кэш рынков процесса-работника: (tf, puti) → rynok


def _moduli(dannye=None, dvizhok=None, pokaz=None, variant=None):
    """Подмены или настоящие модули (ленивый импорт: тесты Ц3 идут без файлов соседей)."""
    if dannye is None:
        import c_dannye as dannye
    if dvizhok is None:
        import c_dvizhok as dvizhok
    if pokaz is None:
        import c_pokazateli as pokaz
    if variant is None:
        import c_variant as variant
    return dannye, dvizhok, pokaz, variant


def chitat_kartochku(imya, papka=KARTOCHKI):
    """`kartochki/<imya>_varianty.json` с проверкой формата (раздел 2.5): v, kartochka, krug, dopusk, [luchshij], varianty."""
    put = Path(papka) / f"{imya}_varianty.json"
    k = json.loads(put.read_text(encoding="utf-8"))
    return proverit_kartochku(k)


def proverit_kartochku(k):
    if k.get("v") != 1 or not k.get("kartochka") or not isinstance(k.get("krug"), int):
        raise ValueError("карточка: нужны v=1, kartochka, krug (целое)")
    for u in k.get("dopusk", []):
        if len(u) != 3 or u[1] not in OPERACII or not isinstance(u[0], str):
            raise ValueError(f"карточка: условие допуска {u!r} — нужно [столбец, > | >= | < | <=, число]")
    l = k.get("luchshij")
    if l is not None and (not isinstance(l.get("po"), str) or l.get("napravlenie") not in ("min", "max")):
        raise ValueError("карточка: luchshij — {po, napravlenie: min|max}")
    nomera = [v.get("nomer") for v in k.get("varianty", [])]
    if not nomera or len(set(nomera)) != len(nomera) or not all(isinstance(n, int) and isinstance(v.get("opisanie"), dict)
                                                                for n, v in zip(nomera, k["varianty"])):
        raise ValueError("карточка: нужны варианты с разными целыми номерами и описанием-словарём")
    k.setdefault("dopusk", [])
    return k


def dopushchen(stroka, pravilo):
    """Все условия `[столбец, операция, число]` верны на строке; нет столбца, пусто или не число — не допущен."""
    for kol, op, porog in pravilo:
        x = RE.chislo(stroka.get(kol))
        if math.isnan(x) or not OPERACII[op](x, float(porog)):
            return False
    return True


PRAVILO_LUCHSHEGO = {"po": "R_mera", "napravlenie": "min"}  # правило лучшей пары — константа (Д-018, п. 4); поле `luchshij` карточек игнорируется


def luchshij(stroki, pravilo=None):
    """Лучшая строка реестра: по `pravilo["po"]` (min/max), при равенстве — больший `R_sharpe_ew`, затем меньший номер.
    Без правила — по `PRAVILO_LUCHSHEGO` (наименьшая `R_mera`). Строки без числа в столбце отбора пропускаются; нет строк — None."""
    po, napr = (pravilo or {}).get("po", PRAVILO_LUCHSHEGO["po"]), (pravilo or {}).get("napravlenie", PRAVILO_LUCHSHEGO["napravlenie"])
    znak = 1.0 if napr == "min" else -1.0
    vozm = [(znak * RE.chislo(r.get(po)), r) for r in stroki if not math.isnan(RE.chislo(r.get(po)))]

    def klyuch(t):
        sh = RE.chislo(t[1].get("R_sharpe_ew"))
        return (t[0], -sh if not math.isnan(sh) else math.inf, int(t[1]["nomer"]))
    return min(vozm, key=klyuch)[1] if vozm else None


def chislo_processov(zaprosheno, zadach=None):
    """Не больше трёх процессов, не больше числа задач, не меньше одного."""
    n = max(1, min(int(zaprosheno), MAKS_PROCESSOV))
    return n if zadach is None else max(1, min(n, zadach))


def schitat(op, rynok, dvizhok, pokaz, okna):
    """Столбцы реестра, которые даёт счёт варианта на разработке (значения — числа, форматирует `c_reestr.dopisat`)."""
    rez = dvizhok.poschitat(rynok, op)
    vyh = {}
    for w in OKNA_R:
        pok = pokaz.pokazateli(rez["dni"], rynok["stavka"], okna[w], rynok["bumagi"])
        vyh.update({f"{w}_{k}": pok.get(k) for k in RE.POKAZ9})
        if w == "R":
            pok_r = pok
    vyh["R_mera"] = pokaz.mera(op["strategiya"], pok_r)
    vyh["pustoj"] = int(not pok_r["vhodov"])
    vyh["R_skos"], vyh["R_kurtosis"] = pok_r.get("skos"), pok_r.get("kurtosis")
    vyh["klyuch_rynka"] = rynok["klyuch"]
    return vyh


def _rynok(tf, rynki, dannye, puti):
    if (tf, repr(puti)) not in rynki:
        rynki[(tf, repr(puti))] = dannye.zagruzit(RESHIM, tf, kesh=puti is None, puti=puti)
    return rynki[(tf, repr(puti))]


def _rabota(zadacha):
    """Работник пула: (описание, puti) → столбцы счёта. Настоящие модули; рынок — один раз на (tf, puti) в процессе."""
    op, puti = zadacha
    dannye, dvizhok, pokaz, _ = _moduli()
    return schitat(op, _rynok(op["tf"], _RYNKI, dannye, puti), dvizhok, pokaz, dannye.OKNA)


def zadachi_kartochki(kart, tolko, variant):
    """[(номер, канон, хэш)] по карточке; `tolko` — номера вариантов (None — все); неизвестный номер — ошибка. Канон и хэш —
    для всех вариантов до первой записи: негодное описание останавливает прогон целиком."""
    nomera = {v["nomer"] for v in kart["varianty"]}
    if tolko is not None:
        plohie = sorted(set(tolko) - nomera)
        if plohie:
            raise ValueError(f"в карточке {kart['kartochka']} нет вариантов {plohie}")
    itog = []
    for v in kart["varianty"]:
        if tolko is None or v["nomer"] in tolko:
            op = variant.normalizovat(v["opisanie"])
            itog.append((v["nomer"], op, variant.hash_opisaniya(op)))
    return itog


def _stroka_reestra(kart, nomer, op, h, vyh, sha):
    kl = RE.klyuch_vhodov(vyh["klyuch_rynka"], sha)
    r = {"krug": kart["krug"], "kartochka": kart["kartochka"], "nomer_v_kartochke": nomer, "strategiya": op["strategiya"], "hash": h,
         "opisanie": RE.kanon_json(op), "sha_koda": sha, "klyuch_vhodov": kl, **{k: v for k, v in vyh.items() if k != "klyuch_rynka"}}
    r["dopushchen"] = int(dopushchen({k: RE.fmt(k, v) for k, v in r.items()}, kart["dopusk"]))
    return r


def progon(kartochka, tolko=None, processov=MAKS_PROCESSOV, papka=CEL, dannye=None, dvizhok=None, pokaz=None, variant=None,
           puti=None, papka_kart=KARTOCHKI):
    """Прогон карточки на разработке: для каждого варианта — канон и хэш; пара (strategiya, hash) с текущим `sha_koda` уже в реестре —
    пропуск; иначе рынок → счёт → показатели R, R1, R2 → строка реестра и печать. Возвращает номера дописанных строк.
    `kartochka` — имя («C7») или словарь; `puti` — подмена путей данных (тесты); с подменами модулей счёт идёт в одном процессе."""
    kart = kartochka if isinstance(kartochka, dict) else chitat_kartochku(kartochka, papka_kart)
    proverit_kartochku(kart)
    podmena = any(m is not None for m in (dannye, dvizhok, pokaz))
    dannye, dvizhok, pokaz, variant = _moduli(dannye, dvizhok, pokaz, variant)
    sha = dannye.sha_koda()
    est = {(r["strategiya"], r["hash"]) for r in RE.chitat(papka) if r["sha_koda"] == sha}
    novye, videli = [], set()
    for nomer, op, h in zadachi_kartochki(kart, tolko, variant):
        if (op["strategiya"], h) not in est | videli:
            novye.append((nomer, op, h))
            videli.add((op["strategiya"], h))
    n = 1 if podmena else chislo_processov(processov, len(novye))
    zapisano = []
    if n > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=n) as ex:
            itog = ex.map(_rabota, [(op, puti) for _, op, _ in novye])
            for (nomer, op, h), vyh in zip(novye, itog):
                zapisano.append(RE.dopisat(_stroka_reestra(kart, nomer, op, h, vyh, sha), papka))
    else:
        rynki = {}
        for nomer, op, h in novye:
            vyh = schitat(op, _rynok(op["tf"], rynki, dannye, puti), dvizhok, pokaz, dannye.OKNA)
            zapisano.append(RE.dopisat(_stroka_reestra(kart, nomer, op, h, vyh, sha), papka))
    return zapisano


def sverit_reestr(papka=CEL, dannye=None, dvizhok=None, pokaz=None, variant=None, puti=None, papka_kart=KARTOCHKI):
    """Пересчёт каждой строки реестра без записи: (расхождения, сверено, только печать). Строки с прежним `sha_koda` не пересчитываются
    (код другой — сверяет только печать, `c_reestr.proverit_pechat`). Сверка до 1e-6: девять столбцов R, R1, R2, `R_mera`, `pustoj`,
    `R_skos`, `R_kurtosis`, ключ входов и (если карточка найдена) `dopushchen`."""
    dannye, dvizhok, pokaz, variant = _moduli(dannye, dvizhok, pokaz, variant)
    sha, plohie, svereno, tolko_pechat, rynki, karty = dannye.sha_koda(), [], 0, 0, {}, {}
    for r in RE.chitat(papka):
        if r["sha_koda"] != sha:
            tolko_pechat += 1
            continue
        op = json.loads(r["opisanie"])
        if variant.hash_opisaniya(variant.normalizovat(op)) != r["hash"]:
            plohie.append(f"строка {r['nomer']}: хэш описания не сходится с записанным")
            continue
        vyh = schitat(op, _rynok(op["tf"], rynki, dannye, puti), dvizhok, pokaz, dannye.OKNA)
        novaya = _stroka_reestra({"krug": 0, "kartochka": "", "dopusk": []}, 0, op, r["hash"], vyh, sha)
        if r["kartochka"] not in karty:
            try:
                karty[r["kartochka"]] = chitat_kartochku(r["kartochka"], papka_kart)
            except (OSError, ValueError):
                karty[r["kartochka"]] = None
        if karty[r["kartochka"]] is not None:
            novaya["dopushchen"] = int(dopushchen({k: RE.fmt(k, v) for k, v in novaya.items()}, karty[r["kartochka"]]["dopusk"]))
        else:
            novaya.pop("dopushchen")
        for k in novaya:
            if k in r and k not in ("krug", "kartochka", "nomer_v_kartochke", "opisanie", "hash", "strategiya", "sha_koda") \
                    and not RE.ravny(r[k], RE.fmt(k, novaya[k])):
                plohie.append(f"строка {r['nomer']}: {k} в реестре {r[k]!r}, пересчёт {RE.fmt(k, novaya[k])!r}")
        svereno += 1
    return plohie, svereno, tolko_pechat
