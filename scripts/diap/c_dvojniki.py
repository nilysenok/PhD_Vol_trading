"""Ц5а: двойники и кандидаты к открытию (Д-018, правила 2 и 3). Режим данных — только `razrabotka` (≤ 30.12.2021), окно R.

`dvojniki(источник, новая)` — для каждой допущенной строки реестра карточки-источника (размер 1, текущий `sha_koda`): дневной ряд
размера 1, умноженный на s ∈ {0,01 … 1,00}, даёт точную меру на R (`net`, `eksp`, `oborot`, `komissiya` × s, `vhody` не меняются —
сверено с движком при `razmer = s`); берётся s с наименьшей мерой, при равенстве (до 1e-12) — больший s. Результат — карточка
`kartochki/<новая>_varianty.json` (номер = 1000 + номер в карточке-источнике; допуск двойника — `R_vhodov >= 200`: двойник наследует
допуск оригинала). `kandidaty(карточки)` — по каждой стратегии строки с хэшами из `<карточка>_varianty.json` (текущий `sha_koda`; Ц7а, К4;
необязательный `dopusk` — csv допуска D9 по оригиналу двойника) по возрастанию `R_mera`; очередная
берётся, если корреляция её дневного ряда портфеля на R с каждой уже взятой и с каждым уже открытым вариантом той же стратегии
меньше 0,9; не больше `maks` на стратегию. Круг 11 (ДОП4 раздел 7): в карточке с ключом `"bez_korr": "S6_vyhod_okno"` оконный вариант S6
(`vyhod_okno` на верхнем уровне) берётся без сравнения с взятыми и открытыми (корреляция — справочно), остальные — по прежнему правилу, включая
оконные в списках; иное значение ключа — `DopuskOtkaz`; `dvojniki` переносит ключ источника на карточку двойников. Ничего не пишет. Модули соседей — подмены `dannye, dvizhok, pokaz, variant` (как в Ц3)."""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_progon as PR  # noqa: E402
import c_reestr as RE  # noqa: E402

SETKA_S = [round(k / 100.0, 2) for k in range(1, 101)]
EPS_RAVENSTVA = 1e-12
POROG_KORR = 0.9
MAKS_NA_STRATEGIYU = 4
SDVIG_NOMERA = 1000
DOPUSK_DVOJNIKA = [["R_vhodov", ">=", 200]]
MASHTABIRUEMYE = ("net", "eksp", "oborot", "komissiya")
BEZ_KORR = "S6_vyhod_okno"  # круг 11, ДОП4 раздел 7: ключ карточки `bez_korr` (единственное значение)
OKONNYJ_KORR_PRICHINA = "выход окном, правило корр. не действует"


def _z(x, znakov):
    """Число с десятичной запятой; NaN — тире."""
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{znakov}f}".replace(".", ",")


def umnozhit(dni, s):
    """Копия дневной таблицы движка с `net`, `eksp`, `oborot`, `komissiya` × s; `vhody` и остальное не меняются."""
    d = dni.copy()
    for k in MASHTABIRUEMYE:
        d[k] = d[k].to_numpy(dtype="float64") * s
    return d


def luchshij_razmer(dni, stavka, okno, bumagi, strategiya, pokaz, setka=SETKA_S):
    """(s, мера при s) — размер с наименьшей точной мерой на `okno`; равенство до 1e-12 — больший s; ни одна мера не определена — None."""
    mery = [pokaz.mera(strategiya, pokaz.pokazateli(umnozhit(dni, s), stavka, okno, bumagi)) for s in setka]
    est = [(s, m) for s, m in zip(setka, mery) if not math.isnan(m)]
    if not est:
        return None
    nai = min(m for _, m in est)
    return max((s, m) for s, m in est if m <= nai + EPS_RAVENSTVA)


def _istochniki(reestr, istochnik, sha):
    """[(номер в карточке, строка реестра, описание)] допущенных строк карточки-источника с размером 1 и текущим `sha_koda`."""
    itog = []
    for r in reestr:
        if r["kartochka"] != istochnik or r["sha_koda"] != sha or r.get("dopushchen") != "1":
            continue
        op = json.loads(r["opisanie"])
        if float(op.get("razmer", 1.0)) == 1.0:
            itog.append((int(r["nomer_v_kartochke"]), r, op))
    return sorted(itog, key=lambda t: t[0])


def _tekst_dvojnikov(istochnik, novaya, stroki):
    t = [f"Двойники {istochnik} → {novaya} (разработка, окно R; допуск двойника: R_vhodov >= 200; размер s — по точной мере)",
         f"{'№ в карт.':>9} {'hash':<16} {'мера s=1, %':>12} {'s':>5} {'мера при s, %':>14}"]
    for n, h, m1, s, m in stroki:
        t.append(f"{n:>9} {h:<16} {_z(100 * m1, 1):>12} {_z(s, 2) if s is not None else '—':>5} {_z(100 * m, 1) if m is not None else '—':>14}")
    return "\n".join(t) + "\n"


def dvojniki(istochnik, novaya, papka=PR.CEL, papka_kart=PR.KARTOCHKI, dannye=None, dvizhok=None, pokaz=None, variant=None, puti=None):
    """Двойники допущенных вариантов карточки `istochnik`; пишет `<papka_kart>/<novaya>_varianty.json` (существующую не трогает).
    Возвращает {"tekst", "kartochka", "put"}."""
    if istochnik == novaya:
        raise ValueError("новая карточка должна называться иначе, чем источник")
    put = Path(papka_kart) / f"{novaya}_varianty.json"
    if put.exists():
        raise ValueError(f"карточка {put.name} уже есть — не перезаписывается")
    kart = PR.chitat_kartochku(istochnik, papka_kart)
    bez_korr = proverit_bez_korr(kart)
    dannye, dvizhok, pokaz, variant = PR._moduli(dannye, dvizhok, pokaz, variant)
    zadachi = _istochniki(RE.chitat(papka), istochnik, dannye.sha_koda())
    if not zadachi:
        raise ValueError(f"в реестре нет допущенных строк карточки {istochnik} с размером 1 и текущим sha_koda: сначала `--run {istochnik}`")
    rynki, varianty, stroki = {}, [], []
    kontrol = {v["nomer"] for v in kart["varianty"] if v.get("kontrol") is True}      # Ц11л: контроль переносится на двойника
    for n, r, op in zadachi:
        rynok = PR._rynok(op["tf"], rynki, dannye, puti)
        dni = dvizhok.poschitat(rynok, op)["dni"]
        itog = luchshij_razmer(dni, rynok["stavka"], dannye.OKNA["R"], rynok["bumagi"], op["strategiya"], pokaz)
        if itog is None:
            stroki.append((n, r["hash"], RE.chislo(r["R_mera"]), None, None))
            continue
        varianty.append({"nomer": SDVIG_NOMERA + n, **({"kontrol": True} if n in kontrol else {}), "opisanie": {**op, "razmer": itog[0]}})
        stroki.append((n, r["hash"], RE.chislo(r["R_mera"]), itog[0], itog[1]))
    karta = {"v": 1, "kartochka": novaya, "krug": kart["krug"], "dopusk": DOPUSK_DVOJNIKA, "varianty": varianty}
    if bez_korr:  # ключ источника переносится на карточку двойников (как `kontrol`)
        karta["bez_korr"] = bez_korr
    PR.proverit_kartochku(karta)
    put.write_text(json.dumps(karta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return {"tekst": _tekst_dvojnikov(istochnik, novaya, stroki), "kartochka": karta, "put": put}


# ---------------------------------------------------------------- кандидаты

def korrelyaciya(a, b):
    """Корреляция Пирсона двух дневных рядов (выравнивание по дате; день без значения — 0); постоянный ряд не коррелирует — 0."""
    x = pd.concat([a, b], axis=1).fillna(0.0).to_numpy(dtype="float64")
    if len(x) < 3 or x[:, 0].std() == 0.0 or x[:, 1].std() == 0.0:
        return 0.0
    return float(np.corrcoef(x[:, 0], x[:, 1])[0, 1])


def _poryadok(stroki, god_min=None):
    """По возрастанию `R_mera`; равенство — больший `R_sharpe_ew`, затем меньший номер; строки без меры не берутся. `god_min` ({номер строки
    реестра: sh_god_min оригинала}, круг 13, ДОП6 раздел 3): сначала по убыванию `sh_god_min`, равенство — прежний порядок."""
    def klyuch(r):
        sh = RE.chislo(r.get("R_sharpe_ew"))
        k = (RE.chislo(r["R_mera"]), -sh if not math.isnan(sh) else math.inf, int(r["nomer"]))
        return k if god_min is None else (-god_min[r["nomer"]],) + k
    return sorted((r for r in stroki if not math.isnan(RE.chislo(r.get("R_mera")))), key=klyuch)


def _ryad(r, kesh, mod, puti):
    """Дневной ряд портфеля (среднее `net` по 17 бумагам) на R для строки реестра: пересчёт движком по описанию из реестра."""
    if r["nomer"] not in kesh:
        dannye, dvizhok, pokaz, rynki = mod
        op = json.loads(r["opisanie"])
        rynok = PR._rynok(op["tf"], rynki, dannye, puti)
        dni = dvizhok.poschitat(rynok, op)["dni"]
        kesh[r["nomer"]] = pokaz.ryad_portfelya(dni, rynok["stavka"], dannye.OKNA["R"], rynok["bumagi"])["r"]
    return kesh[r["nomer"]]


def _otbor_strategii(kandidaty, otkrytye, maks, kesh, mod, puti, okonnye=frozenset(), god_min=None):
    """Строки таблицы по одной стратегии: список словарей (взят / нет, наибольшая корреляция). Кандидат из `okonnye` (хэши, круг 11, ДОП4 раздел 7)
    берётся без сравнения с взятыми и открытыми: корреляция печатается справочно (`okno` = True); предел `maks` и порядок — прежние, взятый
    оконный остаётся в списке взятых — остальных кандидатов с ним сравнивают как раньше."""
    vzyatye, itog = [], []
    for r in _poryadok(kandidaty, god_min):
        z = {"nomer": int(r["nomer"]), "nomer_v_kartochke": int(r["nomer_v_kartochke"]), "hash": r["hash"], "R_mera": RE.chislo(r["R_mera"]),
             "R_sharpe_ew": RE.chislo(r.get("R_sharpe_ew")), "korr": None, "vzyat": False, "prichina": "", "okno": r["hash"] in okonnye,
             **({} if god_min is None else {"god_min": god_min[r["nomer"]]})}
        if len(vzyatye) >= maks:
            z["prichina"] = "лимит"
        else:
            ryad = _ryad(r, kesh, mod, puti)
            kk = [korrelyaciya(ryad, _ryad(x, kesh, mod, puti)) for x in vzyatye + otkrytye]
            z["korr"] = max(kk) if kk else None
            z["vzyat"] = z["okno"] or z["korr"] is None or z["korr"] < POROG_KORR
            z["prichina"] = "" if z["vzyat"] else f"корреляция ≥ {_z(POROG_KORR, 1)}"
            if z["vzyat"]:
                vzyatye.append(r)
        itog.append(z)
    return itog


def _otkrytye(reestr, vorota, s):
    """Строки реестра открытых вариантов стратегии (по `nomer` из `vorota.csv`; повтор хэша — один раз)."""
    po_nomeru, videli, itog = {r["nomer"]: r for r in reestr}, set(), []
    for v in vorota:
        r = po_nomeru.get(v["nomer"])
        if r is not None and v["strategiya"] == s and r["hash"] not in videli:
            videli.add(r["hash"])
            itog.append(r)
    return itog


class DopuskOtkaz(ValueError):
    """Файл допуска `--dopusk` задан, но его нет или в нём нет нужных столбцов."""


def proverit_bez_korr(karta):
    """Ключ карточки `bez_korr` (рядом с `dopusk`; в хэш не входит): нет ключа — None; `BEZ_KORR` — оно же; иное значение (в том числе null,
    число, список) — `DopuskOtkaz` (код 2 у `c.py`)."""
    if "bez_korr" not in karta:
        return None
    if not isinstance(karta["bez_korr"], str) or karta["bez_korr"] != BEZ_KORR:
        raise DopuskOtkaz(f"карточка {karta.get('kartochka')}: bez_korr = {karta['bez_korr']!r}, допустимо только {BEZ_KORR!r}")
    return karta["bez_korr"]


def okonnyj(op):
    """Оконный вариант (ДОП4 раздел 7): стратегия S6 и `vyhod_okno` задан на верхнем уровне канона `op` (только во втором правиле — не считается)."""
    return op.get("strategiya") == "S6" and bool(op.get("vyhod_okno"))


def _hashi_okonnyh(kartochki, papka_kart, variant):
    """Хэши оконных вариантов S6 в карточках с ключом `bez_korr`; чужое значение ключа — `DopuskOtkaz`; карточка без ключа ничего не даёт."""
    itog = set()
    for im in kartochki:
        k = PR.chitat_kartochku(im, papka_kart)
        if proverit_bez_korr(k) is None:
            continue
        ops = (variant.normalizovat(v["opisanie"]) for v in k["varianty"])
        itog |= {variant.hash_opisaniya(op) for op in ops if okonnyj(op)}
    return itog


KOLONKI_DOPUSKA = ("hash_originala", "strategiya", "dopushchen_d9")


def chitat_dopusk(put):
    """{(strategiya, hash_originala)} строк файла допуска с `dopushchen_d9 = 1`. Файла нет, столбцов нет — `DopuskOtkaz`."""
    if not Path(put).exists():
        raise DopuskOtkaz(f"файл допуска {put} не найден (его пишет c_stress.py): опция --dopusk задана, пул не строится")
    with open(put, encoding="utf-8", newline="") as f:
        chit = csv.DictReader(f)
        if not set(KOLONKI_DOPUSKA) <= set(chit.fieldnames or []):
            raise DopuskOtkaz(f"в файле допуска {put} нет столбцов {', '.join(KOLONKI_DOPUSKA)}")
        return {(r["strategiya"], r["hash_originala"]) for r in chit if (r["dopushchen_d9"] or "").strip() == "1"}


def chitat_god_min(put):
    """{(strategiya, hash_originala): строка `sh_god_min`} строк файла допуска с `dopushchen_d9 = 1` (круг 13, `--poryadok god_min`). Файла нет,
    столбцов допуска или `sh_god_min` нет — `DopuskOtkaz`; значение не проверяется (пустое у кандидата пула — отказ в `_god_min_pula`)."""
    chitat_dopusk(put)
    with open(put, encoding="utf-8", newline="") as f:
        chit = csv.DictReader(f)
        if "sh_god_min" not in (chit.fieldnames or []):
            raise DopuskOtkaz(f"в файле допуска {put} нет столбца sh_god_min: --poryadok god_min невозможен")
        return {(r["strategiya"], r["hash_originala"]): r["sh_god_min"] for r in chit if (r["dopushchen_d9"] or "").strip() == "1"}


def _god_min_pula(kand, s, znacheniya, variant):
    """{номер строки реестра: sh_god_min оригинала} для кандидатов пула; пусто, не число, не конечное — `DopuskOtkaz` (в конец молча не ставится)."""
    itog = {}
    for r in kand:
        tekst = znacheniya[(s, _hash_originala(r, variant))]
        x = RE.chislo(tekst)
        if not (tekst or "").strip() or not math.isfinite(x):
            raise DopuskOtkaz(f"sh_god_min оригинала строки реестра {r['nomer']} ({s}) пуст или не число: {tekst!r}; в конец молча не ставится")
        itog[r["nomer"]] = x
    return itog


def _hash_originala(r, variant):
    """Хэш оригинала двойника: описание строки без поля `razmer` (оригинал — размер 1 по умолчанию)."""
    op = json.loads(r["opisanie"])
    op.pop("razmer", None)
    return variant.hash_opisaniya(variant.normalizovat(op))


def _hashi_kartochek(kartochki, papka_kart, variant):
    """Хэши описаний вариантов карточек двойников (как у строк реестра: хэш канонического описания)."""
    return {variant.hash_opisaniya(variant.normalizovat(v["opisanie"])) for im in kartochki
            for v in PR.chitat_kartochku(im, papka_kart)["varianty"]}


def _hashi_kontrolya(kartochki, papka_kart, variant):
    """Хэши вариантов с `"kontrol": true` в карточках двойников (ключ вне `opisanie`, в хэш не входит)."""
    return {variant.hash_opisaniya(variant.normalizovat(v["opisanie"])) for im in kartochki
            for v in PR.chitat_kartochku(im, papka_kart)["varianty"] if v.get("kontrol") is True}


def _pul(reestr, sha, s, kartochki, hashi, dopusk, variant):
    """(строки пула стратегии s, число отсеянных допуском D9). `hashi` — хэши карточек (строки текущего `sha_koda` с этими хэшами, по строке
    на хэш — последняя); None — прежнее правило по полю `kartochka` строки. `dopusk` — из `chitat_dopusk` либо None."""
    kand = [r for r in reestr if r["sha_koda"] == sha and r["strategiya"] == s
            and (r["kartochka"] in kartochki if hashi is None else r["hash"] in hashi)]
    if hashi is not None:
        kand = list({r["hash"]: r for r in kand}.values())
    if dopusk is None:
        return kand, 0
    horoshie = [r for r in kand if (s, _hash_originala(r, variant)) in dopusk]
    return horoshie, len(kand) - len(horoshie)


def _tekst_kandidatov(kartochki, maks, po_s, chislo_otkrytyh, dopusk=None, otseyano=None, kontrol=None, poryadok=None):
    t = [f"Кандидаты к открытию: карточки {', '.join(kartochki)} (разработка, окно R; корреляция дневных рядов портфеля < "
         f"{_z(POROG_KORR, 1)}; не больше {maks} на стратегию)"]
    if poryadok:
        t.append(f"Порядок: по убыванию наименьшего годового Шарпа разработки оригинала (sh_god_min, файл {dopusk}); равенство — по мере")
    gm = f"{'год мин':>7} " if poryadok else ""
    if dopusk:
        t.append(f"Допуск D9 по оригиналу: файл {dopusk}; вне допуска: S5 {otseyano['S5']}, S6 {otseyano['S6']}")
    for s in ("S5", "S6"):
        for r in (kontrol or {}).get(s, []):
            t.append(f"{s}: контроль, не кандидат: № реестра {r['nomer']}, № карт. {r['nomer_v_kartochke']}, hash {r['hash']}")
        t.append(f"{s}: открытых вариантов {chislo_otkrytyh[s]}; кандидатов в карточках {len(po_s[s])}")
        t.append(f"{'№ реестра':>9} {'№ карт.':>7} {'hash':<16} {'R_мера, %':>10} {'Шарп R':>7} {gm}{'макс. корр.':>11}  взят")
        for z in po_s[s]:
            t.append(f"{z['nomer']:>9} {z['nomer_v_kartochke']:>7} {z['hash']:<16} {_z(100 * z['R_mera'], 1):>10} "
                     f"{_z(z['R_sharpe_ew'], 2):>7} " + (f"{_z(z['god_min'], 3):>7} " if poryadok else "") + f"{_z(z['korr'], 3):>11}  "
                     + ((f"взят: {OKONNYJ_KORR_PRICHINA}" if z.get("okno") else "взят") if z["vzyat"] else f"нет ({z['prichina']})"))
    return "\n".join(t) + "\n"


def kandidaty(kartochki, maks=MAKS_NA_STRATEGIYU, papka=PR.CEL, papka_kart=None, dannye=None, dvizhok=None, pokaz=None,
              variant=None, puti=None, dopusk=None, poryadok=None):
    """Отбор кандидатов к открытию (ничего не пишет). `kartochki` — имена карточек двойников. Возвращает {"tekst", "stroki": {S5: […], S6: […]}}.
    Пул (Ц7а, К4) — строки текущего `sha_koda` с хэшами из `<карточка>_varianty.json` (а не по полю `kartochka` строки). `papka_kart` None и
    подменённый `cel` (тесты без карточек) — прежнее правило по полю `kartochka`; настоящий `cel` — `PR.KARTOCHKI`. `dopusk` — csv допуска D9:
    двойник в пуле, только если его оригинал (описание без `razmer`) там с `dopushchen_d9 = 1`; файла нет — `DopuskOtkaz`.
    `poryadok` = "god_min" (круг 13, ДОП6 раздел 3): кандидаты по убыванию `sh_god_min` оригинала из файла допуска, равенство — прежний порядок
    по мере; без `dopusk`, без столбца или с пустым/не числом у кандидата пула — `DopuskOtkaz`; строки результата несут `god_min`."""
    if poryadok not in (None, "god_min"):
        raise DopuskOtkaz(f"--poryadok: допустимо только god_min, получено {poryadok!r}")
    if poryadok and dopusk is None:
        raise DopuskOtkaz("--poryadok god_min требует --dopusk (sh_god_min оригинала берётся из файла допуска)")
    dannye, dvizhok, pokaz, variant = PR._moduli(dannye, dvizhok, pokaz, variant)
    if papka_kart is None and Path(papka).resolve() == Path(PR.CEL).resolve():
        papka_kart = PR.KARTOCHKI
    hashi = None if papka_kart is None else _hashi_kartochek(kartochki, papka_kart, variant)
    okonnye = set() if papka_kart is None else _hashi_okonnyh(kartochki, papka_kart, variant)  # без карточек ключа нет — правило прежнее
    gm = chitat_god_min(dopusk) if poryadok else None
    dop = None if dopusk is None else (set(gm) if poryadok else chitat_dopusk(dopusk))
    reestr, sha = RE.chitat(papka), dannye.sha_koda()
    vorota = RE.chitat_csv(Path(papka) / "vorota.csv")
    kesh, mod, po_s, otkr, otseyano, kontr = {}, (dannye, dvizhok, pokaz, {}), {}, {}, {}, {}
    hk = set() if papka_kart is None else _hashi_kontrolya(kartochki, papka_kart, variant)
    for s in ("S5", "S6"):
        kand, otseyano[s] = _pul(reestr, sha, s, kartochki, hashi, dop, variant)
        kontr[s] = [r for r in kand if r["hash"] in hk]
        kand = [r for r in kand if r["hash"] not in hk]
        otkr[s] = _otkrytye(reestr, vorota, s)
        po_s[s] = _otbor_strategii(kand, otkr[s], maks, kesh, mod, puti, okonnye, _god_min_pula(kand, s, gm, variant) if poryadok else None)
    return {"tekst": _tekst_kandidatov(kartochki, maks, po_s, {s: len(otkr[s]) for s in otkr}, dopusk, otseyano, kontr, poryadok),
            "stroki": po_s, "kontrol": kontr}
