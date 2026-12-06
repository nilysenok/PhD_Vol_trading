"""Ц5а: двойники и кандидаты к открытию (Д-018, правила 2 и 3). Режим данных — только `razrabotka` (≤ 30.12.2021), окно R.

`dvojniki(источник, новая)` — для каждой допущенной строки реестра карточки-источника (размер 1, текущий `sha_koda`): дневной ряд
размера 1, умноженный на s ∈ {0,01 … 1,00}, даёт точную меру на R (`net`, `eksp`, `oborot`, `komissiya` × s, `vhody` не меняются —
сверено с движком при `razmer = s`); берётся s с наименьшей мерой, при равенстве (до 1e-12) — больший s. Результат — карточка
`kartochki/<новая>_varianty.json` (номер = 1000 + номер в карточке-источнике; допуск двойника — `R_vhodov >= 200`: двойник наследует
допуск оригинала). `kandidaty(карточки)` — по каждой стратегии строки карточек (текущий `sha_koda`) по возрастанию `R_mera`; очередная
берётся, если корреляция её дневного ряда портфеля на R с каждой уже взятой и с каждым уже открытым вариантом той же стратегии
меньше 0,9; не больше `maks` на стратегию. Ничего не пишет. Модули соседей — подмены `dannye, dvizhok, pokaz, variant` (как в Ц3)."""
from __future__ import annotations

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
    dannye, dvizhok, pokaz, variant = PR._moduli(dannye, dvizhok, pokaz, variant)
    zadachi = _istochniki(RE.chitat(papka), istochnik, dannye.sha_koda())
    if not zadachi:
        raise ValueError(f"в реестре нет допущенных строк карточки {istochnik} с размером 1 и текущим sha_koda: сначала `--run {istochnik}`")
    rynki, varianty, stroki = {}, [], []
    for n, r, op in zadachi:
        rynok = PR._rynok(op["tf"], rynki, dannye, puti)
        dni = dvizhok.poschitat(rynok, op)["dni"]
        itog = luchshij_razmer(dni, rynok["stavka"], dannye.OKNA["R"], rynok["bumagi"], op["strategiya"], pokaz)
        if itog is None:
            stroki.append((n, r["hash"], RE.chislo(r["R_mera"]), None, None))
            continue
        varianty.append({"nomer": SDVIG_NOMERA + n, "opisanie": {**op, "razmer": itog[0]}})
        stroki.append((n, r["hash"], RE.chislo(r["R_mera"]), itog[0], itog[1]))
    karta = {"v": 1, "kartochka": novaya, "krug": kart["krug"], "dopusk": DOPUSK_DVOJNIKA, "varianty": varianty}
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


def _poryadok(stroki):
    """По возрастанию `R_mera`; равенство — больший `R_sharpe_ew`, затем меньший номер; строки без меры не берутся."""
    def klyuch(r):
        sh = RE.chislo(r.get("R_sharpe_ew"))
        return (RE.chislo(r["R_mera"]), -sh if not math.isnan(sh) else math.inf, int(r["nomer"]))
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


def _otbor_strategii(kandidaty, otkrytye, maks, kesh, mod, puti):
    """Строки таблицы по одной стратегии: список словарей (взят / нет, наибольшая корреляция)."""
    vzyatye, itog = [], []
    for r in _poryadok(kandidaty):
        z = {"nomer": int(r["nomer"]), "nomer_v_kartochke": int(r["nomer_v_kartochke"]), "hash": r["hash"], "R_mera": RE.chislo(r["R_mera"]),
             "R_sharpe_ew": RE.chislo(r.get("R_sharpe_ew")), "korr": None, "vzyat": False, "prichina": ""}
        if len(vzyatye) >= maks:
            z["prichina"] = "лимит"
        else:
            ryad = _ryad(r, kesh, mod, puti)
            kk = [korrelyaciya(ryad, _ryad(x, kesh, mod, puti)) for x in vzyatye + otkrytye]
            z["korr"] = max(kk) if kk else None
            z["vzyat"] = z["korr"] is None or z["korr"] < POROG_KORR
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


def _tekst_kandidatov(kartochki, maks, po_s, chislo_otkrytyh):
    t = [f"Кандидаты к открытию: карточки {', '.join(kartochki)} (разработка, окно R; корреляция дневных рядов портфеля < "
         f"{_z(POROG_KORR, 1)}; не больше {maks} на стратегию)"]
    for s in ("S5", "S6"):
        t.append(f"{s}: открытых вариантов {chislo_otkrytyh[s]}; кандидатов в карточках {len(po_s[s])}")
        t.append(f"{'№ реестра':>9} {'№ карт.':>7} {'hash':<16} {'R_мера, %':>10} {'Шарп R':>7} {'макс. корр.':>11}  взят")
        for z in po_s[s]:
            t.append(f"{z['nomer']:>9} {z['nomer_v_kartochke']:>7} {z['hash']:<16} {_z(100 * z['R_mera'], 1):>10} "
                     f"{_z(z['R_sharpe_ew'], 2):>7} {_z(z['korr'], 3):>11}  " + ("взят" if z["vzyat"] else f"нет ({z['prichina']})"))
    return "\n".join(t) + "\n"


def kandidaty(kartochki, maks=MAKS_NA_STRATEGIYU, papka=PR.CEL, papka_kart=PR.KARTOCHKI, dannye=None, dvizhok=None, pokaz=None,
              variant=None, puti=None):
    """Отбор кандидатов к открытию (ничего не пишет). `kartochki` — имена карточек двойников. Возвращает {"tekst", "stroki": {S5: […], S6: […]}}."""
    dannye, dvizhok, pokaz, variant = PR._moduli(dannye, dvizhok, pokaz, variant)
    reestr, sha = RE.chitat(papka), dannye.sha_koda()
    vorota = RE.chitat_csv(Path(papka) / "vorota.csv")
    kesh, mod, po_s, otkr = {}, (dannye, dvizhok, pokaz, {}), {}, {}
    for s in ("S5", "S6"):
        kand = [r for r in reestr if r["kartochka"] in kartochki and r["sha_koda"] == sha and r["strategiya"] == s]
        otkr[s] = _otkrytye(reestr, vorota, s)
        po_s[s] = _otbor_strategii(kand, otkr[s], maks, kesh, mod, puti)
    return {"tekst": _tekst_kandidatov(kartochki, maks, po_s, {s: len(otkr[s]) for s in otkr}), "stroki": po_s}
