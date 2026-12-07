"""Ц6: устойчивость сдвигом параметров на шаг — команда `luchshij_c.py --ustoj <№ строки реестра>`.

ЭТО ПРОСМОТРЫ УСТОЙЧИВОСТИ, НЕ ОТКРЫТИЯ И НЕ ВАРИАНТЫ: сосед, оказавшийся лучше базы, вариантом не становится (в реестр не идёт).
Порядок (первый отказ останавливает; данных до шага 5 не читает): (1) в `cel/propuska_ustoj.csv` есть строка (`v, data, nomer, razreshil`) с
непустыми `data`, `razreshil`; (2) для `nomer` ещё нет строк в `cel/ustoj_prosmotry.csv`; (3) база открыта (`vorota.csv`), её `sha_koda` равен
текущему; (4) соседи построены (шаги — `SHAGI`), ни одного нет в замке; (5) строки замка всех соседей дописаны ДО чтения; (6) внутри
`dannye.vorota(...)` на каждого соседа — один раз `zagruzit("proverka")`, счёт каждого на R и на V; (7) строки дописаны в `ustoj_prosmotry.csv`.
Замок — общий `vorota_zamok.csv` (движок пускает настоящие данные проверки только под ним); Ц7а: строка замка соседа закрыта строкой
`ustoj_prosmotry.csv` с тем же хэшем (`c.py --check` не краснеет), замки коммитятся до чтения. `vorota.csv`, реестр, печать не пишутся.

Ц13е, режим соседей по выходу (ДОП4 раздел 8): `<№>` — строка реестра пары с ТЕКУЩИМ `sha_koda`, а пара открыта ДРУГИМ кодом (пара круга 8:
строки 274 и 310 открыты кодом без дивидендов). Порядок: (1) строка дирижёра с этим `nomer`; (2) для `nomer` нет просмотров; (3) пара открыта,
в `peresch.csv` есть строка `<хэш>@<sha8>`, в реестре есть строка пары с `sha_koda`, начинающимся на `<sha8>`, у которой столбцы R, R1, R2 и `R_mera`
равны строке `<№>` до 1e-6 (код пересчёта и текущий код дают на разработке одно) — иначе отказ; (4) только соседи выхода (`vremya_vyhoda`,
`vyhod_okno`, с `vtoroe.` или без); (5)–(7) как прежде. Данные до замка не читаются. Строки пишутся под `nomer` = `<№>`, `hash_bazy` = хэш пары."""
from __future__ import annotations

import contextlib
import copy
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_progon as PR  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_vorota as VO  # noqa: E402
import c_vorota_sverka as SV  # noqa: E402
import luchshij_c_portfel as PF  # noqa: E402

CEL = RE.CEL
SHAGI = {  # шаг одного сдвига; «значение ± шаг» (одно значение вниз и одно вверх), если не сказано иное
    "otkl_atr": 0.1, "filtr_obem": 0.5, "stop_atr": 0.5, "cel_atr": 0.5, "top_n": 1, "maks_barov": 1, "derzhat_dnej": 1, "filtr_shirina": 1,
    "stop_pct": 0.5, "predel_nochi": 1, "vyhod_okno": "целиком ± один бар вместе с vremya_vyhoda (ДОП3 раздел 6)",
    "ves_pervogo": 0.1, "vhod_s": "± 30 минут (если поле задано; Ц7а)",
    "vremya_vyhoda": "один бар таймфрейма (при выходе по времени)", "okno_vhoda": "один бар таймфрейма, отдельно начало и конец окна",
    "trend_sma / rynok_sma": "соседняя длина из 50, 100, 200 (если фильтр включён)", "urovni": "соседний уровень в порядке S2, S1, P, R1, R2",
    "razmer": "не сдвигается",
    # ДОП4 раздел 8 и раздел 12 (поля круга 11)
    "predel_ubytka_dnya_pct": 0.25, "propusk_indeks.porog_pct": 0.5, "propusk_indeks.rost_pct": 0.25,
    "propusk_pered_pereryvom": "g ± 1 в пределах 2…4",
    # ДОП5 раздел 7 (поля круга 12); `tf_sobytij` и `otbor_bumag.porog` не сдвигаются, `otbor_bumag.okno_mes = null` — тоже
    "otbor_bumag.okno_mes": 12, "otbor_bumag.top_k": 1, "otbor_bumag.shag": "месяц ↔ квартал ↔ полгода (соседний)",
    "ves_atr.dnej": 5, "chast_vyhod.cel_atr": 0.1, "chast_vyhod.dolya": 0.17,
}
SOSEDNIJ_SHAG = {"mesyac": ("kvartal",), "kvartal": ("mesyac", "polgoda"), "polgoda": ("kvartal",)}
SHAG_RU = {"mesyac": "месяц", "kvartal": "квартал", "polgoda": "полгода"}
CHISLOVYE = ("otkl_atr", "filtr_obem", "stop_atr", "cel_atr", "top_n", "maks_barov", "derzhat_dnej", "filtr_shirina", "stop_pct", "predel_nochi",
             "predel_ubytka_dnya_pct")
CELYE_POLYA = ("top_n", "maks_barov", "derzhat_dnej", "filtr_shirina", "predel_nochi")
VYHOD_SOSEDI = ("vremya_vyhoda", "vyhod_okno")  # соседи по выходу пары круга 8: `parametr` кончается на одно из имён (с `vtoroe.` или без)
KOLONKI_SVERKI_R = tuple(f"{w}_{k}" for w in ("R", "R1", "R2") for k in RE.POKAZ9) + ("R_mera",)
SHAG_VHOD_S = 30  # минут: сдвиг поля `vhod_s` (отложенный вход) вниз и вверх
SMA = (50, 100, 200)
URAVNI = ("S3", "S2", "S1", "P", "R1", "R2", "R3")  # ДОП3 раздел 2: семь уровней (прежние пять — подпоследовательность)
POKAZ6 = ("sharpe_ew", "dohodnost_pct", "ekspoziciya_pct", "sdelok_vhodov_v_god", "prosadka_pct", "dolya_pribylnyh_dnej_pct")
KOLONKI = (["v", "vremya", "nomer", "strategiya", "hash", "hash_bazy", "parametr", "kuda"] + [f"R_{k}" for k in POKAZ6] + [f"V_{k}" for k in POKAZ6]
           + ["R_n_dnej", "V_n_dnej", "R_mera", "V_mera", "oshibka"])
KOLONKI_RAZRESHENIYA = ["v", "data", "nomer", "razreshil"]
CELYE = {"v", "nomer", "R_n_dnej", "V_n_dnej"}


def put_prosmotrov(papka=CEL):
    return Path(papka) / "ustoj_prosmotry.csv"


def put_razresheniya(papka=CEL):
    return Path(papka) / "propuska_ustoj.csv"


def _n(x):
    return f"{x:g}".replace(".", ",")


def _vremya_sdvig(t, minut):
    """'ЧЧ:ММ' + минуты → 'ЧЧ:ММ' в пределах суток; вышло за сутки — None."""
    m = int(t[:2]) * 60 + int(t[3:]) + minut
    return f"{m // 60:02d}:{m % 60:02d}" if 0 <= m < 24 * 60 else None


def _sdvigi_c11(d):
    """Шаги полей круга 11 (ДОП4 раздел 8 и 12): `porog_pct` ± 0,5 и `rost_pct` ± 0,25 внутри `propusk_indeks`, g ± 1 в пределах 2…4.
    Выход за пределы поля или `porog_pct` ≥ `rost_pct` отбросит `sosedi` (отказ `normalizovat`)."""
    out, pi = [], d.get("propusk_indeks")
    for k in ("porog_pct", "rost_pct"):
        for novoe in ((round(pi[k] - SHAGI[f"propusk_indeks.{k}"], 6), round(pi[k] + SHAGI[f"propusk_indeks.{k}"], 6)) if pi and k in pi else ()):
            out.append((f"propusk_indeks.{k}", f"{_n(pi[k])}→{_n(novoe)}", {"propusk_indeks": {**pi, k: novoe}}))
    g = d.get("propusk_pered_pereryvom")
    for novoe in ((g - 1, g + 1) if g else ()):
        if 2 <= novoe <= 4:
            out.append(("propusk_pered_pereryvom", f"{g}→{novoe}", {"propusk_pered_pereryvom": novoe}))
    return out


def _sdvigi_c12(d):
    """Шаги полей круга 12 (ДОП5 раздел 7): окно отбора ± 12 мес. (`null` не сдвигается), `top_k` ± 1, шаг отбора — на соседний, `dnej` ± 5,
    `cel_atr` ± 0,1, `dolya` ± 0,17; выход за пределы поля отбросит `sosedi` (отказ `normalizovat`)."""
    out, ob, ve, ch = [], d.get("otbor_bumag"), d.get("ves_atr"), d.get("chast_vyhod")
    if ob:
        for k, shag in (("okno_mes", SHAGI["otbor_bumag.okno_mes"]), ("top_k", SHAGI["otbor_bumag.top_k"])):
            if ob.get(k) is not None:
                out += [(f"otbor_bumag.{k}", f"{_n(ob[k])}→{_n(n)}", {"otbor_bumag": {**ob, k: n}}) for n in (ob[k] - shag, ob[k] + shag)]
        out += [("otbor_bumag.shag", f"{SHAG_RU[ob['shag']]}→{SHAG_RU[n]}", {"otbor_bumag": {**ob, "shag": n}}) for n in SOSEDNIJ_SHAG[ob["shag"]]]
    if ve:
        out += [("ves_atr.dnej", f"{ve['dnej']}→{n}", {"ves_atr": {**ve, "dnej": n}}) for n in (ve["dnej"] - 5, ve["dnej"] + 5)]
    for k in ("cel_atr", "dolya"):
        if ch:
            out += [(f"chast_vyhod.{k}", f"{_n(ch[k])}→{_n(n)}", {"chast_vyhod": {**ch, k: n}})
                    for n in (round(ch[k] - SHAGI[f"chast_vyhod.{k}"], 6), round(ch[k] + SHAGI[f"chast_vyhod.{k}"], 6))]
    return out


def _sdvigi_pravila(d, bar):
    """[(поле, подпись «было→стало», {поле: новое значение})] для одного словаря правила (база или `vtoroe.opisanie`)."""
    out = []
    for p in CHISLOVYE:
        x = d.get(p)
        if x is None:
            continue
        shag = SHAGI[p]
        for novoe in (x - shag, x + shag):
            novoe = int(round(novoe)) if p in CELYE_POLYA else round(novoe, 6)
            out.append((p, f"{_n(x)}→{_n(novoe)}", {p: novoe}))
    okno = d.get("vyhod_okno")
    for dm in (-bar, bar) if okno else ():  # окно целиком вместе с временем выхода (= его началу): «ЧЧ:ММ» у обоих концов
        a, b = _vremya_sdvig(okno[0], dm), _vremya_sdvig(okno[1], dm)
        if a and b:
            out.append(("vyhod_okno", f"{okno[0]}–{okno[1]}→{a}–{b}", {"vyhod_okno": [a, b], "vremya_vyhoda": a}))
    if d.get("vremya_vyhoda") and (not d.get("perenos") or d.get("derzhat_dnej")):
        for dm in (-bar, bar):
            t = _vremya_sdvig(d["vremya_vyhoda"], dm)
            if t:
                out.append(("vremya_vyhoda", f"{d['vremya_vyhoda']}→{t}", {"vremya_vyhoda": t}))
    for dm in (-SHAG_VHOD_S, SHAG_VHOD_S):
        t = _vremya_sdvig(d["vhod_s"], dm) if d.get("vhod_s") else None
        if t:
            out.append(("vhod_s", f"{d['vhod_s']}→{t}", {"vhod_s": t}))
    a, b = d["okno_vhoda"]
    for dm in (-bar, bar):
        ta, tb = _vremya_sdvig(a, dm), _vremya_sdvig(b, dm)
        if ta:
            out.append(("okno_vhoda[0]", f"{a}→{ta}", {"okno_vhoda": [ta, b]}))
        if tb:
            out.append(("okno_vhoda[1]", f"{b}→{tb}", {"okno_vhoda": [a, tb]}))
    for flt, sma in (("filtr_trend", "trend_sma"), ("filtr_rynok", "rynok_sma")):
        if d.get(flt):
            i = SMA.index(d[sma])
            out += [(sma, f"{d[sma]}→{SMA[j]}", {sma: SMA[j]}) for j in (i - 1, i + 1) if 0 <= j < len(SMA)]
    if d.get("urovni"):
        for u in d["urovni"]:
            i = URAVNI.index(u)
            for j in (i - 1, i + 1):
                if 0 <= j < len(URAVNI) and URAVNI[j] not in d["urovni"]:
                    nov = sorted((URAVNI[j] if x == u else x for x in d["urovni"]), key=URAVNI.index)  # канонический порядок семи уровней
                    out.append(("urovni", f"{u}→{URAVNI[j]}", {"urovni": nov}))
    return out + _sdvigi_c11(d) + _sdvigi_c12(d)


def sdvigi_opisaniya(op, bar):
    """[(parametr, подпись «было→стало», полное описание)] для одного описания без `portfel`: правила базы, `vtoroe.` и `vtoroe.ves_pervogo`."""
    kandidaty = [(p, k, {**op, **izm}) for p, k, izm in _sdvigi_pravila(op, bar)]
    vt = op.get("vtoroe")
    if vt:
        for p, k, izm in _sdvigi_pravila(vt["opisanie"], bar):
            kandidaty.append(("vtoroe." + p, k, dict(op, vtoroe={**vt, "opisanie": {**vt["opisanie"], **izm}})))
        for novoe in (round(vt["ves_pervogo"] - 0.1, 6), round(vt["ves_pervogo"] + 0.1, 6)):
            kandidaty.append(("vtoroe.ves_pervogo", f"{_n(vt['ves_pervogo'])}→{_n(novoe)}", dict(op, vtoroe={**vt, "ves_pervogo": novoe})))
    return kandidaty


def sosedi(op, variant=None):
    """Допустимые соседи базы `op` (канонический словарь): [{parametr, kuda, opisanie, hash}] без повторов и без самой базы; сдвиг, дающий
    недопустимое описание (`normalizovat` отказал), отбрасывается. `razmer` не сдвигается. Портфель (`portfel`) — сдвиг всего портфеля
    (`luchshij_c_portfel.sosedi`, ДОП6 раздел 6)."""
    if variant is None:
        import c_variant as variant
    if op.get("portfel") is not None:
        return PF.sosedi(op, variant, sdvigi_opisaniya)
    bar = {"H1": 60, "M10": 10}[op["tf"]]
    hash_bazy, vidyeno, itog = variant.hash_opisaniya(op), set(), []
    kandidaty = sdvigi_opisaniya(op, bar)
    for p, k, nov in kandidaty:
        try:
            h = variant.hash_opisaniya(copy.deepcopy(nov))
            kan = variant.normalizovat(copy.deepcopy(nov))
        except ValueError:
            continue
        if h != hash_bazy and h not in vidyeno:
            vidyeno.add(h)
            itog.append({"parametr": p, "kuda": k, "opisanie": kan, "hash": h})
    return itog


def _razreshenie(papka, nomer):
    return [r for r in RE.chitat_csv(put_razresheniya(papka)) if r.get("nomer") == str(nomer) and (r.get("data") or "").strip()
            and (r.get("razreshil") or "").strip()]


def _tekushchij_kod_pary(nomer, stroki, vorota, sha):
    """Строка реестра `nomer`, если это строка пары с текущим `sha_koda`, а пара открыта (есть в `vorota.csv`) ТОЛЬКО другим кодом; иначе None."""
    r = next((x for x in stroki if x["nomer"] == str(nomer)), None)
    otkr = [v for v in vorota if r and (v.get("strategiya"), v.get("hash")) == (r["strategiya"], r["hash"])]
    return r if r and r["sha_koda"] == sha and otkr and all(v.get("sha_koda") != sha for v in otkr) else None


def _sverka_R(a, b):
    """Столбцы R, R1, R2 и `R_mera` двух строк реестра равны до 1e-6 (код пересчёта и текущий код дают на разработке одно)."""
    return all(RE.ravny(a.get(k), b.get(k)) for k in KOLONKI_SVERKI_R)


def _baza_peresch(r, papka, stroki):
    """Шаг (3) нового режима: в `peresch.csv` есть строка пары `<хэш>@<sha8>` и в реестре есть строка пары с `sha_koda` на `<sha8>`, равная
    строке `r` по столбцам R; иначе отказ. Возвращает sha8 (последнего подходящего пересчёта)."""
    pere = [p for p in RE.chitat_csv(SV.put_peresch(papka)) if p.get("strategiya") == r["strategiya"] and p.get("hash", "").startswith(r["hash"] + "@")]
    if not pere:
        raise VO.OtkazOtkrytiya(f"в {SV.put_peresch(papka).name} нет строки пары {r['strategiya']} {r['hash']}@<sha8>: пара открыта кодом, не равным текущему "
                                f"sha_koda, — сначала пересчёт-просмотр базы (luchshij_c_peresch.py)")
    sha8 = [s8 for s8 in (p["hash"].split("@", 1)[1] for p in pere) if s8 and any(
        x["strategiya"] == r["strategiya"] and x["hash"] == r["hash"] and x["sha_koda"].startswith(s8) and _sverka_R(x, r) for x in stroki)]
    if not sha8:
        raise VO.OtkazOtkrytiya(f"столбцы R, R1, R2 и R_mera строки реестра пары с кодом пересчёта не равны строке {r['nomer']} (sha_koda текущий): "
                                f"сначала пересчёт-просмотр базы текущим кодом")
    return sha8[-1]


def _soseda_net_v_zamke(papka, op, ss):
    """Ни один сосед не в замке (прежний запуск начат) — иначе отказ."""
    zamok = {(z["strategiya"], z["hash"]) for z in RE.chitat_csv(VO.put_zamka(papka))}
    if any((op["strategiya"], s["hash"]) in zamok for s in ss):
        raise VO.OtkazOtkrytiya("замок соседа уже есть (прежний запуск начат): повтор запрещён, решает дирижёр")


def _proverit_vyhod(r, papka, stroki, variant):
    """Шаги (3)–(4) нового режима (пара открыта другим кодом): (описание, только соседи выхода); данные не читаются."""
    _baza_peresch(r, papka, stroki)
    op = json.loads(r["opisanie"])
    if variant.hash_opisaniya(variant.normalizovat(copy.deepcopy(op))) != r["hash"]:
        raise VO.OtkazOtkrytiya(f"хэш описания строки {r['nomer']} не равен записанному ({r['hash']})")
    ss = [s for s in sosedi(op, variant) if s["parametr"].endswith(VYHOD_SOSEDI)]
    if not ss:
        raise VO.OtkazOtkrytiya("соседей выхода нет (все сдвиги недопустимы)")
    return op, ss


def _proverit(nomer, papka, sha, variant):
    """Шаги (1)–(4): (строка с хэшем базы, описание базы, соседи); иначе OtkazOtkrytiya. Данные не читаются, замок не пишется. Пара, открытая
    другим кодом, при `nomer` — строке пары с текущим кодом: только соседи выхода (ДОП4 раздел 8); иначе — прежний режим (все соседи)."""
    if not _razreshenie(papka, nomer):
        raise VO.OtkazOtkrytiya(f"в {put_razresheniya(papka).name} нет строки разрешения дирижёра для строки реестра {nomer} (v, data, nomer, razreshil)")
    if any(r.get("nomer") == str(nomer) for r in RE.chitat_csv(put_prosmotrov(papka))):
        raise VO.OtkazOtkrytiya(f"для строки {nomer} просмотры устойчивости уже записаны; повтор запрещён, решает дирижёр")
    vorota, stroki = RE.chitat_csv(VO.put_vorot(papka)), RE.chitat(papka)
    r = _tekushchij_kod_pary(nomer, stroki, vorota, sha)
    if r is not None:
        op, ss = _proverit_vyhod(r, papka, stroki, variant)
        _soseda_net_v_zamke(papka, op, ss)
        return {"hash": r["hash"]}, op, ss
    baza = next((v for v in vorota if v.get("nomer") == str(nomer)), None)
    if baza is None:
        raise VO.OtkazOtkrytiya(f"строка {nomer} не открывалась (нет в vorota.csv): устойчивость считается только для открытого варианта")
    if baza["sha_koda"] != sha:
        raise VO.OtkazOtkrytiya(f"sha_koda открытия {baza['sha_koda']!r} ≠ текущему {sha!r}: код менялся")
    r = next((x for x in stroki if x["nomer"] == str(nomer)), None)
    if r is None or r["hash"] != baza["hash"]:
        raise VO.OtkazOtkrytiya(f"в реестре нет строки {nomer} с хэшем открытия")
    op = json.loads(r["opisanie"])
    ss = sosedi(op, variant)
    if not ss:
        raise VO.OtkazOtkrytiya("соседей нет (все сдвиги недопустимы)")
    _soseda_net_v_zamke(papka, op, ss)
    return baza, op, ss


def _stroka(now, nomer, op, hash_bazy, s, pok, mera):
    z = {"v": 1, "vremya": now, "nomer": nomer, "strategiya": op["strategiya"], "hash": s["hash"], "hash_bazy": hash_bazy,
         "parametr": s["parametr"], "kuda": s["kuda"], "oshibka": pok.get("oshibka", "")}
    for w in ("R", "V"):
        if w in pok:
            z.update({f"{w}_{k}": pok[w][k] for k in POKAZ6})
            z[f"{w}_n_dnej"], z[f"{w}_mera"] = pok[w]["n_dnej"], mera[w]
    return z


def _schet_sosedej(rynok, ss, op, dvizhok, pokaz, okna):
    """{hash: ({R, V} показатели | {oshibka}, {R, V} меры)} — каждый сосед на R и V одного `rynok` (в пределах открытых ворот)."""
    out = {}
    for s in ss:
        try:
            rez = dvizhok.poschitat(rynok, s["opisanie"])
            pok = {w: pokaz.pokazateli(rez["dni"], rynok["stavka"], okna[w], rynok["bumagi"]) for w in ("R", "V")}
            out[s["hash"]] = (pok, {w: pokaz.mera(op["strategiya"], pok[w]) for w in pok})
        except Exception as e:  # noqa: BLE001 — сбой одного соседа не отменяет остальных, записывается в строку
            out[s["hash"]] = ({"oshibka": f"{type(e).__name__}: {e}"[:200]}, {})
    return out


def ustoj(nomer, papka=CEL, dannye=None, dvizhok=None, pokaz=None, variant=None, puti=None, now=None, kommit=None):
    """Просмотры устойчивости для открытой строки реестра `nomer`; возвращает записанные строки (словари `KOLONKI`). Отказ — `SystemExit(2)`.
    Ц7а: замки соседей коммитятся ДО чтения (`kommit(файлы, текст)` → (успех, текст); по умолчанию git; неудача — отказ до чтения)."""
    if dannye is None and puti is None and Path(papka).resolve() != Path(CEL).resolve():
        raise VO.OtkazOtkrytiya("чужой каталог cel при настоящих путях данных (подмена каталога — только вместе с подменой путей данных)")
    dannye, dvizhok, pokaz, variant = PR._moduli(dannye, dvizhok, pokaz, variant)
    papka = Path(papka)
    kommit = kommit or VO.kommit_po_umolchaniyu(papka)
    baza, op, ss = _proverit(nomer, papka, dannye.sha_koda(), variant)
    t0 = (now or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
    for s in ss:  # шаг 5: замки всех соседей — до чтения данных
        VO._dopisat_csv(VO.put_zamka(papka), VO.KOLONKI_ZAMKA, {"v": 1, "vremya": t0, "nomer": nomer, "strategiya": op["strategiya"], "hash": s["hash"]})
    ok, tekst = kommit([VO.put_zamka(papka)], f"lock: ustoj {nomer} {op['strategiya']} {baza['hash']} ({len(ss)} соседей)")
    if not ok:
        raise VO.OtkazOtkrytiya(f"замки соседей записаны, но не закоммичены ({tekst}); данные проверки не читались, решает дирижёр")
    with contextlib.ExitStack() as st:  # шаг 6
        for s in ss:
            st.enter_context(dannye.vorota(op["strategiya"], s["hash"], put_zamka=VO.put_zamka(papka), put_vorot=put_prosmotrov(papka)))
        rynok = dannye.zagruzit("proverka", op["tf"], kesh=False, puti=puti)
        schet = _schet_sosedej(rynok, ss, op, dvizhok, pokaz, {w: dannye.OKNA[w] for w in ("R", "V")})
    stroki = [_stroka(t0, nomer, op, baza["hash"], s, *schet[s["hash"]]) for s in ss]
    for z in stroki:  # шаг 7
        _dopisat(papka, z)
    ok, tekst = kommit([put_prosmotrov(papka)], f"ustoj {nomer} result: {op['strategiya']} {baza['hash']}")
    if not ok:  # результат записан и сверяется `--check`: не закоммичен — предупреждение, не отказ
        print(f"предупреждение: просмотры устойчивости записаны, но не закоммичены ({tekst})", file=sys.stderr)
    return stroki


def _dopisat(papka, stroka):
    put = put_prosmotrov(papka)
    novyj = not put.exists() or put.stat().st_size == 0
    with open(put, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, KOLONKI, lineterminator="\n")
        if novyj:
            w.writeheader()
        w.writerow({k: RE.fmt(k, stroka.get(k), CELYE) for k in KOLONKI})


def svodka_sosedej(stroki, sharpe_bazy):
    """(число, доля Шарпа V > 0, доля с тем же знаком Шарпа V, что у базы) по строкам без ошибки; нет строк — (0, nan, nan)."""
    v = [RE.chislo(r.get("V_sharpe_ew")) for r in stroki]
    v = [x for x in v if x == x]
    if not v:
        return 0, float("nan"), float("nan")
    znak = 1 if sharpe_bazy > 0 else (-1 if sharpe_bazy < 0 else 0)
    return len(v), sum(1 for x in v if x > 0) / len(v), sum(1 for x in v if (1 if x > 0 else (-1 if x < 0 else 0)) == znak) / len(v)
