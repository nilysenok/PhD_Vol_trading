"""Ц6: устойчивость сдвигом параметров на шаг — команда `luchshij_c.py --ustoj <№ строки реестра>`.

ЭТО ПРОСМОТРЫ УСТОЙЧИВОСТИ, НЕ ОТКРЫТИЯ И НЕ ВАРИАНТЫ: сосед, оказавшийся лучше базы, вариантом не становится (в реестр не идёт).
Порядок (первый отказ останавливает; данных до шага 5 не читает): (1) в `cel/propuska_ustoj.csv` есть строка (`v, data, nomer, razreshil`) с
непустыми `data`, `razreshil`; (2) для `nomer` ещё нет строк в `cel/ustoj_prosmotry.csv`; (3) база открыта (`vorota.csv`), её `sha_koda` равен
текущему; (4) соседи построены (шаги — `SHAGI`), ни одного нет в замке; (5) строки замка всех соседей дописаны ДО чтения; (6) внутри
`dannye.vorota(...)` на каждого соседа — один раз `zagruzit("proverka")`, счёт каждого на R и на V; (7) строки дописаны в `ustoj_prosmotry.csv`.
Замок — общий `vorota_zamok.csv` (движок пускает настоящие данные проверки только под ним); Ц7а: строка замка соседа закрыта строкой
`ustoj_prosmotry.csv` с тем же хэшем (`c.py --check` не краснеет), замки коммитятся до чтения. `vorota.csv`, реестр, печать не пишутся."""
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

CEL = RE.CEL
SHAGI = {  # шаг одного сдвига; «значение ± шаг» (одно значение вниз и одно вверх), если не сказано иное
    "otkl_atr": 0.1, "filtr_obem": 0.5, "stop_atr": 0.5, "cel_atr": 0.5, "top_n": 1, "maks_barov": 1, "derzhat_dnej": 1, "filtr_shirina": 1,
    "stop_pct": 0.5, "predel_nochi": 1, "vyhod_okno": "целиком ± один бар вместе с vremya_vyhoda (ДОП3 раздел 6)",
    "ves_pervogo": 0.1, "vhod_s": "± 30 минут (если поле задано; Ц7а)",
    "vremya_vyhoda": "один бар таймфрейма (при выходе по времени)", "okno_vhoda": "один бар таймфрейма, отдельно начало и конец окна",
    "trend_sma / rynok_sma": "соседняя длина из 50, 100, 200 (если фильтр включён)", "urovni": "соседний уровень в порядке S2, S1, P, R1, R2",
    "razmer": "не сдвигается",
}
CHISLOVYE = ("otkl_atr", "filtr_obem", "stop_atr", "cel_atr", "top_n", "maks_barov", "derzhat_dnej", "filtr_shirina", "stop_pct", "predel_nochi")
CELYE_POLYA = ("top_n", "maks_barov", "derzhat_dnej", "filtr_shirina", "predel_nochi")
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
    return out


def sosedi(op, variant=None):
    """Допустимые соседи базы `op` (канонический словарь): [{parametr, kuda, opisanie, hash}] без повторов и без самой базы; сдвиг, дающий
    недопустимое описание (`normalizovat` отказал), отбрасывается. `razmer` не сдвигается."""
    if variant is None:
        import c_variant as variant
    bar = {"H1": 60, "M10": 10}[op["tf"]]
    hash_bazy, vidyeno, itog = variant.hash_opisaniya(op), set(), []
    kandidaty = [(p, k, {**op, **izm}) for p, k, izm in _sdvigi_pravila(op, bar)]
    vt = op.get("vtoroe")
    if vt:
        for p, k, izm in _sdvigi_pravila(vt["opisanie"], bar):
            kandidaty.append(("vtoroe." + p, k, dict(op, vtoroe={**vt, "opisanie": {**vt["opisanie"], **izm}})))
        for novoe in (round(vt["ves_pervogo"] - 0.1, 6), round(vt["ves_pervogo"] + 0.1, 6)):
            kandidaty.append(("vtoroe.ves_pervogo", f"{_n(vt['ves_pervogo'])}→{_n(novoe)}", dict(op, vtoroe={**vt, "ves_pervogo": novoe})))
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


def _proverit(nomer, papka, sha, variant):
    """Шаги (1)–(4): (строка vorota базы, описание базы, соседи); иначе OtkazOtkrytiya. Данные не читаются, замок не пишется."""
    if not _razreshenie(papka, nomer):
        raise VO.OtkazOtkrytiya(f"в {put_razresheniya(papka).name} нет строки разрешения дирижёра для строки реестра {nomer} (v, data, nomer, razreshil)")
    if any(r.get("nomer") == str(nomer) for r in RE.chitat_csv(put_prosmotrov(papka))):
        raise VO.OtkazOtkrytiya(f"для строки {nomer} просмотры устойчивости уже записаны; повтор запрещён, решает дирижёр")
    baza = next((v for v in RE.chitat_csv(VO.put_vorot(papka)) if v.get("nomer") == str(nomer)), None)
    if baza is None:
        raise VO.OtkazOtkrytiya(f"строка {nomer} не открывалась (нет в vorota.csv): устойчивость считается только для открытого варианта")
    if baza["sha_koda"] != sha:
        raise VO.OtkazOtkrytiya(f"sha_koda открытия {baza['sha_koda']!r} ≠ текущему {sha!r}: код менялся")
    r = next((x for x in RE.chitat(papka) if x["nomer"] == str(nomer)), None)
    if r is None or r["hash"] != baza["hash"]:
        raise VO.OtkazOtkrytiya(f"в реестре нет строки {nomer} с хэшем открытия")
    op = json.loads(r["opisanie"])
    ss = sosedi(op, variant)
    if not ss:
        raise VO.OtkazOtkrytiya("соседей нет (все сдвиги недопустимы)")
    zamok = {(z["strategiya"], z["hash"]) for z in RE.chitat_csv(VO.put_zamka(papka))}
    if any((op["strategiya"], s["hash"]) in zamok for s in ss):
        raise VO.OtkazOtkrytiya("замок соседа уже есть (прежний запуск начат): повтор запрещён, решает дирижёр")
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
