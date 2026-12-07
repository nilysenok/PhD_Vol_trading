"""Ц6: пакет «для лучшего варианта» (правила для раздела 2.3, 17 бумаг, Шарп по годам, устойчивость) — отдельный вход, `c.py` не меняется.

  python3 scripts/diap/luchshij_c.py --luchshij            собрать cel/luchshij.md и cel/luchshij_*.csv (только сохранённые открытия и разработка)
  python3 scripts/diap/luchshij_c.py --luchshij --check    пересобрать без записи и сверить с файлами (код 0/1)
  python3 scripts/diap/luchshij_c.py --ustoj <№ реестра>   сдвиг параметров на шаг через ворота (по строке дирижёра в cel/propuska_ustoj.csv)
Лучшая пара — константа: среди открытых вариантов S5 и S6 наименьшая `R_mera` (`c_otchet.vybor`). Сырые бары 2022+ не читаются: проверка — по
`cel/vorota/<№>/`, разработка — режим `razrabotka` (≤ 30.12.2021). Имена вне маски `c_*.py`: `sha_koda()` движка не меняется."""
from __future__ import annotations

import argparse
import csv
import io
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_otchet as OT  # noqa: E402
import c_pokazateli as PK  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_vorota as VO  # noqa: E402
import luchshij_c_tablicy as TB  # noqa: E402
import luchshij_c_tekst as TX  # noqa: E402
import luchshij_c_ustoj as US  # noqa: E402

CEL = RE.CEL
SHAPKA_USTOJ = ("Сдвиг параметров на шаг — ПРОСМОТРЫ УСТОЙЧИВОСТИ, не открытия и не варианты: сосед, оказавшийся лучше базы, вариантом не становится "
                "(в реестр не идёт, на проверку не выносится).")


class ErrorSborki(Exception):
    """Сверка «среднее по 17» (или Шарпа) с `vorota.csv`/`reestr.csv` не сошлась, либо нет открытого варианта."""


def _csv_text(kolonki, stroki):
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(kolonki)
    for r in stroki:
        w.writerow([RE.fmt(k, r.get(k), {"v", "vhodov", "dnej_v_pozicii", "n_dnej"}) for k in kolonki])
    return f.getvalue()


def _pok(r, okno):
    return {k: RE.chislo(r.get(f"{okno}_{k}")) for k in RE.POKAZ9}


def _sverit(imya, sred, pokaz_dni, stroka_csv, okno, sverki):
    """Пять средних «среднее по 17» против показателей, пересчитанных из дней, и против строки csv; Шарп — против строки csv."""
    _, ok1 = TB.sverka_srednego(sred, pokaz_dni)
    itog, ok2 = TB.sverka_srednego(sred, {k: stroka_csv.get(f"{okno}_{k}") for k in TB.SVERKA_KLYUCHI})
    ok3 = RE.ravny(stroka_csv.get(f"{okno}_sharpe_ew"), RE.fmt("x", pokaz_dni["sharpe_ew"]))
    dm = max(v[2] for v in itog.values())
    sverki.append(f"сверка {imya}: среднее по 17 = строка csv (макс. расхождение {dm:.1e}), Шарп = csv — " + ("ок" if ok1 and ok2 and ok3 else "РАСХОЖДЕНИЕ"))
    if not (ok1 and ok2 and ok3):
        raise ErrorSborki(sverki[-1])


def _dsr(reestr, vorota, ustoj_stroki, s, lo, vo, dannye, prosm):
    """(DSR на разработке, N_R, DSR на проверке, N_V): N разработки = разные хэши Ц + прежние + просмотры `prosmotry_*.csv` (`prosm`); проверки —
    открытия стратегии + просмотры устойчивости. Дисперсия — дневных Шарпов строк (разработка: строки Ц; проверка: открытые и соседи)."""
    LR, LV = OT._L(dannye.OKNA["R"]), OT._L(dannye.OKNA["V"])
    sd = [OT._den(OT._pok(x, "R"), LR) for x in OT._unikalnye(reestr) if x["strategiya"] == s]
    nR = len(sd) + dannye.PREZHNIE_POPYTKI[s] + prosm.get(s, 0)
    dr = PK.dsr(OT._den(OT._pok(lo, "R"), LR), _pok(lo, "R")["n_dnej"], RE.chislo(lo.get("R_skos")), RE.chislo(lo.get("R_kurtosis")), nR,
                statistics.variance(sd)) if len(sd) > 1 and not any(math.isnan(x) for x in sd) else math.nan
    po_nomeru = {r["nomer"]: r for r in reestr}
    otkr = OT._unikalnye([v for v in vorota if v["strategiya"] == s and v["nomer"] in po_nomeru])
    sv = [OT._den(OT._pok(x, "V"), LV) for x in otkr]
    ust = [r for r in ustoj_stroki if r["strategiya"] == s]
    sv += [x for x in (OT._den({"sharpe_ew": RE.chislo(r["V_sharpe_ew"]), "n_dnej": RE.chislo(r["V_n_dnej"])}, LV) for r in ust) if not math.isnan(x)]
    nV = len(otkr) + len(ust)
    disp = statistics.variance(sv) if len(sv) > 1 else 0.0
    dv = PK.dsr(OT._den(OT._pok(vo, "V"), LV), _pok(vo, "V")["n_dnej"], RE.chislo(vo.get("V_skos")), RE.chislo(vo.get("V_kurtosis")), nV, disp)
    return dr, nR, dv, nV


def _tablicy_csv(s, pbR, srR, pbV, srV, gR, gV, itR, itV, bez, boot, vk, sp):
    bum = []
    for okno, pb, sr in (("R", pbR, srR), ("V", pbV, srV)):
        for t, r in pb.iterrows():
            bum.append({"v": 1, "okno": okno, "ticker": t, **{k: r[k] for k in list(TB.KOL_BUMAG) + ["vhodov", "dnej_v_pozicii"]}})
        bum.append({"v": 1, "okno": okno, "ticker": "srednee", **{k: sr[k] for k in list(TB.KOL_BUMAG) + ["vhodov", "dnej_v_pozicii"]}})
    gody = [{"v": 1, "okno": "R" if m["god"] <= 2021 else "V", "period": str(m["god"]), **m} for m in gR + gV]
    gody += [{"v": 1, "okno": "R", "period": "2015-2021 в год", **itR}, {"v": 1, "okno": "V", "period": "2022-2026 в год", **itV}]
    ust = [{"v": 1, "gruppa": "bez_bumagi", "imya": t, "pokazatel": k, "znachenie": x} for t, sh, m, d in bez
           for k, x in (("sharpe_ew", sh), ("mera", m), ("dohodnost_pct", d))]
    ust += [{"v": 1, "gruppa": "butstrap_" + im, "imya": "-", "pokazatel": k, "znachenie": x} for im, b in boot.items() for k, x in b.items()]
    ust += [{"v": 1, "gruppa": "vklad_sdelok", "imya": "-", "pokazatel": k, "znachenie": x} for k, x in vk.items()]
    ust += [{"v": 1, "gruppa": "spravochno", "imya": "-", "pokazatel": k, "znachenie": x} for k, x in sp.items()]
    return {f"luchshij_{s}_bumagi.csv": _csv_text(["v", "okno", "ticker"] + list(TB.KOL_BUMAG) + ["vhodov", "dnej_v_pozicii"], bum),
            f"luchshij_{s}_gody.csv": _csv_text(["v", "okno", "period", "n_dnej", "sharpe_ew", "dohodnost_pct", "vhodov"], gody),
            f"luchshij_{s}_ustojchivost.csv": _csv_text(["v", "gruppa", "imya", "pokazatel", "znachenie"], ust)}


def _chisla_strategii(s, lo, vo, papka, dannye, dvizhok, variant, stavka, puti):
    """Все числа одной стратегии: словарь для текста и csv. Бары не читаются (кроме разработки)."""
    dniV, sdelki, op = TB.zagruzit_otkrytie(vo["nomer_otkrytiya"], papka)
    if variant.hash_opisaniya(op) != vo["hash"]:
        raise ErrorSborki(f"{s}: хэш описания в vorota/{vo['nomer_otkrytiya']}/opisanie.json не равен vorota.csv")
    dniR, bumagi = TB.dni_razrabotki(op, dannye, dvizhok, puti)
    oR, oV = dannye.OKNA["R"], dannye.OKNA["V"]
    pbV, srV = TB.tablica_bumag(dniV, oV, bumagi)
    pbR, srR = TB.tablica_bumag(dniR, oR, bumagi)
    sverki = []
    _sverit(f"{s} V", srV, PK.pokazateli(dniV, stavka, oV, bumagi), vo, "V", sverki)
    _sverit(f"{s} R", srR, PK.pokazateli(dniR, stavka, oR, bumagi), lo, "R", sverki)
    total, exc, L = TB.ryad_dlya_butstrapa(dniV, stavka, oV, bumagi)
    rez = {"s": s, "op": op, "lo": lo, "vo": vo, "pbV": pbV, "srV": srV, "pbR": pbR, "srR": srR, "sverki": sverki,
           "gR": TB.sharpe_po_godam(dniR, stavka, oR, bumagi, TB.GODY_R), "gV": TB.sharpe_po_godam(dniV, stavka, oV, bumagi, TB.GODY_V + (2026,)),
           "bez": TB.bez_bumag(dniV, stavka, oV, bumagi, s), "boot": TB.butstrap(total, exc, L, TB.SEED),
           "vk": TB.vklad_sdelok(sdelki, dniV, stavka, oV, bumagi),
           "sp": TB.spravochno(dniV, stavka, oV, bumagi, RE.chislo(vo.get("V_sharpe_ew_ryad_dissertacii")))}
    for im, d, ok in (("itR", dniR, oR), ("itV", dniV, oV)):
        p = PK.pokazateli(d, stavka, ok, bumagi)
        rez[im] = {"sharpe_ew": p["sharpe_ew"], "dohodnost_pct": p["dohodnost_pct"], "vhodov": p["vhodov"], "n_dnej": p["n_dnej"]}
    return rez


def _peresch(peresch, lo):
    """Строка пересчёта-просмотра `peresch.csv` варианта (хэш@sha_koda[:8] строки реестра) или None."""
    kl = f"{lo['hash']}@{lo['sha_koda'][:8]}"
    nashli = [r for r in peresch if r["strategiya"] == lo["strategiya"] and r["hash"] == kl]
    return nashli[-1] if nashli else None


def _stroki_peresch(c):
    """Пометки кода: числа проверки открытия прежним кодом — «без див.», рядом пересчёт-просмотр «с див.»."""
    s, lo, vo, pe = c["s"], c["lo"], c["vo"], c["pere"]
    staryj = OT.bez_dividendov(vo, c["bd"])  # одно правило с отчётом: sha_koda открытия — из множества открытий 1–16
    razr = f"разработка — строка реестра {lo['nomer']} (повтор текущим кодом)"
    kod = f"открытие № {vo['nomer_otkrytiya']} (строка реестра {vo['nomer']}), код {str(vo.get('sha_koda'))[:8]}"
    t = [f"Числа проверки V — {kod}, БЕЗ дивидендов; {razr}, с дивидендами, вход перед отсечкой запрещён." if staryj
         else f"Числа проверки V — {kod}, с дивидендами (вход перед отсечкой запрещён); {razr}.", ""]
    if staryj:
        if pe is None:
            return t + ["Пересчёта-просмотра с дивидендами в `cel/peresch.csv` нет.", ""]
        p = _pok(pe, "V")
        t += [f"Тот же вариант с дивидендами (просмотр, не открытие; `cel/peresch.csv`, строка {pe['nomer']}):", "```",
              TX.stroka(f"Шарп {TX.z(p['sharpe_ew'])}; мера, %: {TX.z(100 * PK.mera(s, p), 1)}"), "```", ""]
    return t


def _blok_md(c, dsr):
    """Строки раздела md одной стратегии."""
    s, lo, vo, op = c["s"], c["lo"], c["vo"], c["op"]
    pok = {"R": _pok(lo, "R"), "V": _pok(vo, "V"), "V25": _pok(vo, "V25")}
    ots = {w: PK.otstavaniya(s, pok[w]) for w in pok}
    mery = {w: PK.mera(s, pok[w]) for w in pok}
    vk, sp, bz = c["vk"], c["sp"], sorted(c["bez"], key=lambda t: t[1])
    dr, nR, dv, nV = dsr
    t = [f"## {s}: вариант хэш {lo['hash']}, открытие № {vo['nomer_otkrytiya']} (строка реестра {vo['nomer']}, {op['tf']})", "", "### 1. Правила словами (заготовка для 2.3)", ""]
    t += _stroki_peresch(c) + TX.pravila_slovami(op) + ["", "### 2. Таблица 17 бумаг", "", "Проверка V, 03.01.2022–03.02.2026 (доходность и сделки — в год, сумма — за период):", "```"]
    t += TX.tablica_bumag(c["pbV"], c["srV"]) + ["```", "Разработка R, 2015–2021:", "```"] + TX.tablica_bumag(c["pbR"], c["srR"]) + ["```", ""]
    t += c["sverki"] + ["", "### 3. Шарп по годам", "", "Срез общего ряда портфеля по календарному году, шкала √(n/L). Дох. — Σ ряда за срез; *янв–фев 2026: "
                        "мало дней, только смотреть, не год.", "```"] + TX.tablica_godov(c["gR"], c["gV"], c["itR"], c["itV"]) + ["```"]
    t += [""]
    t += ["### 4. Итог: шесть показателей, отставания, мера", "```"] + TX.tablica_itoga(pok, ots, mery) + ["```"]
    t += [TX.stroka(f"DSR разр.: {TX.z(dr)} (N = {nR}); DSR пров.: {TX.z(dv)} (N = {nV})"), ""]
    t += ["### 5. Устойчивость на проверке V (по сохранённым файлам)", "", "Без каждой бумаги (ряд обнулён, делитель 17); минимум Шарпа — "
          f"{bz[0][0]} {TX.z(bz[0][1])}, максимум — {bz[-1][0]} {TX.z(bz[-1][1])}:", "```"] + TX.tablica_bez_bumag(c["bez"]) + ["```", ""]
    t += [f"Бутстрап дневного ряда портфеля: {TB.POVTOROV} повторов, зерно {TB.SEED}; блоки — стационарные, средняя длина {TB.SREDNYAYA_DLINA_BLOKA} дней:", "```"]
    t += TX.tablica_butstrapa(c["boot"]) + ["```", ""]
    t += _tekst_vklada(vk, sp)
    return t


def _tekst_vklada(vk, sp):
    t = ["Вклад сделок (результат сделки снят в день её выхода — приближение: точное снятие требует цен баров):"]
    t += [f"- сделок {vk['sdelok']}; 1 % лучших ({vk['k1']}) дают {TX.z(100 * vk['dolya_1'], 1)} % суммы, 5 % лучших ({vk['k5']}) — {TX.z(100 * vk['dolya_5'], 1)} %"
          + ("" if not math.isnan(vk["dolya_1"]) else " (сумма результатов ≤ 0, долю не считаем)"),
          f"- Шарп без лучшей сделки {TX.z(vk['sharpe_bez_luchshej'])}; без лучших 1 % {TX.z(vk['sharpe_bez_1'])}; без лучших 5 % {TX.z(vk['sharpe_bez_5'])}",
          f"- сверка: Σ результатов сделок {TX.z(100 * vk['summa_rezultatov'], 4)} % против Σ net {TX.z(100 * vk['summa_net'], 4)} % "
          "(в списке только сделки с входом с 03.01.2022: ночной перенос из 2021 года — в net, не в сделках)", "",
          f"Справочно: Шарп основного ряда ставки {TX.z(sp['sharpe_osnovnoj'])}; при ряде ставки диссертации {TX.z(sp['sharpe_diss'])}; "
          f"без вычета ставки (среднее и std по r) {TX.z(sp['sharpe_bez_stavki'])}.", ""]
    return t


def _blok_sosedej(c, ustoj_stroki):
    """Раздел «Сдвиг параметров на шаг» одной стратегии (строки `ustoj_prosmotry.csv` базы)."""
    s, lo = c["s"], c["lo"]
    nb = c["vo"]["nomer"]  # строка реестра, под которой вариант открыт: просмотры устойчивости записаны под ней
    st = [r for r in ustoj_stroki if r["nomer"] == nb]
    t = [f"### {s}: соседи базы № {nb}", ""]
    if not st:
        return t + ["Не запускалось (нужны разрешение дирижёра в `cel/propuska_ustoj.csv` и команда `--ustoj " + nb + "`).", ""]
    n, d0, dz = US.svodka_sosedej(st, RE.chislo(c["vo"]["V_sharpe_ew"]))
    return t + ["```"] + TX.tablica_sosedej(st, c["vo"]) + ["```", f"Соседей {n}; с Шарпом V > 0 — {TX.z(100 * d0, 1)} %; с тем же знаком, что у базы — "
                                                        f"{TX.z(100 * dz, 1)} %.", ""]


def _blok_kr8(s, para, ustoj_stroki, peresch):
    """Раздел «Круг 8: соседи по выходу» одной стратегии (ДОП4 раздел 9): строки `ustoj_prosmotry.csv` с `hash_bazy` пары круга 8 (`para` —
    (строка реестра, строка vorota) из `c_otchet._pary`); база — строка `peresch.csv` пары (с дивидендами, код `<sha8>` пересчёта)."""
    lo, vo = para
    t = [f"### {s}: пара круга 8, соседи по выходу", ""]
    if lo is None or vo is None:
        return t + ["Открытия круга 8 нет — соседи не считались.", ""]
    st = [r for r in ustoj_stroki if r["strategiya"] == s and r.get("hash_bazy") == lo["hash"]]
    pe = [r for r in peresch if r["strategiya"] == s and r["hash"].startswith(lo["hash"] + "@")]
    t.append(f"Пара: открытие № {vo['nomer_otkrytiya']} (строка реестра {vo['nomer']}, код открытия {str(vo.get('sha_koda'))[:8]}); соседи — только сдвиг "
             "времени выхода на один бар, считаются кодом с дивидендами (просмотры, не открытия).")
    if not pe:
        return t + ["Базы (пересчёта-просмотра пары в `cel/peresch.csv`) нет — соседи не считались.", ""]
    p, sha8 = _pok(pe[-1], "V"), pe[-1]["hash"].split("@", 1)[1]
    t += [f"База — пересчёт-просмотр `cel/peresch.csv` (строка {pe[-1]['nomer']}, код {sha8}), с дивидендами:", "```",
          TX.stroka(f"Шарп V {TX.z(p['sharpe_ew'])}; мера V, %: {TX.z(100 * PK.mera(s, p), 1)}"), "```"]
    if not st:
        return t + ["Не запускалось (нужны разрешение дирижёра в `cel/propuska_ustoj.csv` и команда `--ustoj <№ строки реестра пары с текущим кодом>`).", ""]
    n, d0, dz = US.svodka_sosedej(st, p["sharpe_ew"])
    return t + ["```"] + TX.tablica_sosedej(st, pe[-1]) + ["```", f"Соседей {n}; с Шарпом V > 0 — {TX.z(100 * d0, 1)} %; с тем же знаком, что у базы — "
                                                         f"{TX.z(100 * dz, 1)} %.", ""]


def _para(chisla):
    c5, c6 = chisla["S5"], chisla["S6"]
    pok = {w: {s: _pok(chisla[s]["lo"], "R") if w == "R" else _pok(chisla[s]["vo"], w) for s in chisla} for w in ("R", "V", "V25")}
    t = ["## Пара S5 × S6", "", "Пара отбора — наименьшая `R_mera` среди открытий с № 9 (карточка C10 п. 7; V и V25 в выборе не участвуют).", "```"]
    t.append(TX.stroka("Мера пары, %: " + "; ".join(f"{w} {TX.z(100 * PK.mera_pary(pok[w]['S5'], pok[w]['S6']), 1)}" for w in pok)))
    t.append(TX.stroka("Планка: " + "; ".join(f"{w} {PK.planka(pok[w]['S5'], pok[w]['S6'])}" for w in pok)))
    t += [TX.stroka(f"{s} открытие № {c['vo']['nomer_otkrytiya']}, строка реестра {c['vo']['nomer']}") for s, c in (("S5", c5), ("S6", c6))]
    return t + ["```", ""]


def sobrat(papka=CEL, dannye=None, dvizhok=None, variant=None, puti=None, stavka=None):
    """({имя файла: текст}, строки сверки). Читает только сохранённые открытия и разработку; записи нет. Нет открытых — `ErrorSborki`."""
    import c_progon as PR
    dannye, dvizhok, _, variant = PR._moduli(dannye, dvizhok, PK, variant)
    papka = Path(papka)
    reestr, vorota = RE.chitat(papka), RE.chitat_csv(VO.put_vorot(papka))
    ustoj_stroki = RE.chitat_csv(US.put_prosmotrov(papka))
    stavka = dannye.stavka("proverka", puti=puti) if stavka is None else stavka
    pere_put = Path(papka) / "peresch.csv"
    peresch = RE.chitat_csv(pere_put) if pere_put.exists() else []
    chisla, fajly = {}, {}
    for s in ("S5", "S6"):
        lo, vo = OT.vybor_otbora(reestr, vorota, s)  # пара отбора (карточка C10 п. 7): lo — последняя строка реестра (текущий код), vo — открытие
        if vo is None:
            lo, vo = OT.vybor(reestr, vorota, s)
        if vo is None:
            raise ErrorSborki(f"{s}: открытых вариантов нет — лучший вариант не определён")
        chisla[s] = _chisla_strategii(s, lo, vo, papka, dannye, dvizhok, variant, stavka, puti)
        chisla[s]["pere"] = _peresch(peresch, lo)
        chisla[s]["bd"] = OT.sha_bez_div(vorota)
        c = chisla[s]
        fajly.update(_tablicy_csv(s, c["pbR"], c["srR"], c["pbV"], c["srV"], c["gR"], c["gV"], c["itR"], c["itV"], c["bez"], c["boot"], c["vk"], c["sp"]))
    md = ["# Лучший вариант: пакет для раздела 2.3 (этап «Ц»)", "", "Сгенерировано `scripts/diap/luchshij_c.py --luchshij` из сохранённых открытий `cel/vorota/<№>/` и разработки "
          "(≤ 30.12.2021); таблицы — не шире 60 знаков, проценты, десятичная запятая. Сверка «среднее по 17» с `vorota.csv` и `reestr.csv` — в каждом разделе.", ""]
    md += _para(chisla)
    prosm = RE.chitat_prosmotry(papka)
    for s in ("S5", "S6"):
        c = chisla[s]
        md += _blok_md(c, _dsr(reestr, vorota, ustoj_stroki, s, c["lo"], c["vo"], dannye, prosm))
    md += ["## Сдвиг параметров на шаг", "", SHAPKA_USTOJ, "", "Шаги: " + "; ".join(f"{k} — {str(v).replace('.', ',')}" for k, v in US.SHAGI.items()), ""]
    for s in ("S5", "S6"):
        md += _blok_sosedej(chisla[s], ustoj_stroki)
    pary8 = OT._pary(reestr, vorota)
    md += ["## Круг 8: соседи по выходу", ""]
    for s in ("S5", "S6"):
        md += _blok_kr8(s, pary8[(s, "kr8")], ustoj_stroki, peresch)
    fajly["luchshij.md"] = "\n".join(TX.perenos(md)) + "\n"
    return fajly, [x for s in ("S5", "S6") for x in chisla[s]["sverki"]]


def vypolnit(papka=CEL, proverka=False, **podmeny):
    """Собрать пакет; `proverka=False` — записать файлы, `True` — сверить с записанными. Возвращает (код, строки вывода)."""
    fajly, sverki = sobrat(papka, **podmeny)
    vyv = list(sverki)
    if proverka:
        plohie = [im for im, tx in fajly.items() if not (Path(papka) / im).exists() or (Path(papka) / im).read_text(encoding="utf-8") != tx]
        vyv.append("пакет: " + ("совпал с файлами" if not plohie else "РАСХОДИТСЯ: " + ", ".join(plohie)))
        return (1 if plohie else 0), vyv
    Path(papka).mkdir(parents=True, exist_ok=True)
    for im, tx in fajly.items():
        (Path(papka) / im).write_text(tx, encoding="utf-8")
    vyv.append("записано: " + ", ".join(sorted(fajly)))
    return 0, vyv


def main(argv=None, papka=CEL, **podmeny):
    ap = argparse.ArgumentParser(prog="luchshij_c.py", description="Пакет «для лучшего варианта» (Ц6)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--luchshij", action="store_true")
    g.add_argument("--ustoj", type=int, metavar="НОМЕР", help="сдвиг параметров на шаг для строки реестра (через ворота, с разрешением дирижёра)")
    ap.add_argument("--check", action="store_true", help="с --luchshij: пересобрать без записи и сверить")
    a = ap.parse_args(argv)
    try:
        if a.ustoj is not None:
            if a.check:
                ap.error("--check только с --luchshij")
            for z in US.ustoj(a.ustoj, papka=papka, **podmeny):
                print(f"{z['parametr']} {z['kuda']}: Шарп V {RE.fmt('x', RE.chislo(z.get('V_sharpe_ew')))} {z.get('oshibka') or ''}".rstrip())
            return 0
        kod, vyv = vypolnit(papka, proverka=a.check, **podmeny)
    except VO.OtkazOtkrytiya as e:
        print(str(e), file=sys.stderr)
        return 2
    except ErrorSborki as e:
        print(f"ОШИБКА СБОРКИ: {e}", file=sys.stderr)
        return 1
    print("\n".join(vyv))
    return kod


if __name__ == "__main__":
    sys.exit(main())
