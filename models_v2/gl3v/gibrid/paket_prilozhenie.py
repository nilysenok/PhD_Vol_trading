"""Пакет Z11: материалы приложения — `PRILOZHENIE.md` целиком из файлов (определение цепочки — раздел отчёта круга; пул, правила, реестр, хэши — из кода и таблиц). Таблицы ≤ 100 знаков."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd

from . import div_dop as DD, div_fakty4 as D4, div_fakty5 as F5, krug3_g3 as K3, paket_dannye as PD, paket_ogovorki as O, pravila_dk as DK, pravila_l as PL, pravila_p as PP, pravila_p3 as P3, pravila_rs as PS, pravila_shir as SH, pravila_v as V, pravila_v2 as V2, pravila_v4 as V4, puti, smes
from .cepochka_s import STATUS_S

REG = puti.REPO / "docs/plany/gibrid"
RASSHIR = REG / "rasshir/RASSHIR.md"
OGOVORKI_G6P = ["- Значимость против HAR-J на h22 full — 0,0128 (двусторонний); на тесте 2019 h22 значимости нет. Выигрыш ансамбля сосредоточен в 2022 году (см. `PO_GODAM.csv`).",
                "- Слой ДВ опирается на пять строк (h1 — 1, h5 — 4, h22 — 0) и ждёт независимой проверки; слой выходных сессий опирается на 2025 год."]
OGOVORKI_G7P = O.G7P  # строки оговорок цепочек — `paket_ogovorki`
SPRAVKI = {"G6p": dict(krug=6, rez=REG / "krug_6/REZ.csv", pravilo="G6_DV", znach="G6p", otchet=REG / "krug_6/OTCHET.md", opredelenie="## 8.", ogovorki=OGOVORKI_G6P,
                       otvet="Статус: разработка, после независимой проверки Г5п; ДВ — ждёт проверки."),
           "G7p": dict(krug=7, rez=REG / "krug_7/REZ.csv", pravilo="G7p", znach="G7p", otchet=REG / "krug_7/OTCHET.md", opredelenie="## 11.", ogovorki=OGOVORKI_G7P, panel=puti.REPO / "data/regen/gl3v_gibrid/panel_r7",
                       sostav2026=REG / "krug_7/SOSTAV_2026.csv", period2026=REG / "krug_7/PERIOD_2026.csv",
                       otvet="Статус: разработка; Г7п подтверждён независимым проверяющим пересборкой с нуля (08.12.2026)."),
           "G7d": dict(krug=13, rez=REG / "krug_13/REZ.csv", pravilo="G7d", znach="G7d", otchet=REG / "krug_13/OTCHET.md", opredelenie="## 11.", ogovorki=O.G7D, panel=puti.REPO / "data/regen/gl3v_gibrid/panel_r7",
                       sostav2026=REG / "krug_13/SOSTAV_2026.csv", period2026=REG / "krug_13/PERIOD_2026.csv", ryad_kruga="G7d", dop=True,
                       otvet="Статус: разработка 2017–2025 и т2019, после аудита; основная цепочка (Г13п = Г7д) круга 13; независимая проверка пакета — у дирижёра."),
           "S": dict(krug=15, rez=REG / "krug_15/REZ.csv", pravilo="S", znach="S", otchet=REG / "krug_15/OTCHET.md", opredelenie="### 12.1.", ogovorki=O.S, panel=puti.REPO / "data/regen/gl3v_gibrid/panel_r7",
                     sostav2026=REG / "krug_15/SOSTAV_2026.csv", period2026=REG / "krug_15/PERIOD_2026.csv", ryad_kruga="S", dop=True, extra=("krug_15/CEPOCHKA_S.csv", "krug_15/SOCHETANIYA.csv"),
                     otvet=f"Статус: **{STATUS_S}**. Не принятая цепочка; основная — Г7д.")}
FAKTY18 = tuple(f"fakty/{p.name}/{f.name}" for p in D4.PAPKI4 for f in sorted(p.glob("PAKET_*.csv")))  # факты четырёх проходов (хэши входов Дс и Др)
_K18 = dict(krug=18, rez=REG / "krug_18/REZ_A.csv", znach_fajl=REG / "krug_18/ZNACH_A.csv", otchet=REG / "krug_18/OTCHET_A.md", opredelenie="## 2.", panel=puti.REPO / "data/regen/gl3v_gibrid/panel_r7",
            sostav2026=REG / "krug_18/SOSTAV_2026_A.csv", period2026=REG / "krug_18/PERIOD_2026_A.csv", dop=True, dividendy=True,
            extra=("krug_18/ZNACH_A.csv", "krug_18/SOBYTIYA_A.csv", "krug_18/PROHODY_A.csv", "krug_18/STROKI_A.csv", "krug_18/POKRYTIE_A.csv", *FAKTY18))
SPRAVKI |= {"G18d": dict(_K18, pravilo="G18d", znach="G18d", ryad_kruga="G18d", razlozhenie=REG / "krug_18/RAZLOZHENIE_A.csv", ogovorki=O.G18D, otvet=f"Статус: **{O.STATUS_G18D}**. Разработка 2017–2025 и т2019, чтение А; независимая проверка пакета — у дирижёра."),
            "G18r": dict(_K18, pravilo="G18r", znach="G18r", ryad_kruga="G18r", ogovorki=O.G18R, otvet=f"Статус: **{O.STATUS_G18R}**. Основная цепочка — Г18д; в основную цепочку кандидат не входит."),
            "S18r": dict(_K18, pravilo="S18r", znach="S18r", ryad_kruga="S18r", sloi_s=True, ogovorki=O.S18R, extra=(*_K18["extra"], "krug_15/CEPOCHKA_S.csv", "krug_15/SOCHETANIYA.csv"),
                         otvet=f"Статус: **{STATUS_S}**; пометка кандидата Р: **{O.STATUS_G18R}**. Не принятая цепочка; основная — Г18д.")}
PAPKI19 = (*F5.PAPKI5, F5.PAPKA_DOP)  # факты шести проходов (ступень «второй проход»): сведённые события и случаи неутверждённых рекомендаций
FAKTY19 = tuple(f"fakty/{p.name}/{f.name}" for p in PAPKI19 for f in sorted([*p.glob("PAKET_*.csv"), *p.glob("NEUTV_*.csv")]))
_K19 = dict(krug=19, stupen=F5.STUPENI[1], rez=REG / "krug_19/REZ_AB.csv", znach_fajl=REG / "krug_19/ZNACH_AB.csv", otchet=REG / "krug_19/OTCHET_AB.md", opredelenie="## 2.", panel=puti.REPO / "data/regen/gl3v_gibrid/panel_r7",
            sostav2026=REG / "krug_18/SOSTAV_2026_A.csv", period2026=REG / "krug_19/PERIOD_2026_AB.csv", dop=True, dividendy=True, rasshirennyj=True,  # состав пула 2026 года тот же, что в `krug_19/SOSTAV_2026_V.csv` (файлы побайтно равны)
            extra=("krug_19/ZNACH_AB.csv", "krug_19/REKOMENDACII_AB.csv", "krug_19/SOSTAV_AB.csv", "krug_19/POKRYTIE_AB.csv", "krug_19/HRUPKOST_AB.csv", "krug_19/PVER_AB.csv", *FAKTY19))
SPRAVKI |= {"G19d": dict(_K19, pravilo="G19d", znach="G19d", ryad_kruga="G19d", ogovorki=O.G19D, otvet=f"Статус: **{O.STATUS_G19D}**. Разработка 2017–2025 и т2019, чтение А; независимая проверка пакета — у дирижёра."),
            "G19r": dict(_K19, pravilo="G19r", znach="G19r", ryad_kruga="G19r", ogovorki=O.G19R, otvet=f"Статус: **{O.STATUS_G19R}**. Основная цепочка — Г19д; в основную цепочку кандидат не входит."),
            "S19r": dict(_K19, pravilo="S19r", znach="S19r", ryad_kruga="S19r", sloi_s=True, ogovorki=O.S19R, extra=(*_K19["extra"], "krug_15/CEPOCHKA_S.csv", "krug_15/SOCHETANIYA.csv"),
                         otvet=f"Статус: **{STATUS_S}**; пометка кандидата Р: **{O.STATUS_G19R}**. Не принятая цепочка; основная — Г19д.")}
_K21 = {**{k: v for k, v in _K19.items() if k != "stupen"}, "krug": 21, "rez": REG / "krug_21/REZ.csv", "znach_fajl": REG / "krug_21/ZNACH.csv", "otchet": REG / "krug_21/OTCHET.md", "opredelenie": "## Определения словами",
        "sostav2026": REG / "krug_21/SOSTAV_2026.csv", "period2026": REG / "krug_21/PERIOD_2026.csv", "shirota": REG / "krug_21/SHIROTA.csv", "shirina": True,  # таблицы круга 21 без ступеней (одна ступень — «второй проход»)
        "extra": ("krug_21/ZNACH.csv", "krug_21/SHIROTA.csv", "krug_21/SLOI.csv", *_K19["extra"])}
SPRAVKI |= {"G21": dict(_K21, pravilo="G21", znach="G21", ryad_kruga="G21", ogovorki=O.G21, otvet=f"Статус: **{O.STATUS_G21}**. Разработка 2017–2025 и т2019, чтение А; независимая проверка пакета — у дирижёра."),
            "G21r": dict(_K21, pravilo="G21r", znach="G21r", ryad_kruga="G21r", ogovorki=O.G21R, otvet=f"Статус: **{O.STATUS_G19R}**. Г21р = Г21 + слагаемое Др расширенного набора (c — слой ДК h5 цепочки Г21). Основная цепочка — Г21; в основную цепочку кандидат не входит."),
            "S21r": dict(_K21, pravilo="S21r", znach="S21r", ryad_kruga="S21r", sloi_s=True, ogovorki=O.S21R, extra=(*_K21["extra"], "krug_15/CEPOCHKA_S.csv", "krug_15/SOCHETANIYA.csv"),
                         otvet=f"Статус: **{STATUS_S}**; пометка кандидата Р: **{O.STATUS_G19R}**. С21р = цепочка С круга 15 на Г21 (Ог-ш в Э и Э⁰ перед Рс) со слагаемым Др до Лп. Не принятая цепочка; основная — Г21.")}
OTVET = "Числа — чтение А (год даты прогноза, rv > 0)."


def opredelenie(imya: str, put=None) -> str:
    """Определение цепочки словами: раздел отчёта круга (`SPRAVKI`) или файл `--opredelenie`; нет — пустая строка с пометкой."""
    sp = SPRAVKI.get(imya)
    if put:
        return Path(put).read_text(encoding="utf-8").strip()
    if not sp or not sp["otchet"].exists():
        return "Определение цепочки не задано (нужен `--opredelenie <файл>`)."
    t = sp["otchet"].read_text(encoding="utf-8").split("\n")
    i = next(k for k, s in enumerate(t) if s.startswith(sp["opredelenie"]))
    j = next((k for k in range(i + 1, len(t)) if t[k].startswith("## ")), len(t))
    return "\n".join(t[i + 1:j]).strip()


def slovar_pula() -> dict:
    """Столбец пула → (смысл, источник) из RASSHIR.md, раздел 3 (строки `| \\`f_…\\` | смысл | источник | …`)."""
    out = {}
    for ln in RASSHIR.read_text(encoding="utf-8").split("\n"):
        m = re.match(r"\|\s*`(f_[a-z0-9_]+)`\s*\|([^|]*)\|([^|]*)\|", ln)
        if m:
            out[m.group(1)] = (m.group(2).strip(), m.group(3).strip())
    return out


def pul_po_gorizontam(panel_dir=PD.PANEL_R) -> dict:
    """{(период, h): столбцы пула} — как в расчёте: на тесте 2019 только ряды без пропусков."""
    out = {}
    for h in PD.GOR:
        full, t19 = (pd.read_parquet(PD.fajl_paneli(panel_dir, p, h)) for p in ("full", "T2019"))
        for per in ("full", "T2019"):
            out[(per, h)] = K3.dannye(h, full, t19, per)[1]
    return out


def sostav_2026(put) -> dict:
    """{h: [столбцы пула 2026 года]} из `SOSTAV_2026.csv` круга (ряды без префикса `f_`); нет файла — {}."""
    if put is None or not Path(put).exists():
        return {}
    d = pd.read_csv(put)
    return {int(r.h): ["f_" + x for x in r.ryady.split()] for r in d.itertuples()}


def tablica_pula(m17s: dict, panel_dir=PD.PANEL_R, s26: dict | None = None) -> list:
    sl, pul = slovar_pula(), pul_po_gorizontam(panel_dir)
    s26 = s26 or {}
    names = list(dict.fromkeys(c for v in pul.values() for c in v))
    L = ["| ряд | h1 | h5 | h22 | т2019 h22 |" + (" 2026 h1/h5/h22 |" if s26 else "") + " М17 full h1 / h5 / h22 |", "|---|---|---|---|---|" + ("---|" if s26 else "") + "---|"]
    for c in names:
        has = [("да" if c in pul[("full", h)] else "—") for h in PD.GOR]
        t19 = "да" if c in pul[("T2019", 22)] else ("—" if c in pul[("full", 22)] else "")
        m = " / ".join(f"{m17s.get((c, h), float('nan')):.4f}" if (c, h) in m17s else "—" for h in PD.GOR)
        y26 = (" " + "/".join(("да" if c in s26.get(h, []) else "—") for h in PD.GOR) + " |") if s26 else ""
        L.append(f"| {c} | {has[0]} | {has[1]} | {has[2]} | {t19} |{y26} {m} |")
    return L + [""] + [f"- `{c}` — {sl[c][0]}; источник: {sl[c][1]}" for c in names if c in sl]


ISTOCHNIKI = {"f_harj": ("sverka/SVERKA_SHA.csv", ["HARJ_K14"]), "f_lgbm": ("sverka/SVERKA_SHA.csv", ["LGBM_NH"]), "f_xgb": ("sverka/SVERKA_SHA.csv", ["XGB_X026"]),
              "f_xgb_opora": ("rasshir/SHA_ISTOCHNIKOV_R.csv", ["opora_lxc62g"]), "f_st": ("rasshir/SHA_ISTOCHNIKOV_R.csv", ["opora_st", "T28st_0"]),
              "f_harj_ras": ("rasshir/SHA_ISTOCHNIKOV_R.csv", ["O2.RAS"]), "f_harj_toch": ("rasshir/SHA_ISTOCHNIKOV_R.csv", ["KAL.HARJ.KL1", "T1c10.E1", "UPR8.HJ22", "T2019.HARJ.exact"]),
              "f_harj_k11": ("rasshir/SHA_ISTOCHNIKOV_R.csv", ["HARJ_K11"]), "f_gru": ("rasshir/SHA_ISTOCHNIKOV_R.csv", ["KAL.GRU.KL1", "T2019.GRU"]),
              "f_lstm": ("rasshir/SHA_ISTOCHNIKOV_R.csv", ["KAL.LSTM.KL1", "T2019.LSTM"]), "f_harc": ("rasshir/SHA_ISTOCHNIKOV_R.csv", ["KAL.HARC", "T1c9.HARC22", "T2019.HARC"]),
              "f_lgbm_bs": ("rasshir/SHA_ISTOCHNIKOV_R.csv", ["LGBM_NH_"])}


def sha_istochnikov() -> list:
    """Таблица «ряд → число файлов-источников и свёртка их sha256» (sha256 от отсортированных строк `sha  имя`); полный перечень — файлы описей. Ряды f_h1_*, f_h5_* — прогнозы коротких горизонтов из панелей."""
    L = ["| ряд | файлов | свёртка sha256 источников (24 зн.) | опись |", "|---|---|---|---|"]
    for c, (opis, tok) in ISTOCHNIKI.items():
        d = pd.read_csv(REG / opis)
        m = d[d["put"].apply(lambda p: any(t in p for t in tok))]
        s = "\n".join(sorted(f"{r.sha256}  {Path(r.put).name}" for r in m.itertuples()))
        L.append(f"| {c} | {len(m)} | `{hashlib.sha256(s.encode()).hexdigest()[:24]}` | {Path(opis).name} |")
    return L


def parametry(krug: int = 6, sloi_s: bool = False, dividendy: bool = False, rasshirennyj: bool = False, shirina: bool = False) -> list:
    L = ["| параметр | значение |", "|---|---|",
         f"| окна P2 (известных наблюдений) | {PP.OKNA[0]} и расширяющееся |", f"| P4: число лучших рядов | {PP.K_P4[0]} и {PP.K_P4[1]} |",
         f"| известных дат до первых оптимальных весов | {smes.MIN_ISTORIYA} (до того — равные веса в логарифмах) |",
         f"| пересчёт весов | в первый торговый день месяца, на строках с tp ≤ d |", f"| P2с: доля своих весов бумаги | {P3.DOLYA_P2S} |",
         f"| стягивание множителя ячейки В2, n/(n + k) | k = {V.K_STYAG} |", f"| стягивание множителя бумаги В2, n_б/(n_б + k) | k = {V2.K_STYAG_B} |",
         "| известность дивидендного решения | не позже чем за 10 календарных дней до реестра (строго) |"]
    if krug >= 7:
        L += [f"| ДК: стягивание c = 1 + n/(n + k)·(ĉ − 1), k; минимум строк | k = {DK.K_STYAG}; {DK.MIN_STROK} |", f"| ДК: пересчёт c; контроль (сдвиг цели, торговых дней) | месяц; {DK.SDVIG_KONTROL} |",
              f"| ДК: порог «ĉ контроля близок к 0» | {DK.PORIG_KONTROL} (умолчание отступления круга 7) |", f"| В4: стягивание априора n/(n + k), k | {V4.K_APRIOR} |",
              f"| В4: стягивание множителя ячейки n/(n + k), k | {V4.K_YACHEJKA} |"]
    if sloi_s:
        L += [f"| Лп: полураспад весов строк (дат); минимум известных дат (до того m = 1) | {PL.POLURASPAD}; {PL.MIN_DAT} |", "| Лп: множитель готового прогноза | exp(0,5·(σ² − σ̄²)) |",
              f"| Рс: γ — сетка; пересчёт; минимум известных дат (до того γ = 0) | {PS.GAMMA[0]}…{PS.GAMMA[-1]} шаг {PS.GAMMA[1]}; месяц; {PS.MIN_DAT} |",
              "| Рс: s² — дисперсия ln прогнозов HAR-J, XGBoost, LightGBM; множитель Э⁰ | exp(γ·(s² − s̄²)) |"]
    if dividendy:
        L += ["| Дс: событие известно на d | решение опубликовано раньше d либо в день d до 18:00 мск (без времени — со следующего дня) |",
              f"| У-25: размер источника совпадает со сводом | после округления до знаков свода либо отн. расхождение ≤ {D4.TOL} |",
              "| У-26: время публикации LKOH | не используется (время правки страницы): публикация известна со следующего дня |", "| нечисловой размер рекомендации («165/234/309», «не менее …») | рекомендация не используется |",
              "| Др: слагаемое к прогнозу строки (день гэпа по рекомендации; решение собрания не известно) | p̂·c·g², p̂ = (a + 1)/(n + 2) |", "| Др: c; g | c — слой ДК h5 того же среза на месяц; g = ln(1 − Σ dps/P_d) |"]
    if rasshirennyj:
        L += ["| Др (круг 19): набор | каждая рекомендация с подтверждением, числовым размером, предложенной датой реестра и датой публикации — независимо от исхода (прежний набор — только выплаченные) |",
              "| Др (круг 19): действует | с известности рекомендации до известности исхода; исход не подтверждён — до дня гэпа включительно; не позже известности выплаченного события того же дня гэпа |",
              "| p̂ (круг 19): a, n | n — рекомендации с подтверждённым исходом, известным к дате; a — утверждённые без изменения размера и даты реестра (строка NEUTV — не a) |",
              "| Др (круг 19): не входят | рекомендации без названной даты реестра или без числа; случаи без подтверждения и «условные» (жёсткий набор — справочно, не результат) |"]
    if shirina:
        L += [f"| Ог-ш (круг 21): условие | поправка Ог только на дату, где доля строк даты с хвостом (x > τ, слой действует) не меньше {SH.POROG} (нестрого); знаменатель — бумаги, имеющие строку на дату |",
              "| Ог-ш: где стоит | поправка к Э и Э⁰ перед ДК и В4 (у С21р — перед Рс); на h1 слой пуст (нет прогнозов более коротких горизонтов) |"]
    return L


def reestr(krug: int | None) -> list:
    """Итог реестра открытий по кругам: пар и чисел нарастающим итогом (full / т2019)."""
    d = pd.read_csv(REG / "OTKRYTIYA.csv")
    d = d if krug is None else d[d["krug"] <= krug]
    g = d.groupby("krug").agg(pary_full=("nakop_pary_full", "max"), pary_t19=("nakop_pary_T2019", "max"), chisla_full=("nakop_chisla_full", "max"), chisla_t19=("nakop_chisla_T2019", "max"))
    p = pd.read_csv(REG / "POPYTKI.csv")
    p = p if krug is None else p[p["krug"] <= krug]
    L = ["| круг | пар full | пар т2019 | чисел full | чисел т2019 | попыток (строк) |", "|---|---|---|---|---|---|"]
    L += [f"| {k} | {r.pary_full} | {r.pary_t19} | {r.chisla_full} | {r.chisla_t19} | {int((p['krug'] == k).sum())} |" for k, r in g.iterrows()]
    return L


def khesh(imya: str, kat, kat2026, pan=PD.PANEL_R) -> list:
    L = ["| файл | sha256 |", "|---|---|"]
    sp = SPRAVKI.get(imya, {})
    fs = [PD.fajl_ryada(kat, imya, per, h) for per in ("full", "T2019") for h in PD.GOR]
    fs += [PD.fajl_ryada(kat2026, imya, "Y2026", h) for h in PD.GOR if kat2026 is not None and PD.fajl_ryada(kat2026, imya, "Y2026", h).exists()]
    fs += [PD.fajl_paneli(pan, per, h) for per in PD.PERIODY for h in PD.GOR]
    fs += [REG / "sverka/SVERKA_SHA.csv", REG / "rasshir/SHA_ISTOCHNIKOV_R.csv", REG / "rasshir/SHA_PANELEJ_R.csv", RASSHIR]
    fs += [x for x in (sp.get("rez"), sp.get("period2026"), sp.get("sostav2026"), REG / "krug_7/SHA_PANEL_R7.csv", REG / "krug_7/SVERKA_X032.csv", Path(pan) / "XGB_VERSIYA_2026.json") if x and Path(x).exists() and sp.get("krug", 0) >= 7]
    fs += [x for x in ([DD.DOP] if sp.get("dop") else []) + [REG / e for e in sp.get("extra", ())] if x.exists()]  # дополнение дивидендного набора (Г7д, С) и таблицы выбора слоёв (С)
    return L + [f"| {f.name} | {PD.sha256(f)} |" for f in fs]  # без обратных кавычек: строка таблицы ≤ 100 знаков


def vtoroj_period(imya: str) -> list:
    """Оговорка второго периода: цепочка с рядом на урезанном пуле (`SPRAVKI[...]['period2026']`) — число периода и склейка подписаны; иначе — пометка «ждёт круга 7»."""
    if SPRAVKI.get(imya, {}).get("period2026"):
        return ["- Второй период (по 03.02.2026): строки 05.01–03.02.2026 — XGBoost 2026 года из панели круга 7 (готовые ячейки записки XGBoost; опоры XGBoost в 2026 году нет). Ряд цепочки на ленте 2017 – 03.02.2026 с пулом 2026 года —",
                "  `UREZ_<имя>_h*.parquet`; ряды для стратегий (`SIGMA_*`) — полный пул 2017–2025 плюс строки 2026 года (как `krug_7/<имя>_Y2026_*`)."]
    return ["- Второй период (по 03.02.2026): ряда цепочки на 2026 год нет — столбцы пусты, «ждёт круга 7». XGBoost в 2026 году рядов не имеет."]


def tekst(imya: str, kat, kat2026, m17s: dict, put_opr=None, panel=PD.PANEL_R) -> str:
    sp = SPRAVKI.get(imya, {})
    return "\n".join([
        f"# Приложение: гибрид, цепочка {imya} (пакет Z11, Z14)", "", sp.get("otvet", "Статус: разработка."), OTVET, "Пакет описывает готовые ряды, ничего не отбирает и не меняет прогнозы. Текст диссертации не менялся.", "",
        "## 1. Определение гибрида (словами)", "", opredelenie(imya, put_opr), "",
        "## 2. Пул рядов и источники", "", "Источники и их sha256 — `docs/plany/gibrid/rasshir/RASSHIR.md` (раздел 3), `rasshir/SHA_ISTOCHNIKOV_R.csv`; три закрытые модели — `sverka/SVERKA_SHA.csv`.", "",
        *tablica_pula(m17s, panel, sostav_2026(sp.get("sostav2026"))), "", "Источники (файлы соседних копий; полный перечень sha256 — в описях):", "", *sha_istochnikov(), "", "## 3. Правила и параметры", "", *parametry(sp.get("krug", 6), sp.get("sloi_s", imya == "S"), sp.get("dividendy", False), sp.get("rasshirennyj", False), sp.get("shirina", False)), "",
        "## 4. Реестр открытий (итог)", "", f"Круги 1–{sp.get('krug', 'все')}; пара — «правило × период», число — пара × горизонт; нарастающим итогом.", "", *reestr(sp.get("krug")), "",
        "## 5. Оговорки", "", "- Выбор весов и правил — только по данным до даты прогноза (шагом вперёд); отбор семейств делался по full и тесту 2019 («отбор по full и тесту 2019 на уровне семейств»).",
        *sp.get("ogovorki", ["- Оговорки цепочки — в отчёте её круга (для этой цепочки в пакете не заданы)."]), *vtoroj_period(imya),
        "- Данные позже 27.02.2026 и отложенная выборка 02.03–10.11.2026 не читались.", "",
        "## 6. Хэши входов", "", *khesh(imya, kat, kat2026, panel), ""])
