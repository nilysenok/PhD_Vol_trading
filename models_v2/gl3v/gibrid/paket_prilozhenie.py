"""Пакет Z11: материалы приложения — `PRILOZHENIE.md` целиком из файлов (определение цепочки — раздел отчёта круга; пул, правила, реестр, хэши — из кода и таблиц). Таблицы ≤ 100 знаков."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pandas as pd

from . import krug3_g3 as K3, paket_dannye as PD, pravila_dk as DK, pravila_p as PP, pravila_p3 as P3, pravila_v as V, pravila_v2 as V2, pravila_v4 as V4, puti, smes

REG = puti.REPO / "docs/plany/gibrid"
RASSHIR = REG / "rasshir/RASSHIR.md"
OGOVORKI_G6P = ["- Значимость против HAR-J на h22 full — 0,0128 (двусторонний); на тесте 2019 h22 значимости нет. Выигрыш ансамбля сосредоточен в 2022 году (см. `PO_GODAM.csv`).",
                "- Слой ДВ опирается на пять строк (h1 — 1, h5 — 4, h22 — 0) и ждёт независимой проверки; слой выходных сессий опирается на 2025 год."]
OGOVORKI_G7P = [
    "- **У-14 (чтение В4).** Карточка К10 допускала два чтения В4. Основное — «априор вместо единицы» в стягиваниях В2 — выбрано после просмотра первого результата; второе (двойное стягивание, `G7_V4smes`) в реестре",
    "  справочно, h1 full 0,29415 — хуже Г6п. Число 0,2918 на h1 — потолок (505 открытых чисел на full), а не подтверждённый результат.",
    "- **Состав Г7п выбран по правилу принятия** (слой ниже Г6п на full на всех горизонтах, где не пуст, и не выше на т2019; для ДК — контроль): приняты ДК и В4, О (опора XGBoost) не принят; отбор по full и т2019 на уровне семейств.",
    "- **Неустойчивость «h1 ≤ 0,292»:** М17 h1 full 0,29184 при цели 0,292 — запас 0,00016; на h5 и h22 цель не взята (0,5632 при 0,469; 0,7367 при 0,678). Планка 1 не взята (h22 0,7367 > 0,700).",
    "- Эффект В4 целиком в 2025 году (рабочие субботы известны с марта 2025; на т2019 В4 = В2 точно); ДК на h22 пуст (строк гэпа в ленте h22 нет), на h1 и h5 сдвигает М17 на −0,04 % и −0,02 %.",
    "- Значимость против HAR-J на h22 full: p двусторонний 0,0120 (односторонний 0,0060), на т2019 h22 значимости нет (0,081) — `krug_7/ZNACH.csv`.",
    "- **Второй период — на урезанном пуле 2026 года для всей ленты:** число «2017 – 03.02.2026» — цепочка, пересчитанная на ленте full + 2026 с пулом 2026 года (без О и без опоры XGBoost, состав — таблица пула); склейка полного пула",
    "  2017–2025 со строками 2026 — другое число, в таблицах подписано «склейка» и за число периода не выдаётся. Месяц 2026 года короткий (442 / 374 / 85 строк): одна пара — не статистика.",
    "  В `PERIOD_2026.csv` срезы подписаны своими именами: «2017–2025 на пуле 2026» (для сравнения с полным пулом), «только 05.01–03.02.2026 на пуле 2026» (с числом строк) и «2017 – 03.02.2026» — число периода.",
    "- **LightGBM h5: зёрна против среднего прогноза.** Пакет везде (М17, RMSE, MAE, попарные тесты, сравнение «первый по бумаге») берёт потерю по зёрнам — среднее потерь трёх зёрен, число записки LightGBM",
    "  (сверка с `sverka/SVERKA_M17_OBSHCHIE.csv`, определение `tab3`: пул строк и зёрен): М17 full 0,62551, т2019 0,37106. QLIKE среднего прогноза `f_lgbm` (ряд пула) — 0,62541 и 0,37104: разница 0,0001 — два разных определения.",
    "- **Веса правила P3 не нормированы** (`VESA_VO_VREMENI.csv`, раздел `ves_pravila`, правило P3): сумма весов по компонентам на дату пересмотра — от 0,817 до 1,391 (у P2 и P2с — ровно 1). Так правило определено:",
    "  «w ≥ 0 без условия Σw = 1, уровень входит в веса» (`pravila_p3.py`); сумма — свойство правила, не ошибка таблицы."]
SPRAVKI = {"G6p": dict(krug=6, rez=REG / "krug_6/REZ.csv", pravilo="G6_DV", znach="G6p", otchet=REG / "krug_6/OTCHET.md", opredelenie="## 8.", ogovorki=OGOVORKI_G6P,
                       otvet="Статус: разработка, после независимой проверки Г5п; ДВ — ждёт проверки."),
           "G7p": dict(krug=7, rez=REG / "krug_7/REZ.csv", pravilo="G7p", znach="G7p", otchet=REG / "krug_7/OTCHET.md", opredelenie="## 11.", ogovorki=OGOVORKI_G7P, panel=puti.REPO / "data/regen/gl3v_gibrid/panel_r7",
                       sostav2026=REG / "krug_7/SOSTAV_2026.csv", period2026=REG / "krug_7/PERIOD_2026.csv",
                       otvet="Статус: разработка; Г7п подтверждён независимым проверяющим пересборкой с нуля (08.12.2026).")}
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


def parametry(krug: int = 6) -> list:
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
        *tablica_pula(m17s, panel, sostav_2026(sp.get("sostav2026"))), "", "Источники (файлы соседних копий; полный перечень sha256 — в описях):", "", *sha_istochnikov(), "", "## 3. Правила и параметры", "", *parametry(sp.get("krug", 6)), "",
        "## 4. Реестр открытий (итог)", "", f"Круги 1–{sp.get('krug', 'все')}; пара — «правило × период», число — пара × горизонт; нарастающим итогом.", "", *reestr(sp.get("krug")), "",
        "## 5. Оговорки", "", "- Выбор весов и правил — только по данным до даты прогноза (шагом вперёд); отбор семейств делался по full и тесту 2019 («отбор по full и тесту 2019 на уровне семейств»).",
        *sp.get("ogovorki", ["- Оговорки цепочки — в отчёте её круга (для этой цепочки в пакете не заданы)."]), *vtoroj_period(imya),
        "- Данные позже 27.02.2026 и отложенная выборка 02.03–10.11.2026 не читались.", "",
        "## 6. Хэши входов", "", *khesh(imya, kat, kat2026, panel), ""])
