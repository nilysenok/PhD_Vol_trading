"""K31 (К-032 п. 3): свод по семействам за все круги одной таблицей. Только читает готовые файлы каталога `pravila/`
(`KRUG_N.csv`, `varianty/<id>.json`, `SVOD_OTKRYTIJ.csv`), цен не касается, ничего не считает заново; повторный запуск даёт те же файлы побайтно.

Выходы: `SEMEJSTVA_VSEH.csv` (variant, krug, semejstvo_karty, semejstvo_otcheta), `SVOD_SEMEJSTV.csv`, `SVOD_SEMEJSTV.md`.
Запуск: `python3 -m moex_volatility.kontr.pravila.svod_semejstv --do-kruga 19 --out docs/plany/kontr/pravila`.
Свод за круги 1–N берёт только `KRUG_k.csv` с k ≤ N и открытия вариантов кругов ≤ N; более поздние круги в каталоге его не меняют.
При N = 19 имена выходов прежние, при другом N — с суффиксом `_N`.
"""
import argparse
import json
import math
import re
from pathlib import Path

import pandas as pd

from . import paket_stavka as ps

SHIRINA = 60
DO_KRUGA = 19
NAZVANIYA = {"cena": "собственная цена", "indeks": "отставание от индекса", "beta_indeks": "бета к индексу", "otrasl": "отрасль",
             "korzina": "корзина 16 бумаг", "nedelya": "недельные бары", "rang": "ранг", "razryv_div": "дивидендный разрыв",
             "nochnoj": "ночной возврат", "razryv_otkr": "разрыв на открытии", "impuls": "импульс первого часа", "obem": "объёмная кульминация",
             "lozhnyj_proboj": "ложный пробой уровня", "polosa_chas": "одиночный выход за часовую полосу",
             "polosa_den": "одиночный выход за дневную полосу", "ibs": "положение закрытия", "shirota": "широта рынка", "sborka": "сборка"}
BLOKI = ("rang", "razryv_div", "nochnoj", "razryv_otkr", "impuls", "lozhnyj_proboj", "polosa_chas", "polosa_den")      # K54b: + блоки круга 37
DOP_SEMEJSTVA = (("obem_z", "obem"), ("ibs", "ibs"), ("shirota", "shirota"))   # поле `dop.<ключ>` в S1 или S2 → семейство (карточки 22 и 23)
SHARPY = ("S1_sharpe_izbytochnyj", "S2_sharpe_izbytochnyj")
DEFEKTNYE = ("C15", "D06", "D07", "D22")   # `PRAVILA_2.md`, строка 94: изъян K17 — вечернее закрытие бумаги с дневным закрытием индекса; не открываются
PORYADOK_STOLBCOV = ["semejstvo", "nazvanie", "variantov", "popytok", "vypolnili", "otkryto", "znak_sovpal", "razr_id", "razr_krug",
                     "razr_min4", "razr_malo", "vorota_id", "vorota_S1", "vorota_S2", "defekt_id", "defekt_krug", "defekt_min4",
                     "znak_sovpal_prezh", "vorota_prezh_id", "vorota_prezh_S1", "vorota_prezh_S2"]
# Спорные отнесения неоткрытых вариантов (в 44 открытых точного соответствия нет): (признак, id, семейство). Проверяется тестом по SEMEJSTVA_VSEH.csv.
SPORNYE = (("`dohodnost` (падение собственной цены)", ("H21", "H22", "H23", "H24", "H25", "H28"), "cena"),
           ("`dohodnost_otn` (падение относительно индекса)", ("H26", "H27", "I25", "I26"), "indeks"),
           ("`ostatok_beta_gruppy`, группы `otrasli` (могли бы идти в «отрасль»)", ("L01", "L02", "L03", "L04", "L05", "L06", "L20", "M01", "M02", "M03", "M04"), "beta_indeks"),
           ("`ostatok_beta_gruppy`, группа `vse` (могли бы идти в «корзину 16 бумаг»)", ("L12", "L13", "L14"), "beta_indeks"),
           ("`ostatok_dva` (остаток после индекса и отрасли)", ("L15", "L16", "L17", "L18", "M05", "M06"), "otrasl"),
           ("`otnositelno_gruppy`, группы `pary`", ("H13", "H14", "H15", "H16"), "otrasl"),
           ("внутридневные 1h и 4h относительно индекса (без разделения по таймфрейму)", ("C19", "C20", "G15", "G16", "G17", "G18"), "indeks"))


def semejstvo(j):
    """Укрупнённое семейство варианта по полям JSON, в порядке: sborka; блок rang / razryv_div / nochnoj / razryv_otkr / impuls / lozhnyj_proboj;
    поле `dop.obem_z` / `dop.ibs` / `dop.shirota`; tf_signala = 1w; иначе по `vhod.baza` (нет базы — собственная цена; ансамбль — по базе: его члены — сетка параметров той же базы)."""
    if "sborka" in j:
        return "sborka"
    for blok in BLOKI:
        if any(blok in j.get(s, {}) for s in ("S1", "S2")):
            return blok
    for pole, sem in DOP_SEMEJSTVA:
        if any(pole in j.get(s, {}).get("dop", {}) for s in ("S1", "S2")):
            return sem
    if j["S1"].get("tf_signala") == "1w":
        return "nedelya"
    vhod = j["S1"].get("vhod", {})
    baza = vhod.get("baza")
    if baza in (None, "cena", "dohodnost"):
        return "cena"
    if baza in ("otnositelno_indeksa", "dohodnost_otn"):
        return "indeks"
    if baza in ("ostatok_beta", "ostatok_beta_gruppy"):
        return "beta_indeks"
    if baza == "ostatok_dva":
        return "otrasl"
    if baza == "otnositelno_gruppy":
        return "korzina" if vhod.get("gruppy") == "vse" else "otrasl"
    raise ValueError(f"{j.get('id')}: неизвестная база входа {baza!r}: правило укрупнения не задано")


def zagruzit_krugi(kat, do_kruga=DO_KRUGA):
    """{номер: таблица} по файлам `KRUG_<N>.csv` (без суффиксов `_gody`, `_bezdiv` и т. п.), N ≤ do_kruga, по возрастанию номера."""
    out = {}
    for p in Path(kat).glob("KRUG_*.csv"):
        m = re.fullmatch(r"KRUG_(\d+)\.csv", p.name)
        if m and int(m[1]) <= do_kruga:
            out[int(m[1])] = pd.read_csv(p)
    return dict(sorted(out.items()))


def opredelenie_kruga(kat, n):
    """Круги с двойником `KRUG_N_bezdiv.csv` (с 7-го) — основной файл с дивидендами; ранние круги без дивидендов (как записано в `KRUG_N_opredeleniya.md`)."""
    return "s_dividendami" if (Path(kat) / f"KRUG_{n}_bezdiv.csv").exists() else "bez_dividendov"


def varianty_kruga(tablica):
    """По варианту: (число попыток, наименьший из четырёх Шарпов, «мало сделок» хоть у одной строки, выполнил (а)+(б))."""
    out = []
    for v, x in tablica.groupby("variant", sort=False):
        min4 = float(x[list(SHARPY)].to_numpy().min())
        malo = bool((x["malo_sdelok"] == 1).any())
        out.append((v, len(x), min4, malo, len(x) == 2 and not malo and min4 > 0.5))
    return out


def tablica_variantov(kat, do_kruga=DO_KRUGA):
    """Одна строка на (вариант, круг): semejstvo_karty (поле `semejstvo` JSON), semejstvo_otcheta, попыток, min4, malo, vypolnil."""
    stroki = []
    for n, t in zagruzit_krugi(kat, do_kruga).items():
        for v, popytok, min4, malo, ok in varianty_kruga(t):
            j = json.loads((Path(kat) / "varianty" / f"{v}.json").read_text(encoding="utf-8"))
            stroki.append({"variant": v, "krug": n, "semejstvo_karty": j["semejstvo"], "semejstvo_otcheta": semejstvo(j),
                           "popytok": popytok, "min4": min4, "malo": int(malo), "vypolnil": int(ok)})
    return pd.DataFrame(stroki)


def _luchshij(x, klyuch):
    """Строка с наибольшим `klyuch`; при равенстве — меньший номер круга, затем id (порядок не зависит от порядка файлов)."""
    return x.sort_values([klyuch, "krug", "variant"], ascending=[False, True, True]).iloc[0] if len(x) else None


def otkrytye(kat, tv, do_kruga=DO_KRUGA):
    """Открытые варианты со своим семейством (по кругу разработки из `SVOD_OTKRYTIJ.csv`) и наименьшим из S1 / S2 на воротах."""
    so = pd.read_csv(Path(kat) / "SVOD_OTKRYTIJ.csv")
    kl = {(r.variant, r.krug): r.semejstvo_otcheta for r in tv.itertuples()}
    so = so.rename(columns={"krug_razrabotki": "krug"})
    so = so[so["krug"] <= do_kruga].reset_index(drop=True)
    novye = _novye_otkrytiya(kat, tv, so, do_kruga)
    so = so if novye.empty else pd.concat([so, novye], ignore_index=True)
    for r in so.itertuples():
        if (r.variant, r.krug) not in kl:
            raise ValueError(f"открытый вариант {r.variant} (круг {r.krug}) не найден среди вариантов кругов")
    so["semejstvo_otcheta"] = [kl[(r.variant, r.krug)] for r in so.itertuples()]
    return _na_osnovnom_ryade(kat, so)


def _novye_otkrytiya(kat, tv, so, do_kruga):
    """Открытия без строки в `SVOD_OTKRYTIJ.csv` (№ 45+): по `VOROTA_REESTR.csv` и кругу из `tv`; разработка — строка закрытия t из `KRUG_<круг>.csv`.
    Нет `VOROTA_REESTR.csv` — таких открытий нет (каталог до K32a)."""
    p = Path(kat) / "VOROTA_REESTR.csv"
    if not p.exists():
        return pd.DataFrame()
    rows = []
    for r in pd.read_csv(p).drop_duplicates("variant").itertuples():
        k = tv[(tv["variant"] == r.variant) & (tv["krug"] <= do_kruga)]
        if r.variant in set(so["variant"]) or k.empty:
            continue
        n = int(k["krug"].min())
        kr = pd.read_csv(Path(kat) / f"KRUG_{n}.csv")
        z = kr[(kr["variant"] == r.variant) & (kr["ispolnenie"] == "zakrytie_t")]
        if len(z) != 1:
            raise ValueError(f"KRUG_{n}.csv: для {r.variant} / zakrytie_t найдено строк {len(z)}, нужна одна")
        rows.append({"variant": r.variant, "vremya": r.vremya, "krug": n, "S1_sharpe_razr": float(z.iloc[0]["S1_sharpe_izbytochnyj"]),
                     "S2_sharpe_razr": float(z.iloc[0]["S2_sharpe_izbytochnyj"])})
    return pd.DataFrame(rows)


def _znak(razr, vor):
    return int(math.copysign(1, razr) == math.copysign(1, vor))


def _na_osnovnom_ryade(kat, so):
    """Шарпы на воротах — на основном ряде ставки (`VOROTA_STAVKA.csv`, у открытий № 45+ — `VOROTA_<id>.csv`); прежний ряд — столбцы `…_prezh`.
    «Знак совпал» пересчитан по основному ряду; прежние числа `SVOD_OTKRYTIJ.csv` обязаны совпасть с прежним рядом файла ставки (иначе ошибка)."""
    ryady = ps.Ryady(kat)
    for c in ("S1", "S2"):
        so[f"{c}_sharpe_vorota_prezh"] = float("nan")
    for i, r in so.iterrows():
        bez = r.get("opredelenie_vorot", "s_dividendami") == "bez_dividendov"
        m1, m2, p1, p2 = ps.sharpe_vorota(ryady, r["variant"], bez)
        posle = ps.posle_smeny(ryady, r["variant"])               # открыт после смены ряда: в SVOD_OTKRYTIJ.csv уже основной ряд
        e1, e2 = (m1, m2) if posle else (p1, p2)
        if pd.notna(r["S1_sharpe_vorota"]) and (abs(r["S1_sharpe_vorota"] - e1) > ps.DOPUSK or abs(r["S2_sharpe_vorota"] - e2) > ps.DOPUSK):
            raise ValueError(f"{r['variant']}: ворота SVOD_OTKRYTIJ.csv ({r['S1_sharpe_vorota']}, {r['S2_sharpe_vorota']}) ≠ "
                             + (f"основной ряд VOROTA_{r['variant']}.csv ({m1}, {m2})" if posle else f"прежний ряд VOROTA_STAVKA ({p1}, {p2})"))
        so.loc[i, ["S1_sharpe_vorota", "S2_sharpe_vorota", "S1_sharpe_vorota_prezh", "S2_sharpe_vorota_prezh"]] = [m1, m2, p1, p2]
    zp = [all(_znak(r[f"{c}_sharpe_razr"], r[f"{c}_sharpe_vorota_prezh"]) for c in ("S1", "S2")) for _, r in so.iterrows()]
    zo = [all(_znak(r[f"{c}_sharpe_razr"], r[f"{c}_sharpe_vorota"]) for c in ("S1", "S2")) for _, r in so.iterrows()]
    if "znak_oba_sovpali" in so and so["znak_oba_sovpali"].notna().any():
        for v, a, b, o in zip(so["variant"], so["znak_oba_sovpali"], zp, zo):
            posle = ps.posle_smeny(ryady, v)                      # у открытых после смены знак в SVOD_OTKRYTIJ.csv — по основному ряду
            if pd.notna(a) and a != "" and int(a) != int(o if posle else b):
                raise ValueError(f"{v}: знак по SVOD_OTKRYTIJ.csv ({a}) ≠ знак по {'основному' if posle else 'прежнему'} ряду файла ставки ({int(o if posle else b)})")
    so["znak_oba_prezh"] = [int(x) for x in zp]
    so["znak_oba_sovpali"] = [int(x) for x in zo]
    so["min_vorota"] = so[["S1_sharpe_vorota", "S2_sharpe_vorota"]].min(axis=1)
    so["min_vorota_prezh"] = so[["S1_sharpe_vorota_prezh", "S2_sharpe_vorota_prezh"]].min(axis=1)
    return so


def svod(tv, so):
    """Таблица свода: строка на семейство (порядок `NAZVANIYA`) и «всего»; лучший на разработке — по min4, на воротах — по min(S1, S2)."""
    stroki = []
    for kl in [*NAZVANIYA, None]:
        x = tv if kl is None else tv[tv["semejstvo_otcheta"] == kl]
        o = so if kl is None else so[so["semejstvo_otcheta"] == kl]
        if len(x) == 0:
            continue
        r, w = _luchshij(x[~x["variant"].isin(DEFEKTNYE)], "min4"), _luchshij(o.assign(min4=o["min_vorota"]), "min4")
        wp = _luchshij(o.assign(min4=o["min_vorota_prezh"]), "min4")           # лучший на прежнем ряде ставки — как был в прежнем своде
        d = _luchshij(x, "min4")
        d = d if d["variant"] in DEFEKTNYE else None
        stroki.append({"semejstvo": kl or "vse", "nazvanie": NAZVANIYA.get(kl, "всего"), "variantov": len(x), "popytok": int(x["popytok"].sum()),
                       "vypolnili": int(x["vypolnil"].sum()), "otkryto": len(o), "znak_sovpal": int(o["znak_oba_sovpali"].sum()),
                       "razr_id": r["variant"], "razr_krug": int(r["krug"]), "razr_min4": float(r["min4"]), "razr_malo": int(r["malo"]),
                       "vorota_id": None if w is None else w["variant"], "vorota_S1": None if w is None else float(w["S1_sharpe_vorota"]),
                       "vorota_S2": None if w is None else float(w["S2_sharpe_vorota"]),
                       "defekt_id": None if d is None else d["variant"], "defekt_krug": None if d is None else int(d["krug"]),
                       "defekt_min4": None if d is None else float(d["min4"]), "znak_sovpal_prezh": int(o["znak_oba_prezh"].sum()),
                       "vorota_prezh_id": None if wp is None else wp["variant"], "vorota_prezh_S1": None if wp is None else float(wp["S1_sharpe_vorota_prezh"]),
                       "vorota_prezh_S2": None if wp is None else float(wp["S2_sharpe_vorota_prezh"])})
    return pd.DataFrame(stroki, columns=PORYADOK_STOLBCOV)


def _chislo(x, d=2, w=7):
    return "—".rjust(w) if pd.isna(x) else f"{x:{w}.{d}f}"


def tablica_md(sv):
    """Три части одной таблицы с одним первым столбцом (третья — ворота на прежнем ряде ставки); строка ≤ 60 знаков (иначе ошибка)."""
    a = [f"{'семейство':<22}{'вар.':>6}{'попыт.':>7}{'выполн.':>8}{'откр.':>6}{'знак':>6}"]
    b = [f"{'семейство':<22}{'разраб.':>8}{'мин.4':>7}{'ворота':>8}{'S1':>7}{'S2':>7}"]
    c = [f"{'семейство':<22}{'прежн.':>8}{'S1':>7}{'S2':>7}{'знак':>6}"]
    for r in sv.itertuples():
        a.append(f"{r.nazvanie:<22}{r.variantov:>6}{r.popytok:>7}{r.vypolnili:>8}{r.otkryto:>6}{r.znak_sovpal:>6}")
        rid = (r.razr_id + ("*" if r.razr_malo else "") + ("†" if pd.notna(r.defekt_id) else "")).rjust(8)
        b.append(f"{r.nazvanie:<22}{rid}{_chislo(r.razr_min4, 2, 7)}{(r.vorota_id or '—'):>8}{_chislo(r.vorota_S1)}{_chislo(r.vorota_S2)}")
        c.append(f"{r.nazvanie:<22}{(r.vorota_prezh_id or '—'):>8}{_chislo(r.vorota_prezh_S1)}{_chislo(r.vorota_prezh_S2)}{r.znak_sovpal_prezh:>6}")
    for s in a + b + c:
        if len(s) > SHIRINA:
            raise ValueError(f"строка свода {len(s)} знаков > {SHIRINA}: {s!r}")
    return a, b, c


def izmeneniya_znaka(so):
    """Строки о том, у кого знак «оба совпали» при смене ряда ставки изменился (пусто — нигде не изменился)."""
    x = so[so["znak_oba_sovpali"] != so["znak_oba_prezh"]]
    return [f"{r.variant}: основной ряд {int(r.znak_oba_sovpali)}, прежний {int(r.znak_oba_prezh)}" for r in x.itertuples()]


def oglovorka_defekt(sv):
    """Строки оговорки: лучший по семейству вариант с признанным изъяном (его значение в таблицу не идёт); пусто, если таких нет."""
    return [f"- {r.nazvanie}: лучший на разработке по всему семейству — {r.defekt_id} (круг {int(r.defekt_krug)}, мин.4 {r.defekt_min4:.2f}) — вариант с признанным изъяном "
            f"(`PRAVILA_2.md`, строка 94: смешивает вечернее закрытие бумаги с дневным закрытием индекса; ранние круги без дивидендов, шкала 252); в таблицу идёт {r.razr_id} (круг {int(r.razr_krug)}), "
            f"{r.defekt_id} не открывался, его значение с последующими кругами не сопоставимо."
            for r in sv.itertuples() if pd.notna(r.defekt_id)]


def tekst_md(sv, n=DO_KRUGA, izm=()):
    a, b, c = tablica_md(sv)
    vse = sv[sv["semejstvo"] == "vse"].iloc[0]
    k = int(vse["otkryto"])
    return "\n".join([
        f"# Свод по семействам за {n} кругов{'' if n == DO_KRUGA else f' (круги 1–{n})'} (К-032 п. 3)", "",
        f"Источники: `KRUG_1.csv` … `KRUG_{n}.csv`, `varianty/<id>.json`, `SVOD_OTKRYTIJ.csv`. Построено `svod_semejstv.py`; ничего не пересчитывалось.", "",
        "Часть 1. Сколько и что прошло", "```", *a, "```", "",
        "Часть 2. Лучшее на разработке и на 2022 — 03.02.2026 (основной ряд ставки)", "```", *b, "```", "",
        "Часть 3. Ворота на прежнем ряде ставки (прежние числа)", "```", *c, "```", "",
        "## Ставка (К-034)",
        "- Основной ряд ставки — ключевая по датам вступления: части 1–2 (столбцы «знак», «ворота», S1, S2). Часть 3 — прежний ряд, прежние числа: лучший на прежнем ряде, "
        "его Шарпы и знак. Источники: `VOROTA_STAVKA.csv` (44 первых открытия; оба ряда), `VOROTA_<id>.csv` (открытия № 45+, столбцы `…_prezhnyaya_stavka`). "
        "На разработке ряд ставки тот же (побитно), столбцов «прежн.» там нет.",
        f"- Знак совпал (оба, из {k}): основной ряд {int(vse['znak_sovpal'])}, прежний {int(vse['znak_sovpal_prezh'])}; "
        + ("знак изменился у: " + "; ".join(izm) + "." if izm else "знак не изменился ни у одного открытия."), "",
        "## Определения столбцов",
        "- **вар.** — вариантов в кругах (вариант, повторённый в двух кругах, считается дважды: E02, E03, E06, E11 — круги 5 и 7); **попыт.** — строки `KRUG_N.csv`: вариант × исполнение.",
        "- **выполн.** — вариант не «мало сделок» и Шарп S1 и S2 > 0,5 при обоих исполнениях (закрытие t и следующий бар): (а)+(б) на разработке 27.03.2015–30.12.2021.",
        "- **откр.** — открытых ворот (по одному на вариант); **знак** — у открытых знак Шарпа S1 и S2 на 2022 — 03.02.2026 совпал со знаком на разработке (`znak_oba_sovpali`).",
        "- **разраб.**, **мин.4** — вариант с наибольшим из «наименьших из четырёх Шарпов» (S1, S2 × два исполнения) среди ВСЕХ вариантов семейства, не только выполнивших (а), но без вариантов с признанным изъяном (C15, D06, D07, D22: `PRAVILA_2.md`, строка 94); `*` — вариант «мало сделок»; `†` — в семействе был вариант с изъяном и бо́льшим значением (оговорка ниже).",
        "- **ворота**, S1, S2 — открытый вариант семейства с наибольшим min(S1, S2) на 2022 — 03.02.2026 (закрытие t, определение ворот, основной ряд ставки); "
        "в части 3 — то же на прежнем ряде (**прежн.**, S1, S2, **знак**).", "",
        "## Оговорки",
        f"- Круги 1–6 считались без дивидендов, круги 7–{n} — с дивидендами (основной файл `KRUG_N.csv`, двойник `_bezdiv` рядом, в свод не входит); шкала «в год» у ранних кругов — 252, у поздних — календарная: числа разных кругов сопоставимы только по знаку и порядку.",
        f"- Условие (а)+(б) приложено ко всем кругам одинаково, по определению круга (без дивидендов у 1–6, с дивидендами у 7–{n}), как записано в файлах кругов.",
        f"- Лучший открытый — отобран по {k} открытиям: лучший из K открытых завышен отбором. Отложенная выборка 02.03–10.11.2026 не открывалась.",
        f"- Семейство — укрупнённое по полям JSON (правило ниже); для {k} открытых совпадает с `SEMEJSTVA_OTCHETA.csv` (тест).",
        *oglovorka_defekt(sv), "",
        "## Спорные отнесения неоткрытых вариантов",
        "Для этих значений полей среди 44 открытых точного соответствия нет, отнесены по смыслу; на счёт открытых не влияет, на «вар.», «попыт.», «выполн.» и «разраб.» — влияет:",
        *[f"- {p}: {', '.join(ids)} ({len(ids)}) → {NAZVANIYA[sem]}." for p, ids, sem in SPORNYE],
        "- Ансамблевые F01–F08, J13 идут по базе (их члены — сетка параметров одной базы); внутридневные A13–A33 (10m, 1h, 4h; база `cena`) — в «собственную цену» без разделения по таймфрейму.", "",
        "## Правило укрупнения (по полям JSON, в таком порядке)",
        "1. ключ `sborka` → сборка; 2. блок `rang` / `razryv_div` / `nochnoj` / `razryv_otkr` в S1 или S2 → ранг / дивидендный разрыв / ночной возврат / разрыв на открытии;",
        "2а. блок `impuls` / `lozhnyj_proboj` → импульс первого часа / ложный пробой уровня; поле `dop.obem_z` / `dop.ibs` / `dop.shirota` в S1 или S2 → объёмная кульминация / "
        "положение закрытия / широта рынка (карточки 22 и 23; эти варианты в «собственную цену» не попадают);",
        "3. `tf_signala = 1w` → недельные бары; 4. иначе по `vhod.baza`: нет базы, `cena`, `dohodnost` → собственная цена; `otnositelno_indeksa`, `dohodnost_otn` → отставание от индекса;",
        "`ostatok_beta`, `ostatok_beta_gruppy` → бета к индексу; `ostatok_dva` (остаток после индекса и отрасли) → отрасль; `otnositelno_gruppy` → корзина 16 бумаг при `gruppy = vse`, иначе отрасль.",
        "Ансамбль («члены» — сетка параметров одной базы) идёт по своей базе. Значения базы, которых нет среди открытых, отнесены по смыслу: `dohodnost` (падение собственной цены),",
        "`dohodnost_otn` (падение относительно индекса), `ostatok_beta_gruppy`, `ostatok_dva`, `otnositelno_gruppy` с `gruppy = pary` (пары — как отрасль).", ""])


def postroit(vhod, out, do_kruga=DO_KRUGA):
    """Читает `vhod` (круги ≤ do_kruga), пишет три файла в `out` (при do_kruga ≠ 19 — с суффиксом `_N`); возвращает таблицу свода."""
    tv = tablica_variantov(vhod, do_kruga)
    so = otkrytye(vhod, tv, do_kruga)
    sv = svod(tv, so)
    out = Path(out)
    sfx = "" if do_kruga == DO_KRUGA else f"_{do_kruga}"
    tv[["variant", "krug", "semejstvo_karty", "semejstvo_otcheta"]].to_csv(out / f"SEMEJSTVA_VSEH{sfx}.csv", index=False)
    sv.to_csv(out / f"SVOD_SEMEJSTV{sfx}.csv", index=False)
    (out / f"SVOD_SEMEJSTV{sfx}.md").write_text(tekst_md(sv, do_kruga, izmeneniya_znaka(so)), encoding="utf-8")
    return sv


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="docs/plany/kontr/pravila")
    ap.add_argument("--do-kruga", type=int, default=DO_KRUGA, help="свод за круги 1–N (по умолчанию 19)")
    ap.add_argument("--vhod", default=None, help="каталог входов (по умолчанию — --out)")
    a = ap.parse_args(argv)
    postroit(a.vhod or a.out, a.out, a.do_kruga)


if __name__ == "__main__":
    main()
