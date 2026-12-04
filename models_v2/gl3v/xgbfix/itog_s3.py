"""Раздел 3: устойчивость h22 (`UPR8.XG22.L6`, лист h22); таблицы — из csv листа, вердикт — из VERDIKT.csv."""
from __future__ import annotations

import re

from . import itog_s3b as S3B
from . import itog_text as T
from .itog_base import Data, frac_pct, md_table, pct
from .itog_s0 import row_of, version_id

H = "h22/"
WLAB = {"osn": "основное", "strict": "строгое", "nowk": "без выходных сессий"}
FOUT = {"П1": "М17 full", "П2": "наибольшее «без бумаги»", "П4": "доля выборок с М17* ≥ цели", "П5": "наибольшее по зёрнам"}


def prereg_commit(D: Data) -> str:
    p = D.base / "h22/OTCHET.md"
    m = re.search(r"коммит ([0-9a-f]{7,})", p.read_text(encoding="utf-8")) if p.exists() else None
    return m.group(1) if m else D.gap("h22/OTCHET.md", "нет номера коммита правил")


def cond_table(D: Data, window: str) -> list[str]:
    rows = []
    for r in D.find(H + "VERDIKT.csv", window=window):
        if r["id"] == "ВЕРДИКТ":
            continue
        frac = r["id"] == "П4"
        val, th = D.num(r, "value"), D.num(r, "threshold")
        rows.append([r["id"], r["rule"], frac_pct(val) if frac and val is not None else D.d(r, "value"),
                     frac_pct(th) if frac and th is not None else D.d(r, "threshold", 3), T.flag_word(T.truthy(r["ok"]))])
    return md_table(["условие", "правило", "значение", "порог", "итог"], rows)


def verdict_block(D: Data) -> list[str]:
    ver = version_id(D, row_of(D, "cur", 22))
    v = D.one(H + "VERDIKT.csv", window="osn", id="ВЕРДИКТ")
    s = D.one(H + "VERDIKT.csv", window="strict", id="ВЕРДИКТ")
    out = [f"Объект: {ver}. Правила и пороги записаны до счёта (коммит {prereg_commit(D)}, `docs/plany/xgb/PRAVILA.md`, раздел «Лист H22»); модель не менялась и не переобучалась.", "",
           f"**Вердикт: {D.txt(v, 'rule')}.**", ""] + cond_table(D, "osn")
    out += ["", f"Справочно, строгое окно: {D.txt(s, 'rule')}.", ""] + cond_table(D, "strict")
    return out


def year_table(D: Data) -> list[str]:
    wo = {r["year_removed"]: r for r in D.find(H + "P3_BEZ_GODA.csv", window="osn")}
    rows = []
    for r in D.find(H + "P3_PO_GODAM.csv", window="osn"):
        if r["year"] == "итого":
            continue
        rows.append([r["year"], D.i(r, "n_rows"), D.d(r, "pooled"), D.d(r, "m17_year"), D.fr(r, "share_rows", 1), D.fr(r, "share_m17", 1),
                     D.d(wo.get(r["year"]), "m17_without")])
    tot = D.one(H + "P3_PO_GODAM.csv", window="osn", year="итого")
    rows.append(["итого", D.i(tot, "n_rows"), D.d(tot, "pooled"), D.d(tot, "m17_year"), "", "", ""])
    head = ["год", "строк", "годовое пулом", "М17 года", "доля суммы потерь строк", "доля суммы годовых М17", "М17 без года"]
    return md_table(head, rows) + ["", "В строке «итого»: годовое пулом — D1 того же ряда, М17 года — М17 full. Порога у таблицы нет (цель задана на среднее за все годы)."]


def ticker_table(D: Data) -> list[str]:
    wo = {r["ticker"]: r for r in D.find(H + "P2_BEZ_BUMAGI.csv", window="osn")}
    rows = []
    for r in sorted(D.table(H + "P6_PO_BUMAGAM.csv"), key=lambda r: int(r["rank_desc"])):
        w = wo.get(r["ticker"])
        rows.append([r["rank_desc"], r["ticker"], D.d(r, "q"), D.i(r, "n_rows"), D.fr(r, "share", 1), D.d(w, "m_without"), T.flag_word(T.truthy(w["ok"])) if w else "?"])
    head = ["ранг (по убыванию потери)", "бумага", "средняя потеря бумаги", "строк", "доля в М17", "М17 без бумаги", "≤ цели"]
    return md_table(head, rows)


def seeds_table(D: Data) -> list[str]:
    rows = [[r["seed"], D.d(r, "m17_osn"), D.d(r, "m17_strict"), T.flag_word(T.truthy(r["ok_osn"]))] for r in D.table(H + "P5_ZERNA.csv")]
    return md_table(["зерно", "М17 full (основное)", "М17 full (строгое)", "≤ цели (основное)"], rows)


def boot_table(D: Data) -> list[str]:
    rows = []
    for r in D.table(H + "P4_BUTSTRAP.csv"):
        rows.append([WLAB.get(r["window"], r["window"]), r["scheme"], r["B"], r["seed"], D.fr(r, "share_ge"), D.d(r, "p05"), D.d(r, "p50"), D.d(r, "p95")])
    out = md_table(["окно", "схема", "выборок", "seed", "доля выборок с М17* ≥ цели", "М17* p05", "М17* p50", "М17* p95"], rows)
    chk = D.table(H + "P4_SVERKA_BOOT.csv")
    bad = [r["item"] for r in chk if (r.get("diff") or "").strip() not in ("0", "0.0")]
    out += ["", f"Сверка с прямым вызовом `boot_m17`: строк {len(chk)}, расхождений {len(bad)}" + (": " + "; ".join(bad) if bad else "") + "."]
    return out


def dates_block(D: Data) -> list[str]:
    s = {r["item"]: r for r in D.table(H + "P8_SVODKA.csv")}
    out = [f"- Дат прогноза в окне: {D.i(s.get('n_dates'), 'value')}.",
           f"- Половину М17 дают {D.i(s.get('dates_to_50'), 'value')} дат ({D.fr(s.get('share_dates_50'), 'value')}); 80 % — {D.i(s.get('dates_to_80'), 'value')} дат ({D.fr(s.get('share_dates_80'), 'value')}).",
           f"- Первая по вкладу дата {D.txt(s.get('top_date'), 'value')}: вклад {D.d(s.get('top_contrib'), 'value')} из М17 {D.d(s.get('m17'), 'value')} ({D.fr(s.get('top_share'), 'value')}).", ""]
    top = [r for r in D.table(H + "P8_TOP10.csv") if int(r["rank"]) <= 5]
    out += md_table(["ранг", "дата прогноза", "дата цели", "вклад в М17", "доля", "накопленная доля", "бумаг выше своей медианной потери"],
                    [[r["rank"], r["date"], r["tplus"], D.d(r, "contrib"), D.fr(r, "share"), D.fr(r, "cum_share"), f"{r['n_above_median']} из {r['n_tickers']}"] for r in top])
    out += ["", "М17 без худших по вкладу дат (строки убраны, n_i пересчитаны):", ""]
    out += md_table(["убрано дат", "М17", "изменение, %", "убраны"], [[r["k"], D.d(r, "m17_without"), D.pc(r, "change_pct", 1, True), r.get("removed", "")] for r in D.table(H + "P8_BEZ_DAT.csv")])
    out += ["", "Бутстрап (блок и seed основной схемы): доля выборок с М17* ≥ цели по числу вхождений первой по вкладу даты в выборку:", ""]
    out += md_table(["вхождений даты", "выборок", "доля выборок", "доля с М17* ≥ цели внутри группы", "доля от всех таких выборок"],
                    [[r["group"], D.i(r, "n"), D.fr(r, "prob"), D.fr(r, "share_ge_cond"), D.fr(r, "share_of_all_ge")] for r in D.table(H + "P8_BUTSTRAP_DATA.csv")])
    return out


def reference_block(D: Data) -> list[str]:
    ver = version_id(D, row_of(D, "cur", 22))
    rows = []
    p2 = {(r["version"], r["window"]): r for r in D.table(H + "P2_SVODKA.csv")}
    p4 = {r["window"]: r for r in D.table(H + "P4_BUTSTRAP.csv") if "основная" in r["scheme"]}
    for w in ("osn", "strict", "nowk"):
        r1 = D.one(H + "P1_TOCHKA.csv", version=ver, window=w)
        r2 = p2.get((ver, w))
        rows.append([WLAB[w], D.i(r1, "n_rows"), D.d(r1, "m17"), D.d(r1, "d1"), f"{D.d(r2, 'min')} ({r2['min_ticker']}) … {D.d(r2, 'max')} ({r2['max_ticker']})" if r2 else "?",
                     f"{D.i(r2, 'n_ok')} из {D.i(r2, 'n')}" if r2 else "?", D.fr(p4.get(w), "share_ge") if w in p4 else "—"])
    out = md_table(["окно", "строк", "М17", "D1", "«без бумаги»: от … до", "≤ цели", "бутстрап, блок основной: доля ≥ цели"], rows)
    wk = {r["item"]: r for r in D.table(H + "P7_VYHODNYE.csv")}
    out += ["", f"Выходная сессия — дата прогноза в субботу или воскресенье: {D.i(wk.get('rows_weekend'), 'value')} строк из {D.i(wk.get('rows_osn'), 'value')}, "
            f"{D.i(wk.get('dates_weekend'), 'value')} дат; до 2025 года — {D.i(wk.get('rows_weekend_before_2025'), 'value')} строк, {D.i(wk.get('dates_weekend_before_2025'), 'value')} дат "
            f"(воскресений среди них {D.i(wk.get('rows_sunday_before_2025'), 'value')}; остальное — рабочие субботы по переносу)."]
    return out


def sverka_block(D: Data) -> list[str]:
    ver = version_id(D, row_of(D, "cur", 22))
    rows = []
    for r in D.table(H + "SVERKA.csv"):
        mark = " (текущая)" if r["version"] == ver else ""
        rows.append([r["id"], r["claim"], r["applies_to"], r["version"] + mark, r["quantity"], D.d(r, "prior") if r.get("prior") else "—", D.d(r, "computed"), r["status"]])
    return md_table(["№", "прежнее утверждение", "к какой версии относилось", "версия расчёта", "величина", "прежнее число", "пересчёт", "статус"], rows)


def d1_block(D: Data) -> list[str]:
    goal = D.goal("full", 22)
    rows = []
    for r in D.find(H + "P1_TOCHKA.csv", window="osn"):
        m, d = D.num(r, "m17"), D.num(r, "d1")
        rows.append([r["version"], D.d(r, "m17"), pct(T.dev_pct(m, goal), 2, True) if m and goal else "?", D.d(r, "d1"), pct(T.dev_pct(d, goal), 2, True) if d and goal else "?",
                     f"{T.reach(m, goal)} / {T.reach(d, goal)}" if m and d and goal else "?"])
    return md_table(["версия", "М17 full", "отклонение М17 от цели", "D1 того же ряда", "отклонение D1 от цели", "цель по М17 / по D1"], rows)


def section3(D: Data) -> list[str]:
    out = ["## 3. Устойчивость цели h22 (лист h22)", ""] + verdict_block(D)
    out += ["", "### 3.1. По годам (основное окно)", ""] + year_table(D)
    out += ["", "### 3.2. По бумагам и без каждой бумаги", ""] + ticker_table(D)
    out += ["", "### 3.3. Зёрна", ""] + seeds_table(D)
    out += ["", "### 3.4. Бутстрап М17 по датам и другие схемы", ""] + boot_table(D)
    out += ["", "### 3.5. Вклад дат прогноза", ""] + dates_block(D)
    out += ["", "### 3.6. Справочно: строгое окно и окно без выходных сессий", ""] + reference_block(D)
    out += ["", "### 3.7. Сверка прежних утверждений", ""] + sverka_block(D)
    out += ["", "### 3.8. М17 и D1 одного ряда рядом с целью", ""] + d1_block(D)
    out += [""] + S3B.circle2_blocks(D)
    return out
