"""Л1 (Ж-332): подраздел «механический компонент цели» отчёта владельцу R13 и позже — дивидендный сигнал K1s как вторая линия.

Сигнал в основной выпуск не включён; основные сравнения гибрида — без сигнала. Здесь: (и1в) все четыре модели с сигналом на h1; (и1в2) h5 справочно (порог строк не достигнут);
(и1в3) плацебо в обеих версиях (прежняя и новая R из `K1S_UST.md`); (и1в4) таблица включения — Холм основной версии (m из `K1S_VKL_H1.csv`, как в выпуске), с сигналом и без.
Числа — из файлов (`K1S_DEV.md`, `K1S_FULL.csv`, `K1S_VKL_H1.csv`, `K1_POTOLOK.csv`, `K1S_UST.md`, `SVOD/TSELI.csv`, манифесты FIX), в текст модуля не вписываются; принцип — слова Ж-332 из файла блока.
Закрытые отчёты R10–R12 этих разделов не содержат (`r11res.research` подключает их с R13).
"""
from __future__ import annotations

import re

from models_v2.gl3v.t4k1u import spec as K1U

from . import itog
from .r11 import col, md_rows, ru, status_line
from .r11chk import OUT
from .render import Section
from .src import DASH, P, OtdError, Src, fmt, fp, num
from .t1 import roles

K1S_DEV, K1S_FULL, K1S_VKL, K1_POT = P + "T4/K1/K1S_DEV.md", P + "T4/K1/K1S_FULL.csv", P + "T4/K1/K1S_VKL_H1.csv", P + "T4/K1/K1_POTOLOK.csv"
K1S_VKL_MD, K1S_UST = P + "T4/K1/K1S_VKL_H1.md", P + "T4/K1/K1S_UST.md"
ZH332 = "docs/zadaniya/2026-12-02_gl3_zh332_blok.md"
MODELS = (("HAR-J", "HARJ"), ("XGBoost", "XGB"), ("LightGBM", "LGBM"))
POT_ROWS = (("гибрид F5c", "Гибрид (F5c)"), ("HAR-J", "HAR-J"), ("HAR-C", "HAR-C"), ("XGBoost", "XGBoost"), ("LightGBM", "LightGBM"))
TOL = 1e-9
NO_GOALS = "нет — с сигналом, в основной выпуск не включён"
NOT_REACHED = "не достигнута"


def _one(rows: list, what: str, **kw) -> dict:
    got = [r for r in rows if all(str(r.get(k)) == str(v) for k, v in kw.items())]
    if len(got) != 1:
        raise OtdError(f"{what}: нужна одна строка {kw}, найдено {len(got)}")
    return got[0]


def _same(a: float, b: float, what: str):
    if abs(a - b) > TOL:
        raise OtdError(f"{what}: {a} ≠ {b} — источники расходятся")


def _principle(src: Src) -> str:
    ln = next((x.strip() for x in src.lines(ZH332) if x.startswith("Общий принцип:")), None)
    if ln is None:
        raise OtdError(f"{ZH332}: нет строки «Общий принцип:»")
    return ln


def _sp(n: int) -> str:
    """Число с пробелом между тысячами (10 000)."""
    return f"{n:,}".replace(",", " ")


def _threshold(src: Src) -> str:
    m = re.search(r"Порог «строк t⁺ = гэп ≥ (\d+)»", "\n".join(src.lines(K1S_DEV)))
    if m is None:
        raise OtdError("K1S_DEV.md: нет порога «строк t⁺ = гэп ≥ N»")
    return m.group(1)


def main_section(src: Src, rel: int) -> Section:
    dev = src.lines(K1S_DEV)
    h1, b1 = md_rows(dev, r"^## 1\. R1", "K1S_DEV.md")
    r1 = next(r for r in b1 if r[col(h1, "h", "K1S_DEV.md")] == "1")
    h4, b4 = md_rows(dev, r"^## 4\.", "K1S_DEV.md")
    dev_model = {}
    for name, key in MODELS:
        r = next((x for x in b4 if x[col(h4, "h", "K1S_DEV.md")] == "1" and x[col(h4, "ряд", "K1S_DEV.md")].startswith(key)), None)
        if r is None:
            raise OtdError(f"K1S_DEV.md разд. 4: нет строки h1 {key}")
        dev_model[name] = (r[col(h4, "М17 без K1s", "K1S_DEV.md")], r[col(h4, "М17 с K1s", "K1S_DEV.md")])
    vkl = src.csv(K1S_VKL)
    ful = src.csv(K1S_FULL)

    def v(window: str, variant: str, model: str) -> dict:
        return _one(vkl, "K1S_VKL_H1.csv", window=window, variant=variant, model=model, h="1")
    fa = _one(ful, "K1S_FULL.csv", family="A", h="1", window="full")
    fb = _one(ful, "K1S_FULL.csv", family="B", h="1", window="full")
    hy_full = num(v("full", "с сигналом", "HAR-J")["m17_hybrid"])
    _same(hy_full, num(fa["m17_new"]), "М17 full гибрида с сигналом (K1S_VKL_H1.csv и K1S_FULL.csv)")
    _same(num(v("full", "с сигналом", "LightGBM")["m17_model"]), num(fb["m17_base"]), "М17 full LightGBM + K1s (K1S_VKL_H1.csv и K1S_FULL.csv)")
    fix = src.json(P + "FIX/FIX_h1.json")
    goals = {(m, h): (cur, g) for m, h, sid, cur, g in itog.goal_rows(src)}
    _, g_h1 = goals[("Гибрид", 1)]
    dev_hy_base, dev_hy_sig = r1[col(h1, "М17 база", "K1S_DEV.md")], r1[col(h1, "М17 K1s", "K1S_DEV.md")]
    over = (hy_full / g_h1 - 1) * 100
    if over <= 0:
        raise OtdError("гибрид h1 с сигналом не выше цели: формулировка «цель не достигнута» требует решения владельца")
    cols = ["Модель", "Версия", "М17 dev, без сигнала", "М17 dev, с K1s", "М17 full, без сигнала", "М17 full, с K1s", "М17 2022–2025, без сигнала", "М17 2022–2025, с K1s",
            "В таблице целей «Итог»", "Цель Ж-312", "Источник"]
    src_all = f"{K1S_DEV}; {K1S_VKL}; {K1S_FULL}"
    rows = [["Гибрид h1 + K1s", f"{fix['hybrid']['id']} + K1s", ru(dev_hy_base), ru(dev_hy_sig), fmt(num(v("full", "без сигнала", "HAR-J")["m17_hybrid"])), fmt(hy_full),
             fmt(num(v("2022–2025", "без сигнала", "HAR-J")["m17_hybrid"])), fmt(num(v("2022–2025", "с сигналом", "HAR-J")["m17_hybrid"])), NO_GOALS,
             f"{fmt(g_h1, 3)} — {NOT_REACHED} (с сигналом выше цели на {fmt(over, 1)} %)", src_all]]
    for name, key in MODELS:
        ex = roles(fix, name, 1)["exact"]["series_id"]
        rows.append([f"{name} h1 + K1s", f"{ex} + K1s (точная)", ru(dev_model[name][0]), ru(dev_model[name][1]), fmt(num(v("full", "без сигнала", name)["m17_model"])),
                     fmt(num(v("full", "с сигналом", name)["m17_model"])), fmt(num(v("2022–2025", "без сигнала", name)["m17_model"])), fmt(num(v("2022–2025", "с сигналом", name)["m17_model"])),
                     NO_GOALS, DASH, src_all])
    ff, fo = _one(ful, "K1S_FULL.csv", family="A", h="1", window="2022-2025"), _one(ful, "K1S_FULL.csv", family="B", h="1", window="2022-2025")
    note = (f"{status_line(src, K1S_DEV)} Вторая линия (Ж-332): сигнал K1s в основной выпуск не включён, основные сравнения гибрида остаются без сигнала — разделы (г), (е3). "
            f"Гибрид h1 с сигналом — {fmt(hy_full)} на full: лучший достигнутый результат, **с сигналом**. Цель {fmt(g_h1, 3)} не достигнута (с сигналом выше цели на {fmt(over, 1)} %); в таблицу целей «Итог» он не входит. "
            f"{_principle(src)} Механический компонент цели: известный заранее дивидендный гэп в RV по нескорректированным ценам, а не улучшение прогноза волатильности. "
            f"Окно 2022–2025 — просмотр, не для отбора: здесь, как в `K1S_VKL_H1.md`, t⁺ ≥ 01.01.2022 (T = {_one(vkl, 'K1S_VKL_H1.csv', window='2022–2025', variant='с сигналом', model='HAR-J', h='1')['T']}); "
            f"в `K1S_FULL.md` окно на одну дату короче (T = {ff['T']}): гибрид {fmt(num(ff['m17_new']))}, LightGBM + K1s {fmt(num(fo['m17_base']))}. Проценты, не bps.")
    return Section(f"(и1в) Механический компонент цели: дивидендный сигнал K1s на h1, все четыре модели ({OUT} R{rel}; вторая линия, Ж-332)", cols, rows, key=1, tag="(и1в)", note=note)


def h5_section(src: Src, rel: int) -> Section:
    thr = _threshold(src)
    pot = src.csv(K1_POT)
    rows = []
    for key, label in POT_ROWS:
        b = _one(pot, "K1_POTOLOK.csv", table="potolok", h="5", base=key, window="dev", variant="K1s")
        n = int(float(b["n_rows"]))
        st = f"справочно: {n} строк < {thr} — ступень не исполняется (порог не менялся)" if n < int(thr) else f"справочно: {n} строк ≥ {thr}"
        rows.append([label, fmt(num(b["m17_base"])), fmt(num(b["m17_var"])), fmt(num(b["delta_pct"]), 2), str(n), thr, st, K1_POT])
    note = (f"h5 — справочно (Ж-332): порог «строк t⁺ = гэп ≥ {thr}» объявлен до счёта и не менялся, решения по h5 не принимаются; full для h5 не считался. Слой K1s поверх рядов dev, строки K1s `K1_POTOLOK.csv`.")
    return Section(f"(и1в2) K1s на h5, справочно: порог строк не достигнут ({OUT} R{rel}; вторая линия, Ж-332)", ["Модель", "М17 dev, без сигнала", "М17 dev, с K1s", "Δ, %", "Строк слоя", "Порог строк", "Статус", "Источник"],
                   rows, key=1, tag="(и1в2)", note=note)


def placebo_section(src: Src, rel: int) -> Section:
    lines = src.lines(K1S_UST)
    hp, bp = md_rows(lines, r"^- Вердикт «по Холму»", "K1S_UST.md")
    hv, bv = md_rows(lines, r"^Вердикт на dev", "K1S_UST.md")
    ver = {}
    for r in bv:
        h = r[col(hv, "h", "K1S_UST.md")].split()[0]
        rr = re.search(r"R = ([\d ]+)", r[col(hv, "версия", "K1S_UST.md")])
        if rr is None:
            raise OtdError("K1S_UST.md: в таблице вердикта нет «R = …»")
        ver[(h, rr.group(1).replace(" ", ""))] = (r[col(hv, "вердикт по сырым p", "K1S_UST.md")], r[col(hv, "вердикт по Холму", "K1S_UST.md")])
    ix = {n: col(hp, n, "K1S_UST.md") for n in ("h", "окно", "версия", "R", "зерно", "Δ факт", "среднее Δ", "макс Δ", "перестановок с Δ", "p перестановки", "p Холма")}
    rows = []
    for r in bp:
        h, w, rn = r[ix["h"]], r[ix["окно"]], r[ix["R"]]
        v = ver.get((h, rn)) if w == "dev" else None
        rows.append([h, "основной" if h == "1" else "справочно", w, r[ix["версия"]].replace("**", ""), rn, r[ix["зерно"]], ru(r[ix["Δ факт"]]), ru(r[ix["среднее Δ"]]), ru(r[ix["макс Δ"]]),
                     r[ix["перестановок с Δ"]], ru(r[ix["p перестановки"]]), ru(r[ix["p Холма"]]), ru(v[0].replace("**", "")) if v else DASH, ru(v[1].replace("**", "")) if v else DASH, K1S_UST])
    rvals = sorted({int(x[4]) for x in rows})
    if len(rvals) != 2 or rvals[0] != K1U.R_PERM:
        raise OtdError(f"K1S_UST.md: нужны обе версии плацебо (прежняя R = {K1U.R_PERM} и новая), найдено R = {rvals}")
    m_h = K1U.n_pairs()                                                    # число регистрируемых пар — из перечня `t4k1u.spec`, оно же в `K1S_UST.md`
    r_old, r_new = rvals                                                   # прежнее R (равно `spec.R_PERM`) и новое — из строк таблицы `K1S_UST.md`
    cols = ["h", "Роль", "Окно", "Версия", "R перестановок", "Зерно", "Δ факт, %", "Среднее Δ перестановок, %", "Макс Δ перестановок, %", "Перестановок с Δ ≥ факта", "p перестановки", f"p Холма (m = {m_h})",
            "Вердикт dev по сырым p", "Вердикт dev по Холму", "Источник"]
    note = (f"Плацебо-перестановка в обеих версиях (Ж-332): прежняя R = {r_old} и R = {_sp(r_new)} — отступление от предрегистрации 1, записанное до счёта (`K1S_UST.md`, разд. 7). Решения — по dev; full — просмотр; h5 — справочно. "
            f"Формула p = (1 + #{{Δ_плацебо ≥ Δ_факт}}) / (R + 1); при R = {r_old} p не меньше 1/{r_old + 1}, с Холмом m = {m_h} условие (д) недостижимо — причина отступления.")
    return Section(f"(и1в3) Плацебо K1s в обеих версиях, R = {r_old} и R = {_sp(r_new)} ({OUT} R{rel}; вторая линия, Ж-332)", cols, rows, key=5, tag="(и1в3)", note=note)


def inclusion_section(src: Src, rel: int) -> Section:
    vkl = src.csv(K1S_VKL)
    rows = []
    for w in ("full", "2022–2025"):
        for name in ("HAR-J", "XGBoost", "LightGBM"):
            a = _one(vkl, "K1S_VKL_H1.csv", window=w, variant="без сигнала", model=name, h="1")
            b = _one(vkl, "K1S_VKL_H1.csv", window=w, variant="с сигналом", model=name, h="1")
            if {a["m_main"], b["m_main"]} != {a["m_main"]}:
                raise OtdError("K1S_VKL_H1.csv: основное m без сигнала и с сигналом различается")
            rows.append([w, name, fmt(num(a["delta_pct"]), 2), fp(a["p_holm_m9"]), a["m_main"], fmt(num(b["delta_pct"]), 2), fp(b["p_holm_m9"]), b["m_main"], fp(a["p_holm"]), fp(b["p_holm"]), K1S_VKL])
    mm, mr = rows[0][4], _one(vkl, "K1S_VKL_H1.csv", window="full", variant="с сигналом", model="HAR-J", h="1")["m_ref"]
    missing = [r for r in src.lines(K1S_VKL_MD)]
    hd, body = md_rows(missing, r"^## Пары без ряда с сигналом", "K1S_VKL_H1.md")
    miss = "; ".join(f"{r[0]} — {r[1]}" for r in body)
    mr = str(int(float(mr)))
    cols = ["Окно", "Модель", "Δ без сигнала, %", "p Холма без сигнала (основная)", "m (без сигнала)", "Δ с сигналом, %", "p Холма с сигналом (основная)", "m (с сигналом: 3 пары h1 + 6 пар h5, h22 без сигнала)",
            f"p Холма без сигнала, поправка на {mr} сравнения (справочно)", f"p Холма с сигналом, поправка на {mr} сравнения (справочно)", "Источник"]
    note = (f"Таблица включения (Ж-332): гибрид h1 против точных моделей. Основная версия Холма — m = {mm}, как в выпуске (3 горизонта × 3 модели, семейство «точная», `STAT/R11_ZNACH.csv`); без сигнала p Холма сверены с R11. "
            f"С сигналом то же m = {mm}: 3 пары h1 с сигналом и 6 пар h5, h22 без сигнала — слой K1s там не применяется, ряда с K1s на full нет, эти 6 пар те же, что в выпуске; пары без ряда с сигналом не считались: {miss}. "
            f"Версия с поправкой на {mr} сравнения — справочно, отдельными столбцами. Решение о включении сигнала — владельца (класс A).")
    return Section(f"(и1в4) Таблица включения сигнала: Холм m = {mm} как в выпуске, с сигналом и без ({OUT} R{rel}; вторая линия, Ж-332)", cols, rows, key=2, tag="(и1в4)", note=note)


def sections(src: Src, rel: int) -> list:
    return [main_section(src, rel), h5_section(src, rel), placebo_section(src, rel), inclusion_section(src, rel)]
