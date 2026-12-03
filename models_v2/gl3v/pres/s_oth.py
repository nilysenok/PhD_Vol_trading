"""Слайды 14 (ограничения), 16 (заключение), 24 (состав 17), 25 (дополнительные метрики)."""
from __future__ import annotations

import re

from . import cell, sostav
from .s_res import HS, SIMPLE, SIMPLE_H
from .s_text import OWNER, TO_CH4
from .slide import H1_OFF, Slide, caveat, chan, final_row, hyb, vshort
from .src import FINAL, Src, cm, q2, q4, tab, tab_md

NOT_IN_SRC = "нет в первоисточнике"


def slide14(src: Src) -> Slide:
    S = Slide(14, "Ограничения (актуальные ограничения моделей)", src)
    S.status = "изменено"
    arch = sostav.archive17(src)
    ph = {h: S.final(f"p Холма H1, h{h}", H1_OFF, h, "p скорр.", hybrid=True) for h in HS}
    lgb = S.get("LightGBM h5: сверка с первоначальной таблицей", tab("3.6"), "объяснение", lambda s: s.strip(), строка="LightGBM", столбец="H = 5")
    t5 = S.get("t старой процедуры, h5 (воспроизведено)", tab("3.7"), "воспроизведённый", q2, starts={"столбец": "t (оригинал"}, строка="h=5")
    win = S.get("окно full: отметка о проверках", "docs/otchety/gl3v/STAT/FINAL_ZH5.csv", "Вывод", lambda s: re.search(r"окно full открывалось[^;]*", s).group(0),
                tag="H1.6, h1", starts={"Гипотеза": "H1.6:"}, Горизонт="h1", window="full")
    per19 = next(ln for ln in src.lines(tab_md("3.5")) if ln.startswith("**Тест 2019")).strip("* ")
    S.prop += [
        f"Каналы гибрида выпуска FIX {cell.release(src)}: " +". ".join(f"{hyb(src, h)} — {caveat(src, h)}" for h in HS) + ". Каналы h1 и h22 выбраны после просмотра результатов: их результаты — исследовательские, не предрегистрированные.",
        "Улучшение гибрида над исправленным HAR-J: " + ". ".join(f"{hyb(src, h)} — p Холма {ph[h]}, {vshort(src, final_row(src, H1_OFF, h), h).replace('; ', ', ')}" for h in HS) + ".",
        f"Воспроизводимость: LightGBM h5 — {lgb}. Старый t h5 из сохранённых рядов — {t5}, первоначальное значение не воспроизводится.",
        f"Окно оценки: {win}. Протокол: {per19}",
        f"Выборка — {len(arch)} бумаг архивного состава, один рынок (слайд 24). Формулировка «контрольная выборка» заменяется описанием окон выше.",
        "Ограничения, связанные со стратегиями, издержками и портфелями: " + TO_CH4,
    ]
    S.notes += ["Ограничения, не имеющие числового источника в таблицах (спотовый рынок, только направленные стратегии, опрос специалистов), не переносятся из сценария v8 как подтверждённые."]
    return S


def slide16(src: Src) -> Slide:
    S = Slide(16, "Заключение (вывод по H1)", src)
    S.status = "изменено"
    hl = []
    for h in HS:
        a = S.final("QLIKE эталона (исправленный HAR-J)", H1_OFF, h, "QLIKE эталона", q4)
        b = S.final("QLIKE гибрида", H1_OFF, h, "QLIKE новой", q4, hybrid=True)
        d = S.final("Δ гибрида против HAR-J, %", H1_OFF, h, "Δ, %", hybrid=True)
        p = S.final("p Холма", H1_OFF, h, "p скорр.", hybrid=True)
        hl.append(f"{hyb(src, h)} — QLIKE {b} против {a} у исправленного HAR-J, Δ {d} %, p Холма {p}: {vshort(src, final_row(src, H1_OFF, h), h).replace('; ', ', ')}")
    overall = S.overall()
    s11 = (S.final("Δ H1.1 (HAR-J новый против первоначального), %", "H1.1:", 1, "Δ, %"), S.final("p Холма H1.1", "H1.1:", 1, "p скорр."),
           vshort(src, final_row(src, "H1.1:", 1), 1))
    s16 = (S.final("Δ H1.6 (против LightGBM), %", "H1.6:", 1, "Δ, %"), S.final("p Холма H1.6", "H1.6:", 1, "p скорр."),
           vshort(src, final_row(src, "H1.6:", 1), 1))
    S.prop += [
        f"Вывод по H1 (по таблицам, окно full): {overall}.",
        "Гибрид против исправленного HAR-J: " + ". ".join(hl) + ".",
        f"Что подтверждено помимо гибрида: исправленный HAR-J точнее первоначального (H1.1, h1: Δ {s11[0]} %, p Холма {s11[1]}: {s11[2]}); гибрид h1 против LightGBM "
        f"(H1.6: Δ {s16[0]} %, p Холма {s16[1]}: {s16[2]}).",
        "Значимость преимущества гибрида над исправленным HAR-J определяется статусом в строках выше; каналы гибрида исследовательские, выбраны после просмотра (114), статус каждого — в подписи канала; окончательное подтверждение — отложенная проверка (Ж7).",
        "Выводы о стратегиях, портфелях, МСП и экономической ценности (H2–H5): " + TO_CH4,
        OWNER,
    ]
    S.notes += ["Исходный слайд «Заключение» в сценарии v8 не найден (в v8 18 слайдов, заключения нет); цитаты — ближайшие тексты v8 о гибриде.",
                "Окончательное подтверждение статусов «по принятому критерию» — отложенная проверка Ж7."]
    return S


def comp_label(t: str, nm: dict, iss: dict) -> str:
    """Название рядом с кодом: из docx 2.1; если строки нет — название эмитента из примечания п. 4 с пометкой (не тип акции)."""
    if nm[t][0] != NOT_IN_SRC:
        return nm[t][0]
    if t not in iss:
        raise sostav.BuildError(f"нет названия эмитента в примечании SOSTAV_17.md п. 4: {t}")
    return f"{iss[t]} (не из docx 2.1, подтвердить)"


def slide24(src: Src) -> Slide:
    S = Slide(24, "Состав 17 акций", src)
    S.status = "изменено"
    arch, old = sostav.archive17(src), sostav.block_list(src, "6.2")
    nm = sostav.names(src)
    miss = [t for t in arch if t not in nm]
    if miss:
        raise sostav.BuildError(f"нет строки в SOSTAV_17.md п. 4: {miss}")
    drop, add = [t for t in old if t not in arch], [t for t in arch if t not in old]
    S.cells += [("число бумаг: архивный состав", str(len(arch)), "`models_v2/gl3v/common/data.py` · TICKERS = список «табл. 2.1» блока п. 6.1"),
                ("число бумаг: исходный слайд 24", str(len(old)), "блок Ж-314 п. 6.2"),
                ("убрать", ", ".join(drop), "расчёт: исходный слайд 24 минус архивный состав"),
                ("добавить", ", ".join(add), "расчёт: архивный состав минус исходный слайд 24")]
    iss = sostav.issuers(src)
    rows = [[str(i), t, comp_label(t, nm, iss), nm[t][1], "да" if t in old else "нет"] for i, t in enumerate(arch, 1)]
    S.table("Исправленный перечень (архивный состав)", ["№", "тикер", "компания (эмитент)", "сектор", "есть на исходном слайде 24"], rows,
            "`DATA/SOSTAV_17.md` п. 4 (компания и сектор — по таблице 2.1 текста диссертации; для бумаг без строки в ней название эмитента — из примечания п. 4, «не из docx, подтвердить»), состав — `common/data.py`")
    k = sum(1 for t in arch if nm[t][0] == NOT_IN_SRC)
    S.prop += [
        f"Слайд 24 привести к расчётному составу — {len(arch)} бумаг архива (п. 6 блока, толкование (44)): {', '.join(arch)}.",
        f"Расхождение с исходным слайдом: убрать {', '.join(drop)}; добавить {', '.join(add)}. Исходный список показан выше, молча не исправлен.",
        f"Название компании и сектор для {k} бумаг в первоисточнике (docx 2.1) отсутствуют («{NOT_IN_SRC}»); показано название эмитента из примечания `SOSTAV_17.md` п. 4 (без типа акции); подписи подтверждает владелец.",
        "Правка слайда и таблицы 2.1 текста диссертации — решение владельца (класс A); этим листом презентация не изменялась.",
    ]
    S.notes += ["Происхождение исходного слайда 24 не установлено (PPTX нет; `DATA/SOSTAV_17.md` п. 3). Бумаги исходного слайда, которых нет в расчётах, не считались никогда."]
    return S


def keys_note(n: str) -> str:
    """Оговорка к QLIKE-итогам слайда 25: общие ключи семи рядов, не ключи FIX слайдов 3, 5, 13, 14, 16."""
    return f"итог — на общих ключах семи рядов (n = {n}), не на ключах FIX слайдов 3, 5, 13, 14, 16"


def _metric_rows(src: Src, n: str) -> tuple[list[list[str]], int, int]:
    rows, filled, total = [], 0, 0
    note = "; ".join(f"h{h}: {chan(src, h)}" for h in HS)
    for metric, f, key in (("QLIKE", q4, "QLIKE"), ("RMSE ×10⁴", q2, "RMSE (×10⁴)"), ("MAE ×10⁴", q2, "MAE (×10⁴)")):
        for model, tag in (("HAR-J", "HAR-J"), ("Гибрид", "Гибридная")):
            line = [metric, "HAR-J (точная)" if model == "HAR-J" else model]  # R14 (Ж-332): рядом с гибридом — сильнейшая HAR-J (точная); «было» — число диссертации
            for h in HS:
                r = src.row(tab("3.8"), строка=f"{key} {tag}", столбец=f"h = {h} день")
                line += [cm(r["оригинал"]), f(r["итоговый"])]  # (142): основная строка HAR-J таблицы 3.8 — точная версия
                total += 1
                filled += r["итоговый"].strip() != ""
            cell = note if model == "Гибрид" else "—"
            rows.append(line + [f"{keys_note(n)}; {cell}" if metric == "QLIKE" else cell])
            if model == "HAR-J":  # (142): простая (рекомендованная) HAR-J — отдельной строкой на h1 и h5, на h22 её нет; в 18 ячеек не входит
                rows.append([metric, SIMPLE] + sum((["—", f(src.row(tab("3.8"), строка=f"{key} {SIMPLE}", столбец=f"h = {h} день")["итоговый"])]
                                                    if h in SIMPLE_H else ["—", "—"] for h in HS), []) + [(f"{keys_note(n)}; " if metric == "QLIKE" else "") + "простая (рекомендованная) версия; на h22 строки нет"])
    return rows, filled, total


def slide25(src: Src) -> Slide:
    S = Slide(25, "Дополнительные метрики (QLIKE, RMSE, MAE)", src)
    S.status = "изменено"
    n = src.row(tab("3.8"), строка="QLIKE HAR-J", столбец="h = 1 день")["n"]
    rows, filled, total = _metric_rows(src, n)
    head = ["метрика", "модель"] + [f"{a} h{h}" for h in HS for a in ("было", "итог")] + ["примечание"]
    S.table("Таблица 18 ячеек", head, rows, "`TAB/TAB_ITOG_3.8.csv`, столбцы «оригинал», «итоговый»")
    S.prop += [
        f"Слайд 25 обновить таблицей из {total} ячеек (QLIKE, RMSE ×10⁴, MAE ×10⁴ для HAR-J и гибрида по трём горизонтам); итоговые значения заполнены: {filled} из {total}.",
        f"Строка «Гибрид» — каналы выпуска FIX {cell.release(src)}: " +". ".join(f"{hyb(src, h)} — {caveat(src, h)}" for h in HS) + ".",
        f"Метрики — на общих ключах семи рядов (n = {n}); RMSE и MAE — пул строк по уровням RV, ×10⁴; одна версия модели на все три метрики; HAR-J — сильнейшая (точная) версия рядом с гибридом (R14), простая (рекомендованная) — строки «(простая)» в `TAB/TAB_ITOG_3.8.csv`.",
    ]
    S.notes += ["Числа первоначальной таблицы — столбец «было» (источник — `DISS/ISHODNYE.csv` через TAB_ITOG_3.8)."]
    return S
