"""Слайды 7 (результаты прогнозирования) и 13 (проверка гипотез)."""
from __future__ import annotations

import re

from . import cell
from .s_text import OWNER, TO_CH4
from ..tab3.simple import manifest_has
from .simple import vers_label
from .slide import H1_OFF, Slide, chan, final_row, hyb, vshort
from .src import FINAL, Src, cm, fig, q2, q3, q4, tab

rel = cell.release  # номер выпуска FIX («R<n>») — из снимка манифестов, не литерал

MODELS = ("HAR-J", "XGBoost", "LightGBM", "Гибрид", "GJR-GARCH", "LSTM", "GRU")
HS = (1, 5, 22)
SIMPLE = "HAR-J (простая)"  # одно имя строки простой (рекомендованной) версии во всех материалах (Ж-332, (142))
SIMPLE_H = (1, 5)


def _quote(S: Slide, key: str) -> str:
    """Дословная цитата первоначального слайда, содержащая key (числа цитаты — не из генератора)."""
    return next(q for _, q in S.orig if key in q)


def _panel_2019(S: Slide, src: Src) -> None:
    rows = []
    for m in MODELS:
        line = ["HAR-J (точная)" if m == "HAR-J" else m]  # R14 (Ж-332): рядом с гибридом — сильнейшая HAR-J (точная); ряд рисунка 3.6 строится по строке «итоговый» таблицы 3.5
        for h in HS:
            r = src.row(fig("3.6"), ряд=m, x=str(h))
            line += [q3(r["первоначальная"]), q4(r["итоговая"]) if r["итоговая"] else "нет ряда"]
        rows.append(line)
        if m == "HAR-J":  # (142): простая версия рядом с гибридом — отдельной строкой графика (тест 2019, таблица 3.5), h22 — нет
            line = [SIMPLE]
            for h in HS:
                line += ["—", q4(src.row(tab("3.5"), строка=SIMPLE, столбец=f"H = {h}")["итоговый"]) if h in SIMPLE_H else "—"]
            rows.append(line)
    head = ["модель"] + [f"{a} h{h}" for h in HS for a in ("было", "итог")]
    S.table("График: семь моделей, QLIKE, тест 2019 (М17, 17 бумаг; не вне выборки отбора, (58))", head, rows,
            "`FIG/FIG_ITOG_3.6.csv`, столбцы «первоначальная», «итоговая»; рисунок `FIG/FIG_ITOG_3.6.png`; строка «HAR-J (простая)» — не на рисунке (на нём одна HAR-J, точная): `TAB/TAB_ITOG_3.5.csv`, столбец «итоговый», h1 и h5")
    st = "; ".join(f"{hyb(src, h)}: {src.row(fig('3.6'), ряд='Гибрид', x=str(h))['статус']}" for h in HS)
    S.notes.append(f"Гибрид на тесте 2019 (ряд T2019, строка таблицы 3.5; каналы FIX {rel(src)} на этом тесте не пересчитывались): {st}.")


def _gjr_vs_harj(S: Slide, src: Src) -> list[str]:
    out = []
    for h in HS:
        # R14: GJR против HAR-J без гибрида рядом — простая (рекомендованная) версия, как в таблице 3.1; на рисунке 3.6 рядом с гибридом HAR-J — точная
        d = src.row(tab("3.1"), строка=f"H={h}", столбец="GJR − HAR-J, абсолютная")["итоговый"]
        j = float(src.row(tab("3.5"), строка=SIMPLE if manifest_has(h) else "HAR-J", столбец=f"H = {h}")["итоговый"].replace(",", "."))  # (144) а: на h22 простой строки нет — точная и рекомендованная там один ряд
        g = j + float(d.replace(",", "."))
        v = f"{(g - j) / j * 100:+.0f}".replace(".", ",")
        S.cells.append((f"GJR-GARCH к HAR-J, % (тест 2019, h{h})", v, f"расчёт: (GJR − HAR-J) / HAR-J, {vers_label(h)}, `TAB/TAB_ITOG_3.1.csv`, `TAB/TAB_ITOG_3.5.csv`"))
        out.append(v)
    return out


def expl(r: dict) -> str:
    """Пояснение строки: «на ключах FIX_h1» относится к ряду D1, а «итог» посчитан на общих ключах семи рядов (n строки), не на ключах FIX_h1."""
    return r["объяснение"].replace(" на ключах FIX_h1", f"; ряд с ключами FIX_h1, но «итог» — на общих ключах семи рядов (n = {r['n']})")


def _panel_roll(S: Slide, src: Src) -> str:
    rows, n = [], ""
    for m in ("HAR-J", SIMPLE, "Гибрид"):
        for h in HS:
            if m == SIMPLE:  # (142): простая (рекомендованная) HAR-J — отдельной строкой, только h1 и h5; на h22 её нет
                if h in SIMPLE_H:
                    r = src.row(tab("3.6"), строка=SIMPLE, столбец=f"H = {h}")
                    rows.append([f"{SIMPLE} h{h}", "—", "—", q4(r["итоговый"]), r["n"], expl(r)])
                continue
            r = src.row(tab("3.6"), строка=m, столбец=f"H = {h}")
            n = r["n"]
            lab = hyb(src, h) if m == "Гибрид" else f"HAR-J (точная) h{h}"
            fin = r["итоговый"]  # (142): основная строка HAR-J таблицы 3.6 рядом с гибридом — точная версия (М17 full на общих ключах)
            e = f"{chan(src, h)} — {expl(r).replace('; ', ', ')}" if m == "Гибрид" else expl(r) + ", итог — точная (сильнейшая) версия, не рекомендованная (простая)"
            rows.append([lab, cm(r["оригинал"]), q4(r["воспроизведённый"]), q4(fin), r["n"], e])  # гибрид: одной ячейкой с каналом, «;» делит подписи в `claims.mention_segments`
    S.table("Таблица: HAR-J и гибрид, скользящая валидация (М17 full)", ["модель, h", "было", "воспроизведено", "итог", "n ключей", "пояснение источника"], rows,
            "`TAB/TAB_ITOG_3.6.csv`, столбцы «оригинал», «воспроизведённый», «итоговый», «n», «объяснение»")
    return n


def _dm_rows(src: Src) -> tuple[list[list[str]], dict]:
    rows, keep = [], {}
    for h in HS:
        old = src.row(tab("3.7"), starts={"столбец": "t (оригинал"}, строка=f"h={h}")
        p_old = re.search(r"p = (<[\d,]+)", old["столбец"]).group(1)
        r = final_row(src, H1_OFF, h)
        dm = cm(r["DM"]) if r["DM"] != "—" else "не определён"
        rows.append([hyb(src, h, "Гибрид против HAR-J"), cm(old["оригинал"]), p_old, q2(old["воспроизведённый"]), dm, cm(r["p"]), cm(r["p скорр."]), cm(r["Δ, %"]),
                     vshort(src, r, h)])
        keep[h] = (dm, cm(r["p"]), cm(r["p скорр."]), q2(old["воспроизведённый"]), vshort(src, r, h))
    return rows, keep


def slide7(src: Src) -> Slide:
    S = Slide(7, "Результаты прогнозирования (семь моделей, QLIKE, DM)", src)
    S.status = "изменено"
    _panel_2019(S, src)
    gj = _gjr_vs_harj(S, src)
    n = _panel_roll(S, src)
    S.table(f"Одна клетка — одно число: текущая (рекомендованная), лучшая (точная) и печать, выпуск FIX {rel(src)}", cell.CELL_HEAD, cell.cell_rows(src, src.rows(tab("3.6_CELL"))),
            "`TAB/TAB_ITOG_3.6_CELL.csv` (М17 full на ключах FIX из манифестов; печать — full D1, другая величина)")
    rows, k = _dm_rows(src)
    S.table("Три DM t-stat и три p-value: гибрид против исправленного HAR-J (окно full, ключи FIX)",
            ["горизонт", "t старое (оригинал)", "p старое", "t старой процедуры, воспроизведено", "DM новый (HLN)", "p", "p Холма", "Δ, %", "вывод"], rows,
            "`TAB/TAB_ITOG_3.7.csv` (старое), `STAT/FINAL_ZH5.csv` строка H1 (новое)")
    overall = S.overall()
    S.prop += [
        "График: семь моделей на трёх горизонтах — `FIG/FIG_ITOG_3.6.png`; период — тест 2019, подписывается отдельно от таблицы скользящей валидации (58).",
        f"Таблица HAR-J и гибрида — М17 full (скользящая валидация, n = {n} общих ключей семи рядов); DM — на ключах FIX, наборы разные: числа таблицы и DM не смешивать.",
        "DM гибрида против HAR-J: " + ". ".join(f"{hyb(src, h)} — t {k[h][0]}, p {k[h][1]}, p Холма {k[h][2]}" for h in HS) + ".",
        f"Вывод по H1: {overall}; " + "; ".join(f"h{h} — {k[h][4]}" for h in HS) + ".",
        f"Старый t для h5 из сохранённых рядов не воспроизводится: {k[5][3]}; старая процедура — простое t по пулу строк без учёта зависимости (52).",
        f"Утверждение «{_quote(S, 'GJR-GARCH')}» (тест 2019): по итоговым числам разница {gj[0]} % (h1), {gj[1]} % (h5), {gj[2]} % (h22); утверждение об LSTM/GRU не пересчитывалось: "
        "понятие «бустинг» на первоначальном слайде не определено.",
    ]
    S.notes += [TO_CH4]
    return S


def _h_table(S: Slide, src: Src) -> None:
    rows = []
    for hyp in ("H1:", "H1.1:", "H1.2:", "H1.3:", "H1.4:", "H1.5:", "H1.6:", "H1.7:", "H1.8:", "Гибрид против GJR-GARCH", "Гибрид против LSTM", "Гибрид против GRU"):
        for h in HS:
            r = final_row(src, H1_OFF if hyp == "H1:" else hyp, h)
            name = "H1 (официальная): гибрид против HAR-J" if hyp == "H1:" else r["Гипотеза"].split(" (")[0]
            rows.append([name, f"h{h}" + (f" ({chan(src, h)})" if "гибрид" in name.lower() else ""),cm(r["QLIKE эталона"]), cm(r["QLIKE новой"]), cm(r["Δ, %"]), cm(r["DM"]), cm(r["p скорр."]), vshort(src, r, h)])
    S.table("Таблица гипотез (окно full)", ["гипотеза", "h", "QLIKE эталона", "QLIKE новой", "Δ, %", "DM", "p Холма", "вывод"], rows,
            "`STAT/FINAL_ZH5.csv`, окно full, столбцы «QLIKE эталона», «QLIKE новой», «Δ, %», «DM», «p скорр.», «Вывод»")


def slide13(src: Src) -> Slide:
    S = Slide(13, "Проверка гипотез (новый статус H1)", src)
    S.status = "изменено"
    _h_table(S, src)
    sig, weak = cell.significance_rows(src)
    S.table("Значимость гибрида против версий моделей: база сравнения, точная и сильнейшая версия (окно full, основные девять сравнений)", cell.SIG_HEAD, sig,
            "`STAT/FINAL_ZH1.csv` (family main, full: base_id, base_kl, p_holm, status); версии — `TAB/TAB3_SNAPSHOT.json` (манифесты FIX)")
    v = {h: vshort(src, final_row(src, H1_OFF, h), h).replace("; ", ", ") for h in HS}
    t5 = S.get("t старой процедуры, h5 (воспроизведено)", tab("3.7"), "воспроизведённый", q2, starts={"столбец": "t (оригинал"}, строка="h=5")
    overall = S.overall()
    S.prop += [
        f"H1 (официальная формулировка, эталон — исправленный HAR-J): {overall}. По горизонтам: " + ". ".join(f"{hyb(src, h)} — {v[h]}" for h in HS) + ".",
        f"Первоначальный статус «подтверждено» снимается: старая процедура (простое t по пулу строк) не учитывала зависимость; t для h5 из сохранённых рядов — {t5}, не воспроизводится.",
        "Дополнительные гипотезы H1.1–H1.8 — в таблице; «подтверждена» — только если подтверждена на full и на окне 2022–2025 (пары с t⁺ в 2022 году и позже, вне окна выбора; это не отложенная выборка 2026); иначе — «подтверждена на full; на 2022–2025 не подтверждена». Каждый статус сопровождается отметкой «окончательное подтверждение — отложенная проверка Ж7».",
        "Гипотезы H2–H5: " + TO_CH4 + " Новый статус им не присваивается.",
        "Значимость считается против точной версии модели (роль «точная» манифеста, (126)); где она не сильнейшая по М17 dev или база сравнения иная, это названо в таблице значимости, "
        "и подтверждение против сильнейшей версии не заявляется: " + ("; ".join(weak) if weak else "такие случаи отсутствуют") + ".",
        OWNER,
    ]
    S.notes += [f"Гибрид во всех строках — канал выпуска FIX {rel(src)} (блок `hybrid` манифеста); каналы гибрида исследовательские, выбраны после просмотра (114), статус каждого — в подписи канала."]
    return S
