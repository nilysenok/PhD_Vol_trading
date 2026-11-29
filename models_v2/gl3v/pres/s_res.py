"""Слайды 7 (результаты прогнозирования) и 13 (проверка гипотез)."""
from __future__ import annotations

import re

from .s_text import OWNER, TO_CH4
from .slide import H1_OFF, Slide, final_row, hyb, reserve, vshort
from .src import FINAL, Src, cm, fig, q2, q3, q4, tab

MODELS = ("HAR-J", "XGBoost", "LightGBM", "Гибрид", "GJR-GARCH", "LSTM", "GRU")
HS = (1, 5, 22)


def _quote(S: Slide, key: str) -> str:
    """Дословная цитата первоначального слайда, содержащая key (числа цитаты — не из генератора)."""
    return next(q for _, q in S.orig if key in q)


def _panel_2019(S: Slide, src: Src) -> None:
    rows = []
    for m in MODELS:
        line = [m]
        for h in HS:
            r = src.row(fig("3.6"), ряд=m, x=str(h))
            line += [q3(r["первоначальная"]), q4(r["итоговая"]) if r["итоговая"] else "нет ряда"]
        rows.append(line)
    head = ["модель"] + [f"{a} h{h}" for h in HS for a in ("было", "итог")]
    S.table("График: семь моделей, QLIKE, тест 2019 (М17, 17 бумаг; не вне выборки отбора, (58))", head, rows,
            "`FIG/FIG_ITOG_3.6.csv`, столбцы «первоначальная», «итоговая»; рисунок `FIG/FIG_ITOG_3.6.png`")
    st = src.row(fig("3.6"), ряд="Гибрид", x="1")["статус"]
    S.notes.append(f"Гибрид на тесте 2019: {st}. На h5 гибрид — C7 ANC, принят на dev (на тесте 2019 не считался; резерв HAR-C — справочно); на h22 подписывается как резерв ({reserve(src, 22)}), не как достижение гибрида (47).")


def _gjr_vs_harj(S: Slide, src: Src) -> list[str]:
    out = []
    for h in HS:
        g = float(src.row(fig("3.6"), ряд="GJR-GARCH", x=str(h))["итоговая"])
        j = float(src.row(fig("3.6"), ряд="HAR-J", x=str(h))["итоговая"])
        v = f"{(g - j) / j * 100:+.0f}".replace(".", ",")
        S.cells.append((f"GJR-GARCH к HAR-J, % (тест 2019, h{h})", v, "расчёт: (GJR − HAR-J) / HAR-J по «итоговая», `FIG/FIG_ITOG_3.6.csv`"))
        out.append(v)
    return out


def expl(r: dict) -> str:
    """Пояснение строки: «на ключах FIX_h1» относится к ряду D1, а «итог» посчитан на общих ключах семи рядов (n строки), не на ключах FIX_h1."""
    return r["объяснение"].replace(" на ключах FIX_h1", f"; ряд с ключами FIX_h1, но «итог» — на общих ключах семи рядов (n = {r['n']})")


def _panel_roll(S: Slide, src: Src) -> str:
    rows, n = [], ""
    for m in ("HAR-J", "Гибрид"):
        for h in HS:
            r = src.row(tab("3.6"), строка=m, столбец=f"H = {h}")
            n = r["n"]
            lab = hyb(src, h) if m == "Гибрид" else f"HAR-J h{h}"
            rows.append([lab, cm(r["оригинал"]), q4(r["воспроизведённый"]), q4(r["итоговый"]), r["n"], expl(r)])
    S.table("Таблица: HAR-J и гибрид, скользящая валидация (М17 full)", ["модель, h", "было", "воспроизведено", "итог", "n ключей", "пояснение источника"], rows,
            "`TAB/TAB_ITOG_3.6.csv`, столбцы «оригинал», «воспроизведённый», «итоговый», «n», «объяснение»")
    return n


def _dm_rows(src: Src) -> tuple[list[list[str]], dict]:
    rows, keep = [], {}
    for h in HS:
        old = src.row(tab("3.7"), starts={"столбец": "t (оригинал"}, строка=f"h={h}")
        p_old = re.search(r"p = (<[\d,]+)", old["столбец"]).group(1)
        r = final_row(src, H1_OFF, h)
        dm = cm(r["DM"]) if r["DM"] != "—" else "не определён (резерв совпадает с эталоном)"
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
    rows, k = _dm_rows(src)
    S.table("Три DM t-stat и три p-value: гибрид против исправленного HAR-J (окно full, ключи FIX)",
            ["горизонт", "t старое (оригинал)", "p старое", "t старой процедуры, воспроизведено", "DM новый (HLN)", "p", "p Холма", "Δ, %", "вывод"], rows,
            "`TAB/TAB_ITOG_3.7.csv` (старое), `STAT/FINAL_ZH5.csv` строка H1 (новое)")
    overall = S.get("Вывод H1 по трём горизонтам", FINAL, "Вывод", lambda s: s.split(" (по")[0], tag="H1, все три горизонта",
                    starts={"Гипотеза": "H1 (официальная формулировка): все три"}, window="full")
    S.prop += [
        "График: семь моделей на трёх горизонтах — `FIG/FIG_ITOG_3.6.png`; период — тест 2019, подписывается отдельно от таблицы скользящей валидации (58).",
        f"Таблица HAR-J и гибрида — М17 full (скользящая валидация, n = {n} общих ключей семи рядов); DM — на ключах FIX, наборы разные: числа таблицы и DM не смешивать.",
        f"DM гибрида против HAR-J: h1 — t {k[1][0]}, p {k[1][1]}, p Холма {k[1][2]}; h5 — C7 ANC, принят на dev (резерв HAR-C — справочно): t {k[5][0]}, p {k[5][1]}, "
        f"p Холма {k[5][2]}; h22 — резерв = {reserve(src, 22)}: t {k[22][0]}, p Холма {k[22][2]}.",
        f"Вывод по H1: {overall}; h1 — {k[1][4]}; h5 — {k[5][4]}; h22 — {k[22][4]}.",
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
            rows.append([name, f"h{h}" + (" (гибрид — C7 ANC)" if h == 5 and "гибрид" in name.lower() else ""), cm(r["QLIKE эталона"]), cm(r["QLIKE новой"]), cm(r["Δ, %"]), cm(r["DM"]), cm(r["p скорр."]), vshort(src, r, h)])
    S.table("Таблица гипотез (окно full)", ["гипотеза", "h", "QLIKE эталона", "QLIKE новой", "Δ, %", "DM", "p Холма", "вывод"], rows,
            "`STAT/FINAL_ZH5.csv`, окно full, столбцы «QLIKE эталона», «QLIKE новой», «Δ, %», «DM», «p скорр.», «Вывод»")


def slide13(src: Src) -> Slide:
    S = Slide(13, "Проверка гипотез (новый статус H1)", src)
    S.status = "изменено"
    _h_table(S, src)
    v = {h: vshort(src, final_row(src, H1_OFF, h), h) for h in HS}
    t5 = S.get("t старой процедуры, h5 (воспроизведено)", tab("3.7"), "воспроизведённый", q2, starts={"столбец": "t (оригинал"}, строка="h=5")
    S.prop += [
        f"H1 (официальная формулировка, эталон — исправленный HAR-J) — не подтверждена. По горизонтам: h1 — {v[1]}; h5 — {v[5]}; h22 — {v[22]}.",
        f"Первоначальный статус «подтверждено» снимается: старая процедура (простое t по пулу строк) не учитывала зависимость; t для h5 из сохранённых рядов — {t5}, не воспроизводится.",
        "Дополнительные гипотезы H1.1–H1.8 — в таблице; статус «подтверждена по принятому критерию» по окну full сопровождается отметкой «окончательное подтверждение — отложенная проверка Ж7».",
        "Гипотезы H2–H5: " + TO_CH4 + " Новый статус им не присваивается.",
        OWNER,
    ]
    S.notes += ["Резерв на h22 (и HAR-C на h5) в таблицах сравнивается справочно; статус гипотез о гибриде при резерве — «недостаточно данных» (66)."]
    return S
