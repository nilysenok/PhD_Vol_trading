"""Текст `SVERKA_IRAO.md` (сверка X-017) из строк `st13_sverka.metrics` и `counters`; чистая функция, без чтения файлов."""
from __future__ import annotations

from .otchet_tablicy import num

HS = (1, 5, 22)


def _row(cells: list) -> str:
    return "| " + " | ".join(cells) + " |"


def _tab(head: list, rows: list) -> str:
    return "\n".join([_row(head), _row(["---"] * len(head))] + [_row(r) for r in rows])


def _s(x: float, nd: int = 2) -> str:
    return f"{x:+.{nd}f}".replace(".", ",")


def report(met: list, cnt: list, notes: dict, T: dict, variants: tuple, forms: tuple, note: dict, coef: tuple) -> str:
    g = {(r[1], r[2], r[3], r[4], r[5]): r[6] for r in met}
    c = {(r[1], r[2], r[3], r[4]): r[5] for r in cnt}
    f6 = [f"h{h} {w}" for w in ("full", "2019") for h in HS]
    tg = [num(T[("full" if w == "full" else "test2019", h)], 3) for w in ("full", "2019") for h in HS]

    def six(st, f, key, fmt):
        return [fmt(g[(st, f, key, h, w)]) for w in ("full", "2019") for h in HS]

    out = ["# Сверка X-017: итоговая «XGBoost по каждому тикеру» без задетых пар IRAO в обучении", "",
           "Статус: сверка по поручению владельца (блок X-017), не круг и не кандидат в выбор картин А и Б; до аудита. Ступени: T12_17o — Т12-17о (круг 5); T12_17o_d — то же, но пары (бумага, день t, h) из "
           "`PARY.csv` (69 пар IRAO) исключены из обучения (оценка опоры МНК, деревья настройки и итоговые, s² обучающей части); T12_17o_d5 — то же со списком `PARY_5SKACHKOV.csv` (72 пары). Строки валидации и "
           "прогноза не меняются. Числа — из ячеек `cells/`, цели — `TSELI.csv`; метка времени не пишется.", "",
           "Второй список = первый + по одной паре на каждый горизонт: день t = 2015-02-19 (дата цели 2015-02-20 / 02-27 / 03-25, причина «дефектный день в лаге скачка 22», k = 22). Остальные 69 строк "
           "совпадают построчно (причины «цель на дефектном дне» и «дефектный день в окне», k = 0…21); дефектный день один — IRAO 2015-01-20.", ""]
    for f in forms:
        out += [f"## Форма {f}: шесть чисел М17 (QLIKE; меньше — лучше)", "", _tab(["ступень"] + f6, [[s] + six(s, f, "M17", lambda x: num(x, 4)) for s in variants]
                                                                                     + [["цель"] + tg]), "",
                f"Отклонение от цели, % (факт / цель − 1) и односторонняя мера B (наибольший вклад max(0; d) среди шести чисел; ворота B ≤ 5 %)", "",
                _tab(["ступень"] + f6 + ["B, %", "хуже цели > 5 %, чисел"],
                     [[s] + six(s, f, "otkl_pct", lambda x: _s(x)) + [num(g[(s, f, "B_pct", 0, "6 chisel")] / 1, 2), f"{int(g[(s, f, 'chisla_huzhe_5pct', 0, '6 chisel')])}"] for s in variants]), "",
                "М17 dev (даты прогноза 2017–2021, цель ≤ 31.12.2021)", "",
                _tab(["ступень", "h1", "h5", "h22"], [[s] + [num(g[(s, f, "M17_dev", h, "dev")], 4) for h in HS] for s in variants]), ""]
    out += ["## QLIKE бумаги IRAO (форма T2p)", "", _tab(["ступень"] + f6, [[s] + six(s, "T2p", "QLIKE", lambda x: num(x, 4)) for s in variants]), "",
            "## М16 без IRAO (форма T2p; среднее по 16 бумагам)", "", _tab(["ступень"] + f6, [[s] + six(s, "T2p", "M16_bez_IRAO", lambda x: num(x, 4)) for s in variants]), ""]
    out += ["## Что исключено и что пересчитано", ""]
    rows = []
    for v in variants[1:]:
        rows.append([v, "/".join(f"{int(c[(v, 'par_isklucheno', h, '')])}" for h in HS), f"{int(c[(v, 'yacheek_pereschitano_nastrojka', 0, '')])} из 459",
                     f"{int(c[(v, 'yacheek_pereschitano_itog', 0, '')])} из 459", f"{int(c[(v, 'par_h_yakor_s_novoj_tochkoj_ili_n', 0, 'iz 27')])} из 27",
                     f"{int(c[(v, 'nastrojka_krivye_i_yhat_pobitno', 0, 'iz 432')])} / {int(c[(v, 'itog_yhat_pobitno', 0, 'iz 432')])} из 432"])
    out += [_tab(["ступень", "исключено пар h1/h5/h22", "ячеек настройки пересчитано", "итоговых ячеек пересчитано", "(h, якорь) с иной общей точкой или n_estimators",
                  "16 бумаг × 27: настройка (кривая и ŷ) / итог (ŷ) побитно те же"], rows), ""]
    for v in variants[1:]:
        ch = notes[v]["chg"]
        out.append(f"- {v}: общая точка или n_estimators изменились в {len(ch)} из 27 парах (h, якорь)" + (": " + "; ".join(f"h{h} Y{y}: (точка, n) {notes[v]['pn'][(h, y)][0]} → {notes[v]['pn'][(h, y)][1]}" for h, y in ch) if ch else "") + ".")
        d = notes[v]["diff_final"]
        out.append(f"- {v}: итоговые прогнозы 16 бумаг изменились в {len(d)} ячейках из 432" + (" (там, где изменилась общая точка)." if d else "."))
    out += ["", "## Опора IRAO: якорь 2019, h1, итоговая модель (до → после)", ""]
    for v in variants[1:]:
        co = notes[v]["coef"]
        out += [f"{v}: строк обучения итоговой модели {co['n_train'][0]} → {co['n_train'][1]}.", "",
                _tab(["коэффициент"] + list(coef), [["до"] + [num(b, 4) for _, b, _ in co["y19h1"]], ["после"] + [num(a, 4) for _, _, a in co["y19h1"]]]), ""]
        m = co["max"][1]
        out += [f"Наибольшее изменение коэффициента опоры IRAO по 27 ячейкам настройки (T17o_5 → {co['tune']}): {num(co['max'][0], 4)} — h{m[0]}, якорь {m[1]}, «{m[2]}»: {num(m[3], 4)} → {num(m[4], 4)}.", ""]
    out += ["## Оговорки", "", "- Это сверка, а не поиск: ступени T12_17o_d и T12_17o_d5 в выбор картин А и Б не входят (справочные), попытки записаны в `POPYTKI.csv`.",
            "- Одна пара (форма, список) на каждый вариант; разница между вариантами в пределах разброса между вариантами опоры (см. запись круга 5) — не вывод о лучшем способе.",
            "- Числа full и 2019 — не честная половина: спецификация T17o · T2p выбрана ранее по тем же числам; здесь сверяется только влияние задетых пар, вывода о новом выборе файл не делает.",
            "- Данные ≥ 2022 по дате прогноза в окно dev не входят; full — как в кругах 1–5; отложенная выборка не открывалась.", ""]
    return "\n".join(out)
