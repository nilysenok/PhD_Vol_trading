"""Лист ЗК-Л1: тексты `STROKI_SRAVNENIYA.md` и `.csv` по результату `st42_stroki.compute()` — чистые функции; таблицы md — в блоках не шире 60 знаков, десятичная запятая; csv — точка, `;`."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.xgbtik import st37_tabl as T
from models_v2.gl3v.xgbtik import st42_stroki as S

INTRO = (
    "Три строки сравнения блока X-032: (а) опора только из частей K14 — логарифмическая связь, окно 62 месяца, свои у бумаги коэффициенты, без своих регрессоров (`l0c62g`); (б) опора по каждой бумаге отдельно "
    "(`lpc62g`, со своими регрессорами у бумаги); (в) прежняя версия X-025 на честно посчитанной опоре `st`. «Логарифмическая HAR по панели 17 бумаг» — опора принятой версии (`lxc62g`, общие наклоны); «K14» — только "
    "базовая HAR-J. Числа — М17, чтение А (год даты прогноза 2017–2025, rv > 0), «full Б» — прежнее чтение; «цели» — взято из целей горизонта (full и 2019; на h5 и h22 ещё дополнительная full+: 0,700 и 0,855), "
    "всего 2 + 3 + 3 = 8. Выбор пар — только по dev (правило карточки круга 11) или условием листа (форма прежней версии); по full и 2019 не выбрано ничего. Все пары уже были открыты в `POPYTKI.csv` до блока; "
    "новых пар не открыто. full и 2019 — потолок: версия круга 11 выбрана среди 1876 пар.\n\n")
TITLES = {"0": "(0) Принятая версия круга 11 (справка)", "a": "(а) Опора только из частей K14 (`l0c62g`)", "b": "(б) Опора по каждой бумаге отдельно (`lpc62g`)",
          "v": "(в) Прежняя версия X-025 на честной опоре `st`"}
HEAD = f"{'h':<3s}{'пара':21s}{'full А':>7s}{'full Б':>7s}{'2019':>7s}{'dev':>7s}{'цели':>5s}"


def row_line(x: dict) -> str:
    return f"{x['h']:<3d}{x['stupen'] + ' · ' + x['forma']:21s}{T.fc(x['full_a']):>7s}{T.fc(x['full_b']):>7s}{T.fc(x['t19']):>7s}{T.fc(x['dev']):>7s}{str(x['n']) + '/' + str(x['total']):>5s}"


def labels(recs: list) -> list:
    out = []
    for x in recs:
        if x["stroka"] not in out:
            out.append(x["stroka"])
    return out


def block_md(key: str, recs: list) -> str:
    lines, notes = [HEAD], []
    for lab in labels(recs):
        t = S.totals(recs, lab)
        lines += [f"-- {lab}"] + [row_line(x) for x in recs if x["stroka"] == lab]
        bad = "; не взяты: " + ", ".join(t["failed"]) if t["failed"] else ""
        notes.append(f"- {lab}: взято {t['n']} из {t['total']}{bad}.")
    why = "".join(f"- h{x['h']} {x['stroka']}: {x['how']}.\n" for x in recs if "допущенных нет" in x["how"] or "не открыта" in x["how"])
    return f"## {TITLES[key]}\n\n" + T.fence(lines) + "\nЦелей взято (из 8):\n\n" + "\n".join(notes) + "\n\n" + (("Как выбрано там, где допущенных пар нет:\n\n" + why + "\n") if why else "")


def render_md(res: dict) -> str:
    h = T.head_lines(res, "")[1:]
    out = ("# Строки сравнения блока X-032 (лист ЗК-Л1)\n\n" + "\n\n".join(h[:3]) + "\n\nИсточники и sha256 входов:\n" + "\n".join(f"- {s}" for s in h[4:]) + "\n\n" + INTRO)
    return out + "".join(block_md(k, recs) for k, _, recs in res["blocks"])


def render_csv(res: dict) -> str:
    rows = [{"blok": k, "stroka": x["stroka"], "h": x["h"], "stupen": x["stupen"], "forma": x["forma"], "full_A": x["full_a"], "full_B": x["full_b"], "t2019": x["t19"], "dev": x["dev"], "celi_vzyato": x["n"],
             "celi_vsego": x["total"], "ne_vzyaty": ", ".join(x["failed"]), "vybor_po": x["how"]} for k, _, recs in res["blocks"] for x in recs]
    return T.csv_text(pd.DataFrame(rows), T.head_lines(res, "STROKI_SRAVNENIYA.csv: blok 0 — принятая версия; a — l0c62g; b — lpc62g; v — прежняя версия X-025 (честная опора st, как была, st без деревьев); М17, чтение А и Б"))


def render(res: dict) -> dict:
    return {"STROKI_SRAVNENIYA.md": render_md(res), "STROKI_SRAVNENIYA.csv": render_csv(res)}
