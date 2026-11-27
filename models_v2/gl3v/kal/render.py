"""Текст `KAL.md` из таблиц (числа только из `tables.build`)."""
from __future__ import annotations

import pandas as pd

from . import spec


def _f(x, nd: int = 4) -> str:
    return "—" if x is None or (isinstance(x, float) and x != x) else f"{x:.{nd}f}"


def _v(v: str) -> str:
    return v.replace("KL", "КЛ")


def main_table(T: dict) -> list:
    """Главная таблица: М17 full КЛ0 против выбранной на dev поправки, по моделям × h (из `KAL_OSN`)."""
    sel, osn = T["KAL_SEL.csv"], T["KAL_OSN.csv"]
    out = ["| модель | h | выбрана на dev | М17 full КЛ0 | М17 full выбранной | снижение full, % | снижение dev, % | принято по правилу | комментарий |", "|---|---|---|---|---|---|---|---|---|"]
    for _, s in sel.iterrows():
        o = osn[(osn["model"] == s["model"]) & (osn["h"] == s["h"])].iloc[0]
        on = s["selected"] != "KL0"
        out.append(f"| {s['label']} | {s['h']} | {_v(s['selected'])} | {_f(o['M17_full_KL0'])} | {_f(o['M17_full'])} | {_f(o['rel_full'], 2) if on else '0,00'} | "
                   f"{_f(o['rel_dev'], 2) if on else '—'} | {'да' if on else 'нет'} | {s['note']} |")
    return out + [""]


def osn_table(T: dict) -> list:
    """Основная спецификация (толкование (30)): исходный ряд + выбранная на dev калибровка; М17 и D1 до и после."""
    out = ["| модель | h | исходный ряд | вариант | М17 dev до | М17 dev после | D1 dev до | D1 dev после | М17 full до | М17 full после | D1 full до | D1 full после |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, o in T["KAL_OSN.csv"].iterrows():
        out.append(f"| {o['label']} | {o['h']} | `{o['series']}` | {_v(o['selected'])} | " + " | ".join(
            _f(o[k]) for k in ("M17_dev_KL0", "M17_dev", "D1_dev_KL0", "D1_dev", "M17_full_KL0", "M17_full", "D1_full_KL0", "D1_full")) + " |")
    return out + [""]


def kl6_table(T: dict) -> list:
    """КЛ6 против КЛ6b на dev: М17, снижение против КЛ0, принятие; и список ячеек, где выбор меняется."""
    dev = T["KAL_DEV.csv"]
    out = ["| модель | h | М17 dev КЛ0 | КЛ6 | КЛ6b | снижение КЛ6, % | снижение КЛ6b, % | КЛ6b принята |", "|---|---|---|---|---|---|---|---|"]
    for (m, h), g in dev.groupby(["model", "h"], sort=False):
        a, b = g[g["variant"] == "KL6"], g[g["variant"] == "KL6b"]
        if a.empty or b.empty:
            continue
        a, b = a.iloc[0], b.iloc[0]
        out.append(f"| {m} | {h} | {_f(a['M17_KL0'])} | {_f(a['M17'])} | {_f(b['M17'])} | {_f(a['rel_pct'], 2)} | {_f(b['rel_pct'], 2)} | {'да' if b['accepted'] else 'нет'} |")
    sel = T["KAL_SEL.csv"]
    ch = sel[sel["changed"]]
    out += ["", f"Ячеек, где выбор с КЛ6b отличается от выбора без неё: **{len(ch)}** из {len(sel)}."]
    out += [f"- {r['label']}, h = {r['h']}: без КЛ6b — {_v(r['selected_no_KL6b'])}, с КЛ6b — {_v(r['selected'])}." for _, r in ch.iterrows()]
    return out + [""]


JENSEN = ("КЛ6 = exp(EWMA ln(y/F)) — взвешенное среднее логарифма отношения, а не отношения. По неравенству Йенсена exp(E ln r) ≤ E r, поэтому КЛ6 даёт множитель ниже того, "
          "который минимизирует QLIKE (среднее y/F), и занижает уровень прогноза. Это не ошибка кода, а свойство формулы, объявленной в `PROTOKOL_KAL.md`; вывод «КЛ6 не принята» "
          "относится к этой формуле, а не к идее медленно меняющегося уровня. КЛ6b (`PROTOKOL_KAL2.md`) берёт EWMA самого отношения с тем же полураспадом; добавлена после просмотра КЛ6 "
          "(толкование (31)), КЛ6 остаётся в таблицах рядом.")


def dev_table(T: dict) -> list:
    out = ["| модель | h | вариант | М17 dev КЛ0 | М17 dev | снижение, % | лет лучше из 5 | DM p (одност.) | принят |", "|---|---|---|---|---|---|---|---|---|"]
    for _, r in T["KAL_DEV.csv"].iterrows():
        out.append(f"| {r['model']} | {r['h']} | {_v(r['variant'])}{' ✔' if r['selected'] else ''} | {_f(r['M17_KL0'])} | {_f(r['M17'])} | "
                   f"{_f(r['rel_pct'], 2)} | {r['years_better']} | {_f(r['dm_p1'], 3)} | {'да' if r['accepted'] else 'нет'} |")
    return out + [""]


def render(T: dict, meta: dict) -> str:
    sel = T["KAL_SEL.csv"]
    n_sel = int((sel["selected"] != "KL0").sum())
    head = ["# Калибровка уровня прогнозов (А1, Ж-313 п. 1): КЛ0–КЛ6b на сохранённых рядах", "",
            f"Статус: **исследовательский результат**; выбор — на строгом dev (t⁺ ≤ 31.12.2021) по правилу `PROTOKOL_KAL.md` разд. 4, **full — годы 2017–2025** (2026 не входит), открыт ранее и здесь только считается. "
            f"КЛ6b и гибрид h22 добавлены после просмотра КЛ6 (`PROTOKOL_KAL2.md`, толкования (30), (31)) — отступление от предрегистрации, обе версии показаны. "
            f"Протоколы sha {meta['protocol'][:12]} и {meta['protocol2'][:12]}; код `kal` sha {meta['code'][:12]}; шкала О, М17 = среднее по 17 бумагам. "
            "Прежний вывод «критерий не пройден» не меняется; калиброванные ряды — отдельный столбец.", "",
            f"Ячеек «модель × h»: {len(sel)}; с поправкой по правилу: {n_sel}; без (КЛ0): {len(sel) - n_sel}. Полураспад КЛ6 и КЛ6b — {meta['half_life']} сессий, порог 60 закрытых пар. "
            "Гибрид T4 h1 и h5 — «поправка (L1) уже включена»; **гибрид h22 = HAR-J FINAL h22 побитно, L1 в нём не применялся** (`VERIFY_KAL.md`, п. 3), поэтому к нему применены варианты как к HAR-J h22, "
            "кроме КЛ5 (ряды гибрида h1, h5 уже с L1). У гибрида ряд только на dev, full — «—».", "",
            "## 1. Главная таблица: М17 full, КЛ0 против выбранной на dev поправки", ""]
    body = main_table(T) + ["## 2. Основная спецификация (толкование (30)): исходный ряд + выбранная на dev калибровка", "",
                            "Основная спецификация ячейки — исходный ряд с калибровкой, выбранной на dev. Некалиброванный ряд (КЛ0) остаётся отдельным столбцом «до» и прежним выводом «критерий не пройден».", ""]
    body += osn_table(T) + ["## 3. КЛ6 и КЛ6b: неравенство Йенсена", "", JENSEN, ""] + kl6_table(T)
    body += ["## 4. Правило выбора на строгом dev: все варианты", ""] + dev_table(T)
    tail = ["## 5. Файлы", "", "`KAL_DEV.csv`, `KAL_FULL.csv`, `KAL_FULL_TICK.csv` (по бумагам), `KAL_FULL_YEAR.csv` (по годам), `KAL_C.csv` (оценённые c по годам и бумагам), "
            "`KAL_SEL.csv` (выбор с КЛ6b и без неё), `KAL_OSN.csv` (основная спецификация); "
            "ряды — `data/regen/gl3v/KAL/KAL.<модель>.<вариант>.<окно>.h<h>.parquet`.", ""]
    return "\n".join(head + body + tail)


def code_meta() -> dict:
    from . import pit
    return {"protocol": spec.protocol_sha(), "protocol2": spec.protocol2_sha(), "code": spec.files_sha(), "half_life": pit.HALF_LIFE}


def csv_text(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, lineterminator="\n")
