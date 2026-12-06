"""HARJ-GLAVA3: виды таблиц для `GLAVA3.md` — не шире 60 знаков (блок 8, круг 2: `harj_itog2.i2_md` делит широкую таблицу по столбцам, ключевой столбец повторяется; ни одно число не теряется).
Подписи строк в тексте короче, чем в csv (csv не меняется): `SHORT`."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.harj_itog2.i2_md import md

from . import g3_konst as K, g3_tablicy as T

SHORT = {T.LBL_2026: "янв–фев 2026", T.LBL_M17: "до 2025 (М17)", T.LBL_NINE: "среднее 9 лет", T.LBL_B: "до 03.02.2026"}


def f6(x) -> str:
    return "—" if pd.isna(x) else f"{x:.6f}"


def f2(x) -> str:
    return "—" if pd.isna(x) else f"{x:+.2f}"


def g3(x) -> str:
    return "—" if pd.isna(x) else f"{x:.3f}"


def i0(x) -> str:
    return "—" if pd.isna(x) else str(int(x))


def block32(t: pd.DataFrame) -> str:
    """По h три таблицы: основная (М17, пул, цель), замены (даты, строки ряда, замены, доля) и сравнение (оригинал, предыдущая версия, вклад года)."""
    out = []
    for h in K.HORIZONS:
        d, key = t[t["h"] == h], f"h{h}"
        lab = [SHORT.get(s, s) for s in d["строка"]]
        a = pd.DataFrame({key: lab, "М17": [f6(x) for x in d["qlike_m17"]], "пул": [f6(x) for x in d["qlike_pul"]], "строк": [i0(x) for x in d["n_строк"]], "цель": [g3(x) for x in d["цель_проекта"]],
                          "откл. М17, %": [f2(x) for x in d["откл_m17_%"]], "откл. пул, %": [f2(x) for x in d["откл_pul_%"]]})
        z = pd.DataFrame({key: lab, "дат": [i0(x) for x in d["дат_прогноза"]], "строк ряда": [i0(x) for x in d["строк_ряда"]], "замен": [i0(x) for x in d["замен_фильтром"]], "замен, %": [f"{x:.4f}" if pd.notna(x) else "—" for x in d["доля_замен_%"]]})
        c = pd.DataFrame({key: lab, "оригинал": [g3(x) for x in d["оригинал"]], "текущее": [f6(x) for x in d["qlike_m17"]], "к ориг. М17, %": [f2(x) for x in d["изм_к_оригиналу_m17_%"]], "к ориг. пул, %": [f2(x) for x in d["изм_к_оригиналу_pul_%"]],
                          "пред. версия": [f6(x) for x in d["предыдущая_версия"]], "к пред., %": [f2(x) for x in d["изм_к_предыдущей_%"]], "вклад года": [f6(x) for x in d["вклад_года"]],
                          "доля вклада, %": ["—" if pd.isna(x) else f"{x:.2f}" for x in d["доля_вклада_%"]], "вклад в откл.": ["—" if pd.isna(x) else f"{x:+.6f}" for x in d["вклад_в_откл_от_цели"]]})
        out += [f"**h = {h}**", "", md(a), "", f"Замены и число дат (замены / все строки ряда, включая rv ≤ 0):\n\n{md(z)}", "", f"Сравнение с оригиналом и предыдущей версией:\n\n{md(c)}", ""]
    return "\n".join(out)


def note2019(t32: pd.DataFrame, t135: pd.DataFrame) -> str:
    """Оговорка: строка 2019 таблицы 3.2 — срез скользящего ряда; тест 2019 отдельным прогоном — другое число; оригинал диссертации — число теста."""
    sl = [t32[(t32["h"] == h) & (t32["строка"] == "2019")]["qlike_m17"].iloc[0] for h in K.HORIZONS]
    sep = t135[t135["показатель"].str.startswith("QLIKE М17, тест 2019")].iloc[0]
    j = lambda v: " / ".join(f"{x:.4f}" for x in v)  # noqa: E731
    return (f"**Строка 2019.** В оригинале строка 2019 таблицы 3.2 равна числу теста 2019 отдельным прогоном ({j(K.ORIG_T2019.values())}). Здесь строка 2019 — срез скользящего ряда (обучение растёт по годам): {j(sl)}; "
            f"тест 2019 отдельным прогоном (раздел 3) — {j([sep[f'h{h}'] for h in K.HORIZONS])}. Это разные оценки, обе даны; сравнивать строку 2019 с оригиналом надо через отдельный прогон.")


def is_count(p: str) -> bool:
    """Показатель — число строк (печатается целым): «строк …» в начале или «строк (» / «строк,» внутри подписи."""
    return p.startswith("строк") or "строк (" in p or "строк," in p


def numbered(rows: list, label: str = "№") -> str:
    """Таблица «№ — h1, h5, h22» и список «№ — полное название показателя» перед ней (длинная подпись не помещается в 60 знаков вместе с числами); rows — [(название, [h1, h5, h22 строками])]."""
    legend = "\n".join(f"{i}. {name}" for i, (name, _) in enumerate(rows, 1))
    df = pd.DataFrame([[str(i), *v] for i, (_, v) in enumerate(rows, 1)], columns=[label, "h1", "h5", "h22"])
    return f"{legend}\n\n{md(df, 4, 1)}"


def three(t: pd.DataFrame, fmt) -> str:
    """Показатели из строк csv (`показатель`, h1, h5, h22): нумерованный список и таблица; `fmt(название, значение)` — формат нецелых."""
    rows = [(r["показатель"] + (f" [{r['единицы']}]" if "единицы" in r else ""), [i0(r[f"h{h}"]) if is_count(r["показатель"]) else fmt(r["показатель"], r[f"h{h}"]) for h in K.HORIZONS]) for _, r in t.iterrows()]
    return numbered(rows)


def row135(t: pd.DataFrame) -> str:
    d = t[t["таблица"] == "3.1"].iloc[0]
    main = pd.DataFrame([[tab, "HAR-J", *(f6(d[f"h{h}"]) for h in K.HORIZONS)] for tab in ("3.1", "3.3", "3.5")], columns=["таблица", "строка", "h1", "h5", "h22"])
    return md(main, 4, 2) + "\n\n" + three(t.iloc[3:], lambda _p, v: f"{v:.6f}")


def row38(t: pd.DataFrame) -> str:
    return three(t, lambda _p, v: f"{v:.4f}")


def row36(t: pd.DataFrame) -> str:
    return three(t, lambda p, v: f2(v) if "откл" in p else f"{v:.6f}")
