"""T2S6: текст отчёта S6_DX.md — таблицы DX1–DX7 (`dx.py`, файлы `DX_*.csv`) и выводы, собранные из этих таблиц (числа не вписываются руками, № 125). Только просмотр (71)."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t2s4.report import f, tab
from models_v2.gl3v.t2s6 import dx, spec as S


def read(n: str) -> pd.DataFrame:
    return pd.read_csv(dx.PATH[n])


def seeds_rows(t: pd.DataFrame) -> list:
    out = []
    for name in ("Kc", "K3"):
        s = t[(t["spec"] == name) & ~t["seed"].isin(["mean3", "mean20"])]
        row = [name]
        for c in ("m17_dev", "m17_full"):
            v = s[c].astype(float)
            row += [f(v.mean()), f(v.std(ddof=1), 5), f"{100 * v.std(ddof=1) / v.mean():.3f}", f(v.min()), f(v.max()), f"{100 * (v.max() - v.min()) / v.mean():.3f}"]
        m = t[(t["spec"] == name) & t["seed"].isin(["mean3", "mean20"])].set_index("seed")
        out.append(row + [f(m.loc["mean3", "m17_dev"]), f(m.loc["mean3", "m17_full"]), f(m.loc["mean20", "m17_dev"]), f(m.loc["mean20", "m17_full"])])
    return out


def margin(t: pd.DataFrame, what: str, key: str) -> float:
    return float(t[(t["what"] == what) & (t["key"] == key)]["value"].iloc[0])


def findings() -> list:
    d1, d2, d3, d4, d5, d6 = (read(n) for n in ("DX1_seeds", "DX2_years", "DX3_tickers", "DX4_trees", "DX5_shift", "DX6_margin"))
    kc = d1[(d1["spec"] == "Kc") & ~d1["seed"].isin(["mean3", "mean20"])]
    s42 = d1[(d1["spec"] == "Kc") & (d1["seed"] == "42")].iloc[0]
    y22, top = d2[d2["year"] == 2022].iloc[0], d3.sort_values("contribution_full", ascending=False).iloc[0]
    base4, g = d4[d4["cap"] == 51].iloc[0], S.GOAL
    pb = d6[d6["what"].str.startswith("бутстрап по датам")]
    p42, p20 = (float(pb[(pb["what"].str.endswith(tag)) & (pb["key"] == "P(М17 full ≥ цели)")]["value"].iloc[0]) for tag in ("зерно 42", "среднее 20 зёрен"))
    lvl = d6[d6["what"].str.startswith("множитель уровня прогноза 1.1")]
    lvl_full = float(lvl[lvl["key"] == "М17 full"]["value"].iloc[0])
    return [f"1. Зёрна. У `Kc` (зерно 42) М17 dev {s42['m17_dev']:.4f}, full {s42['m17_full']:.4f}; по двадцати зёрнам sd М17 dev {kc['m17_dev'].std(ddof=1):.5f} ({100 * kc['m17_dev'].std(ddof=1) / kc['m17_dev'].mean():.3f} % от среднего), "
            f"full {kc['m17_full'].std(ddof=1):.5f} ({100 * kc['m17_full'].std(ddof=1) / kc['m17_full'].mean():.3f} %); наибольший М17 full среди зёрен {kc['m17_full'].max():.4f} — запас до цели {100 * (g - kc['m17_full'].max()) / g:.1f} %.",
            f"2. Годы. Вклад 2022 в М17 full {y22['contribution_to_m17_full']:.4f} из {d2['contribution_to_m17_full'].sum():.4f} ({100 * y22['contribution_to_m17_full'] / d2['contribution_to_m17_full'].sum():.1f} %); М17 года 2022 {y22['m17_mean']:.3f} "
            f"(по зёрнам {y22['m17_min']:.3f}–{y22['m17_max']:.3f}). Запас стирается ростом потери 2022 на {margin(d6, 'рост потери года 2022, стирающий запас, %', 'Kc зерно 42'):.1f} %.",
            f"3. Бумаги. Наибольший вклад в М17 full — {top['ticker']} (QLIKE full {top['q_full']:.3f}, dev {top['q_dev']:.3f}); без неё М17 full {top['m17_full_without']:.4f}. Вклады бумаг (LOTO) — таблица DX3; диагностика (45) в решениях не используется.",
            f"4. ES и деревья. При потолке 30 / 40 М17 full {d4[d4['cap'] == 30]['m17_full'].iloc[0]:.4f} / {d4[d4['cap'] == 40]['m17_full'].iloc[0]:.4f} (цель {g:.3f}); при потолке 80 — {d4[d4['cap'] == 80]['m17_full'].iloc[0]:.4f} "
            f"(ES выбирает {int(d4[d4['cap'] == 80]['trees_min'].iloc[0])}–{int(d4[d4['cap'] == 80]['trees_max'].iloc[0])} деревьев, листьев больше). При потолке 400 ES выбирает {int(d4[d4['cap'] == 400]['trees_min'].iloc[0])}–{int(d4[d4['cap'] == 400]['trees_max'].iloc[0])} деревьев (при 51 — {int(base4['trees_min'])}–{int(base4['trees_max'])}); "
            f"М17 dev {d4[d4['cap'] == 400]['m17_dev'].iloc[0]:.4f} против {base4['m17_dev']:.4f}, full {d4[d4['cap'] == 400]['m17_full'].iloc[0]:.4f} против {base4['m17_full']:.4f} (среднее пяти зёрен).",
            f"5. Сдвиг переоценки на 1 / 2 / 3 мес. назад: М17 dev {', '.join(f(x) for x in d5['m17_dev'][1:])} против {f(d5['m17_dev'][0])}; full {', '.join(f(x) for x in d5['m17_full'][1:])} против {f(d5['m17_full'][0])}; "
            f"год 2022: {', '.join(f(x, 3) for x in d5['m17_2022'][1:])} против {f(d5['m17_2022'][0], 3)}.",
            f"6. Запас. Бутстрап по датам: P(М17 full ≥ цели) {p42:.4f} для зерна 42 и {p20:.4f} для среднего двадцати зёрен. Множитель уровня прогноза 1,1 поднимает М17 full до {lvl_full:.4f} (цель {g:.3f})."]


def text() -> list:
    row = next(r for r in reestr.read() if r["kind"] == "reg" and r["id"] == f"{S.PREFIX}.DX")
    out = ["# S6_DX — диагностика устойчивости `T2S4.Kc` (XGBoost h22)", "",
           f"Статус: просмотр (71): ничего не отбирает; full — справочно. Регистрация `T2S6.DX` до счёта: код {row['code_sha'][:10]}, время {row['time']}. Цель {S.GOAL:.3f}; рекомендованная — `Kc` (вход `rv_m0`, глубина 3, ES-потолок 51, переобучение раз в 2 года). "
           "Таблицы: `DX_*.csv` в этом каталоге. «K3» в DX1 — глубина 6 при тех же входе, ES-потолке 51 и переобучении раз в 2 года (`dx.DEEP`), а не записанный ряд `T2S2.K3`. Сдвиг переоценки — все границы t⁺ обучения и блока ES раньше на 1–3 мес. (вперёд не считается — заглядывание).", ""]
    out += ["## Выводы (числа — из таблиц ниже)", ""] + findings() + [""]
    out += ["## DX1 — разброс по зёрнам 42–61", ""]
    out += tab(["модель", "dev: среднее", "sd", "sd, %", "min", "max", "размах, %", "full: среднее", "sd", "sd, %", "min", "max", "размах, %", "среднее 3 зёрен: dev", "full", "среднее 20 зёрен: dev", "full"], seeds_rows(read("DX1_seeds"))) + [""]
    for n, title in (("DX2_years", "DX2 — по годам (М17 года full; вклад в М17 full)"), ("DX3_tickers", "DX3 — по бумагам (LOTO: М17 full без бумаги — диагностика (45))"), ("DX4_trees", "DX4 — число деревьев и потолок ES (пять зёрен)"),
                     ("DX5_shift", "DX5 — сдвиг даты переоценки назад, мес. (пять зёрен)"), ("DX6_margin", "DX6 — запас: бутстрап по датам, сдвиг уровня"), ("DX7_kl3c", "DX7 — множитель КЛ3 на даты начала лет")):
        t = read(n)
        out += [f"## {title}", ""] + tab(list(t.columns), [[f(c, 5) if isinstance(c, float) else c for c in r] for r in t.itertuples(index=False)]) + [""]
    return out
