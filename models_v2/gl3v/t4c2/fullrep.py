"""Р4-H1: отчёт `T4/C2/C2H1_FULL.md` и таблицы `C2H1_FULL_F*.csv` — гибрид h1 на full 2017–2025 из сохранённой единицы `T4C2H1.full_h1_C.pkl` (только чтение).

  python3 -W ignore -m models_v2.gl3v.t4c2.fullrep          пишет (только новые файлы; иное содержимое — отказ)
  python3 -W ignore -m models_v2.gl3v.t4c2.fullrep --check  пересобирает и сверяет с файлами, ничего не пишет

DM и Холм — лист Р4-STAT (толкование (45)); здесь — ряды, М17 full, D1 full, против цели 0,300 и трёх моделей, по годам, по бумагам, без 2022. N программы — на день регистрации
(последняя строка `T4C2H1.*.full` реестра), не из живого реестра (класс № 178/215). Подпись — толкование (47).
"""
from __future__ import annotations

import pickle
import sys

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.common.m17_table import TOL_EQ
from models_v2.gl3v.t4c2 import chan, fullreg, fullrun as FR

DOC, GOAL = chan.C2_DOC, 0.300
OLD = DOC / "C2H1_FULL.csv"  # шкала О на всех ключах (hrep, закрыт): H, X, L
MODELS = ["H", "X", "L"]


def n_at_registration() -> int:
    rows = [r for r in reestr.read() if r["kind"] == "reg"]
    last = max(i for i, r in enumerate(rows) if r["id"] in fullreg.IDS)
    return len({(r["id"], r.get("h")) for r in rows[: last + 1] if r["scope"] in reestr.COUNTED_SCOPES}) + reestr.n_prior()


def load() -> dict:
    with open(FR.PKL, "rb") as f:
        return pickle.load(f)


def main_table(r: dict) -> pd.DataFrame:
    m, o = r["m17"], r["scale_o"]["m17"]
    rows = []
    for n in ["F", "B0", "H", "X", "L", "D1r", "C1k"]:
        rows.append(dict(series=n, m17_C=m[n], m17_C_no2022=r["m17_no2022"][n], d1_C=r["d1"][n], vs_L_pct=100 * (m[n] / m["L"] - 1), vs_X_pct=100 * (m[n] / m["X"] - 1),
                         vs_H_pct=100 * (m[n] / m["H"] - 1), m17_O=o.get(n, float("nan")), m17_O_vs_goal_pct=100 * (o[n] / GOAL - 1) if n in o else float("nan")))
    return pd.DataFrame(rows)


def years_table(r: dict) -> pd.DataFrame:
    y = r["by_year"][["F"] + MODELS].copy()
    y["F_lt_L"], y["F_lt_X"], y["F_lt_H"] = y["F"] < y["L"], y["F"] < y["X"], y["F"] < y["H"]
    return y.reset_index().rename(columns={"index": "year"})


def tick_table(r: dict, key: str = "by_ticker") -> pd.DataFrame:
    T = r[key] if key == "by_ticker" else r["scale_o"]["by_ticker"]
    t = T[["F"] + MODELS].copy()
    for b in MODELS:
        t[f"F_minus_{b}"] = t["F"] - t[b]
    return t.reset_index()


def counts(T: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for b in MODELS:
        d = T["F"] - T[b]
        rows.append(dict(vs=b, better=int((d < -TOL_EQ).sum()), worse=int((d > TOL_EQ).sum()), equal=int((d.abs() <= TOL_EQ).sum())))
    return pd.DataFrame(rows)


def _t(d: pd.DataFrame, nd: int = 5) -> str:
    return d.round(nd).to_markdown(index=False)


def md(r: dict, t: dict) -> str:  # xtask: длинная — линейная сборка текста отчёта из таблиц
    m, o, c2, dc = r["m17"], r["scale_o"]["m17"], r["c2"], r["dev_check"]
    top = min(MODELS, key=lambda k: m[k])
    old = pd.read_csv(OLD).set_index("series")["m17_full"]
    dev = pd.read_pickle(FR.DEV)
    yrs, cnt, cnt_o = t["years"], counts(r["by_ticker"]), counts(r["scale_o"]["by_ticker"])
    L = ["# Гибрид (команда 4), цикл 2, h = 1: полный расчёт ступени D1 на full 2017–2025 (лист Р4-H1)", "",
         "Статус: **исследовательский результат**; full 2017–2025 — одно открытие, цепочка заморожена на dev (D1 над B0 = L, p контроля к2 на dev 0,050). Числа SBER и панели — не подтверждение. "
         f"Спецификация до счёта: `C2H1_FULL_SPEC.md`; аудит баров M10 2022–2025: `docs/otchety/gl3v/DATA/M10_2022_2025.md`; бары читаются до 2025-12-31 (решение владельца Ж-314 п. 5, адресное, историческая постановка главы 3). "
         f"N программы на день регистрации: {t['n_prog']}. Ряды для листа Р4-STAT: `data/regen/gl3v/T4/T4C2H1.full_h1_C.parquet`.", "",
         f"**Итог.** Принята ступень D1 (dev). На full шкалы С М17 гибрида {m['F']:.4f} против B0 = L {m['L']:.4f} ({100 * (m['F'] / m['L'] - 1):+.2f} %), против сильнейшей самостоятельной модели ({top}, {m[top]:.4f}) "
         f"{100 * (m['F'] / m[top] - 1):+.2f} %; на dev было {dev['f_score']['m17']:.4f} против {dev['scores']['B0']['m17']:.4f} ({100 * (dev['f_score']['m17'] / dev['scores']['B0']['m17'] - 1):+.2f} %). "
         f"Цель {GOAL:.3f} — шкала О; на шкале О гибрид {o['F']:.4f} ({100 * (o['F'] / GOAL - 1):+.1f} %), цель **не достигнута**. Число шкалы С ({m['F']:.4f}) ниже 0,300, но шкалы не сравниваются: "
         f"у самих моделей М17 шкалы С на {100 * (1 - m['L'] / o['L']):.0f} % ниже шкалы О на тех же строках. Контроль к2 на full: p = {c2['p']:.3f} (перестановок не хуже F: {c2['n_le']} из 19).", "",
         "## 1. М17 full, D1 full, против цели и трёх моделей (шкала С — решение; шкала О — диагностика)", _t(t["main"]),
         "", f"Шкала О на всех ключах моделей (`C2H1_FULL.csv`, закрыт): " + ", ".join(f"{k} {old[k]:.4f}" for k in MODELS) + " — строки без сессии склада на шкале С (выходные 2025 и др.) в расчёт гибрида не входят, поэтому числа п. 1 (шкала О) ниже.", "",
         f"## 2. По годам (М17 года, шкала С); F лучше L в {int(yrs['F_lt_L'].sum())} из {len(yrs)} лет, лучше X в {int(yrs['F_lt_X'].sum())}, лучше H в {int(yrs['F_lt_H'].sum())}", _t(yrs), "",
         "## 3. По бумагам (QLIKE бумаги, 2017–2025)", "Шкала С — лучше / хуже F (допуск 1e-9):", _t(cnt), "", "Шкала О:", _t(cnt_o), "", _t(t["tick"]), "",
         "## 4. Без 2022 (диагностика, не решение)", f"М17 шкалы С без 2022: F {r['m17_no2022']['F']:.4f}, L {r['m17_no2022']['L']:.4f} ({100 * (r['m17_no2022']['F'] / r['m17_no2022']['L'] - 1):+.2f} %), "
         f"X {r['m17_no2022']['X']:.4f}, H {r['m17_no2022']['H']:.4f}; шкала О: F {r['scale_o']['m17_no2022']['F']:.4f}, L {r['scale_o']['m17_no2022']['L']:.4f}.", "",
         "## 5. Контроли и проверки", f"к1 (C1k): {m['C1k']:.4f} (шкала С); контроль D1r (`xDr` вместо `xD`): {m['D1r']:.4f}; к2 (19 блочных перестановок состояний): М17 перестановок {min(c2['m17_perm']):.4f}…{max(c2['m17_perm']):.4f}, "
         f"p = {c2['p']:.3f}, по D1 p = {c2['p_d1']:.3f}. Сверка с dev-единицей на {dc['n_common']} общих ключах из {dc['n_dev']}: максимум |разности| ln рядов {max(v for k, v in dc.items() if k not in ('n_common', 'n_dev')):.1e} (побитно). "
         f"Строк кадра full: {r['n_rows']}; без состояния xD (выходные сессии 2025 и др., z = 0): {r['n_no_state']}. Зёрна каналов по манифесту: H 1, X 3, L 1. Состояния W на full не строились (↺ 1 спецификации).", "",
         "## 6. Подпись (толкование (47))", f"Ступень D1 принята на dev; достижение цели засчитывается только при {GOAL:.3f} на full с проверками. На целевой шкале О цель {'достигнута' if o['F'] <= GOAL else 'не достигнута'} "
         f"({o['F']:.4f}); гибрид h1 — «ступень принята, цель не достигнута». Статистическая значимость (DM, Холм) — лист Р4-STAT."]
    return "\n".join(L) + "\n"


def tables(r: dict) -> dict:
    return dict(main=main_table(r), years=years_table(r), tick=tick_table(r), n_prog=n_at_registration())


def outputs(r: dict) -> dict:
    t = tables(r)
    return {"C2H1_FULL_F.csv": t["main"].to_csv(index=False), "C2H1_FULL_F_YEARS.csv": t["years"].to_csv(index=False),
            "C2H1_FULL_F_TICK.csv": t["tick"].to_csv(index=False), "C2H1_FULL_F_TICK_O.csv": tick_table(r, "O").to_csv(index=False), "C2H1_FULL.md": md(r, t)}


def main(argv: list) -> None:
    out, bad = outputs(load()), []
    for n, s in out.items():
        p = DOC / n
        if "--check" in argv:
            if not p.exists() or p.read_text(encoding="utf-8") != s:
                bad.append(n)
        elif p.exists() and p.read_text(encoding="utf-8") != s:
            bad.append(n)
        elif not p.exists():
            p.write_text(s, encoding="utf-8")
    if bad:
        raise SystemExit(f"расхождение с файлами: {bad}")
    print("ok", "(только проверка)" if "--check" in argv else "(записано)")


if __name__ == "__main__":
    main(sys.argv[1:])
