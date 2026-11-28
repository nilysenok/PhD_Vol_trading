"""Р4-T4C3, часть 1: отчёт `T4/C2/C2H1_FULL_O.md` и таблицы `C2H1_FULL_O_*.csv` — гибрид h1 на шкале О, все ключи (из `T4C3H1.full_h1_O.pkl/.parquet`, только чтение).

  python3 -W ignore -m models_v2.gl3v.t4c3.h1rep          пишет (только новые файлы; иное содержимое — отказ)
  python3 -W ignore -m models_v2.gl3v.t4c3.h1rep --check  пересобирает и сверяет с файлами, ничего не пишет

DM и Холм — лист Р4-STAT (толкование (45)); здесь односторонний p Ньюи–Уэста справочно (H1: гибрид лучше). N программы — на день регистрации (последняя пара `T4C3H1.*.full`),
не из живого реестра (класс № 178/215). Прежний `C2H1_FULL.md` не меняется: из него читаются только числа прежней версии (`C2H1_FULL_F.csv`, `C2H1_FULL.csv`).
"""
from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr, stats
from models_v2.gl3v.common.m17_table import TOL_EQ
from models_v2.gl3v.t4c2 import chan
from models_v2.gl3v.t4c3 import h1 as H1, h1reg

DOC, GOAL, MODELS = chan.C2_DOC, 0.300, ["H", "X", "L"]


def n_at_registration() -> int:
    rows = [r for r in reestr.read() if r["kind"] == "reg"]
    last = max(i for i, r in enumerate(rows) if r["id"] in h1reg.IDS)
    return len({(r["id"], r.get("h")) for r in rows[: last + 1] if r["scope"] in reestr.COUNTED_SCOPES}) + reestr.n_prior()


def load() -> dict:
    with open(H1.PKL, "rb") as f:
        return pickle.load(f)


def losses() -> pd.DataFrame:
    p = pd.read_parquet(H1.PQ)
    return evalq.align({k[2:]: p[["date", "ticker", "rv", k]].rename(columns={k: "f"}) for k in p.columns if k.startswith("f_")})


def stats_table(r: dict, L: pd.DataFrame) -> pd.DataFrame:
    T, rows = r["by_ticker"], []
    for b in MODELS:
        d = T["F"] - T[b]
        dm = stats.dm(L, b, "F", 1)["nw"]
        rows.append(dict(vs=b, adv_pct=100 * (1 - r["m17"]["F"] / r["m17"][b]), adv_no2022_pct=100 * (1 - r["m17_no2022"]["F"] / r["m17_no2022"][b]),
                         better=int((d < -TOL_EQ).sum()), worse=int((d > TOL_EQ).sum()), equal=int((d.abs() <= TOL_EQ).sum()),
                         years_better=int((r["by_year"]["F"] < r["by_year"][b]).sum()), t_nw=float(dm["t"]), p1_nw=float(dm["p1"])))
    return pd.DataFrame(rows)


def main_table(r: dict) -> pd.DataFrame:
    m = r["m17"]
    return pd.DataFrame([dict(series=n, m17_O=m[n], m17_O_no2022=r["m17_no2022"][n], d1_O=r["d1"][n], vs_goal_pct=100 * (m[n] / GOAL - 1), vs_L_pct=100 * (m[n] / m["L"] - 1),
                              vs_X_pct=100 * (m[n] / m["X"] - 1), vs_H_pct=100 * (m[n] / m["H"] - 1)) for n in ["F", "B0", "H", "X", "L", "D1r", "C1k"]])


def years_table(r: dict) -> pd.DataFrame:
    y = r["by_year"][["F"] + MODELS].copy()
    for b in MODELS:
        y[f"F_lt_{b}"] = y["F"] < y[b]
    return y.reset_index().rename(columns={"index": "year"})


def tick_table(r: dict) -> pd.DataFrame:
    t = r["by_ticker"][["F"] + MODELS].copy()
    for b in MODELS:
        t[f"F_minus_{b}"] = t["F"] - t[b]
    return t.reset_index()


def _t(d: pd.DataFrame, nd: int = 5) -> str:
    return d.round(nd).to_markdown(index=False)


def md(r: dict, t: dict) -> str:  # xtask: длинная — линейная сборка текста отчёта из таблиц
    m, c2, st = r["m17"], r["c2"], t["stats"]
    top = min(MODELS, key=lambda k: m[k])
    old_f = pd.read_csv(DOC / "C2H1_FULL_F.csv").set_index("series")["m17_O"]
    old_m = pd.read_csv(DOC / "C2H1_FULL.csv").set_index("series")["m17_full"]
    yrs = t["years"]
    ok = bool(m["F"] <= GOAL)
    L = ["# Гибрид (команда 4), h = 1: полный расчёт на шкале О, все ключи моделей (лист Р4-T4C3, часть 1)", "",
         f"Статус: **исследовательский результат**; full 2017–2025 открыт один раз листом Р4-H1 на шкале С (`C2H1_FULL.md`, не переписан); здесь тот же гибрид на целевой шкале О (толкование (48), ↺ к ↺ 4 карточки C2). "
         f"Спецификация до счёта: `C2H1_FULL_O_SPEC.md`; ряды для Р4-STAT: `data/regen/gl3v/T4/T4C3H1.full_h1_O.parquet`; N программы на день регистрации: {t['n_prog']}. "
         "Числа SBER и панели — не подтверждение; бары ≤ 2025-12-31, строки с t⁺ 2026 не читаются (Ж-314 п. 5).", "",
         f"**Итог.** М17 full шкалы О гибрида (D1 над B0 = {r['b0']}) = {m['F']:.4f}; цель {GOAL:.3f} **{'достигнута' if ok else 'не достигнута'}** ({100 * (m['F'] / GOAL - 1):+.2f} %). "
         f"Против B0 = L ({m['L']:.4f}) {100 * (m['F'] / m['L'] - 1):+.2f} %, против сильнейшей самостоятельной модели ({top}, {m[top]:.4f}) {100 * (m['F'] / m[top] - 1):+.2f} %, "
         f"против X {100 * (m['F'] / m['X'] - 1):+.2f} %, против H {100 * (m['F'] / m['H'] - 1):+.2f} %. Контроль к2: p = {c2['p']:.3f} (перестановок не хуже F: {c2['n_le']} из 19); "
         f"контроль D1r {m['D1r']:.4f}; к1 {m['C1k']:.4f}. Все ряды — на одних {r['n_rows']} ключах (дата и t⁺ ≤ 2025-12-31).", "",
         "## 1. М17 full шкалы О: гибрид, B0, модели, контроли (цель 0,300)", _t(t["main"]), "",
         "## 2. Две версии (↺ (48)): прежняя и новая", f"Прежняя версия (`C2H1_FULL_F.csv`, `C2H1_FULL.csv`): F шкалы С × L1, строки без сессии склада на дату t⁺ исключены: F {old_f['F']:.4f}, "
         f"B0 {old_f['B0']:.4f}; модели на ключах FIX целиком: " + ", ".join(f"{k} {old_m[k]:.4f}" for k in MODELS) + f". Новая: все ключи с t⁺ ≤ 2025-12-31, шкала О, F = B0 на {r['n_no_state']} строках без состояния D1: "
         f"F {m['F']:.4f}, B0 {m['B0']:.4f}; модели " + ", ".join(f"{k} {m[k]:.4f}" for k in MODELS) + ". Разница моделей с прежней — строки с t⁺ 2026 (не читаются, ↺ 2 спецификации); разница F — шкала и строки без состояния.", "",
         "## 3. Против трёх моделей на одних ключах (DM справочно; Холм и бутстрап — лист Р4-STAT)", _t(st), "",
         f"## 4. По годам (М17 года); F лучше L в {int(yrs['F_lt_L'].sum())} из {len(yrs)}, лучше X в {int(yrs['F_lt_X'].sum())}, лучше H в {int(yrs['F_lt_H'].sum())}", _t(yrs), "",
         "## 5. По бумагам (QLIKE бумаги, 2017–2025)", _t(t["tick"]), "",
         "## 6. Без 2022 (диагностика, не решение)", f"М17 без 2022: F {r['m17_no2022']['F']:.4f}, B0 {r['m17_no2022']['B0']:.4f} ({100 * (r['m17_no2022']['F'] / r['m17_no2022']['B0'] - 1):+.2f} %), "
         f"X {r['m17_no2022']['X']:.4f}, H {r['m17_no2022']['H']:.4f}.", "",
         "## 7. Проверки", f"PIT: F на кадре, обрезанном по t⁺ ≤ 2021-12-31, побитно равен F полного кадра на {r['pit']['n_cut']} строках (максимум |разности| {r['pit']['max_abs']:.1e}). "
         f"к2: М17 перестановок {min(c2['m17_perm']):.4f}…{max(c2['m17_perm']):.4f}, p = {c2['p']:.3f}; по D1 p = {c2['p_d1']:.3f}. Зёрна каналов: H {r['n_seeds']['H']}, X {r['n_seeds']['X']}, L {r['n_seeds']['L']}.", "",
         "## 8. Подпись (толкование (47))", f"Ступень D1 принята на dev цикла 2 (шкала С, p к2 = 0,050); достижение засчитывается только при цели {GOAL:.3f} на full с проверками. "
         f"На шкале О цель {'достигнута' if ok else 'не достигнута'} ({m['F']:.4f}): гибрид h1 — «ступень принята, цель {'достигнута' if ok else 'не достигнута'}»."]
    return "\n".join(L) + "\n"


def outputs(r: dict) -> dict:
    t = dict(main=main_table(r), years=years_table(r), tick=tick_table(r), stats=stats_table(r, losses()), n_prog=n_at_registration())
    return {"C2H1_FULL_O_F.csv": t["main"].to_csv(index=False), "C2H1_FULL_O_YEARS.csv": t["years"].to_csv(index=False), "C2H1_FULL_O_TICK.csv": t["tick"].to_csv(index=False),
            "C2H1_FULL_O_STATS.csv": t["stats"].to_csv(index=False), "C2H1_FULL_O.md": md(r, t)}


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
