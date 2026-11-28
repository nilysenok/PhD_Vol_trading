"""Р4-T4C4a: отчёт `T4/C4/H1_FIX_KEYS.md` и таблицы `H1_FIX_KEYS_*.csv` — гибрид h1 на ключах `FIX_h1.json` (из `T4C4K.full_h1.pkl/.parquet`, только чтение).

  python3 -W ignore -m models_v2.gl3v.t4c4.h1krep          пишет (только новые файлы; иное содержимое — отказ)
  python3 -W ignore -m models_v2.gl3v.t4c4.h1krep --check  пересобирает и сверяет с файлами, ничего не пишет

DM и Холм — лист Р4-STAT (толкование (45)); здесь односторонний p Ньюи–Уэста справочно. N программы — на день регистрации (последняя пара `T4C4K.*.full`), не из живого реестра (класс № 178 / 215).
Таблицы М17, по годам, по бумагам и DM — те же функции, что у `t4c3.h1rep` (одно определение); числа прежнего расчёта читаются из `C2H1_FULL_O_F.csv`.
"""
from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, reestr
from models_v2.gl3v.t4c2 import chan as C2
from models_v2.gl3v.t4c3 import h1rep as R3
from models_v2.gl3v.t4c4 import h1k, reg

DOC, GOAL, MODELS = C2.ROOT / "docs/otchety/gl3v/T4/C4", 0.300, ["H", "X", "L"]
NAMES = ["F", "B0", "H", "X", "L", "D1r", "C1k"]


def n_at_registration() -> int:
    rows = [r for r in reestr.read() if r["kind"] == "reg"]
    last = max(i for i, r in enumerate(rows) if r["id"] in reg.k_ids())
    return len({(r["id"], r.get("h")) for r in rows[: last + 1] if r["scope"] in reestr.COUNTED_SCOPES}) + reestr.n_prior()


def load() -> dict:
    with open(h1k.PKL, "rb") as f:
        return pickle.load(f)


def losses() -> pd.DataFrame:
    p = pd.read_parquet(h1k.PQ)
    return evalq.align({k[2:]: p[["date", "ticker", "rv", k]].rename(columns={k: "f"}) for k in p.columns if k.startswith("f_")})


def sens_table(r: dict) -> pd.DataFrame:
    """М17 на всех ключах FIX и на подмножестве t⁺ ≤ 2025-12-31; прежний расчёт (`C2H1_FULL_O_F.csv`: простые H, X цикла 2; F, B0 = L те же)."""
    old = pd.read_csv(DOC.parent / "C2" / "C2H1_FULL_O_F.csv").set_index("series")["m17_O"]
    s = r["sens"]["m17"]
    return pd.DataFrame([dict(series=n, m17_fix_keys=r["m17"][n], m17_tp_2025=s[n], delta_pct=100 * (r["m17"][n] / s[n] - 1), m17_prev_C2H1_FULL_O=old.get(n, np.nan)) for n in NAMES])


def _t(d: pd.DataFrame, nd: int = 5) -> str:
    return d.round(nd).to_markdown(index=False)


def head(r: dict, t: dict) -> list:
    m, c2 = r["m17"], r["c2"]
    top = min(MODELS, key=lambda k: m[k])
    ok = bool(m["F"] <= GOAL)
    return ["# Гибрид (команда 4), h = 1: D1 над B0 = L на ключах FIX (лист Р4-T4C4a, толкование (60))", "",
            "Статус: **исследовательский результат**; full 2017–2025 открыт ранее листами Р4-H1 и Р4-T4C3 (`C2H1_FULL.md`, `C2H1_FULL_O.md`, не переписаны); здесь тот же гибрид "
            f"(цепочка D1 над L зафиксирована на dev цикла 2) на всех ключах `FIX_h1.json`: дата ≤ 2025-12-31, t⁺ ≤ 2026-02-27, {r['n_rows']} строк (t⁺ в январе 2026 — исторический дневной ряд, "
            f"только для оценки; бары M10 ≤ 2025-12-31). Спецификация до счёта — `C4_CARD.md` разд. 8; ряд: `data/regen/gl3v/T4/T4C4K.full_h1.parquet`; N программы на день регистрации: {t['n_prog']}. "
            "Числа SBER и панели — не подтверждение.", "",
            f"**Итог.** М17 full шкалы О гибрида (D1 над B0 = L) = {m['F']:.4f}; цель {GOAL:.3f} **{'достигнута' if ok else 'не достигнута'}** ({100 * (m['F'] / GOAL - 1):+.2f} %). "
            f"Против B0 = L ({m['L']:.4f}) {100 * (m['F'] / m['L'] - 1):+.2f} %, против сильнейшей самостоятельной модели ({top}, {m[top]:.4f}) {100 * (m['F'] / m[top] - 1):+.2f} %, "
            f"против X {100 * (m['F'] / m['X'] - 1):+.2f} %, против H {100 * (m['F'] / m['H'] - 1):+.2f} %. Контроль к2: p = {c2['p']:.3f} (перестановок не хуже F: {c2['n_le']} из 19); "
            f"D1r {m['D1r']:.4f}; к1 {m['C1k']:.4f}.", "",
            "## 1. М17 full шкалы О на ключах FIX: гибрид, B0, модели, контроли (цель 0,300)", _t(t["main"]), ""]


def sens(r: dict, t: dict) -> list:
    p, s = r["prev"], r["sens"]
    return ["## 2. Чувствительность: ключи FIX и подмножество t⁺ ≤ 2025-12-31 (толкование (60))",
            f"Подмножество — {s['n']} строк ({r['n_rows'] - s['n']} пар с t⁺ в январе 2026 исключены); ряды те же, не пересчитываются (F зависит только от закрытых к дате пар и состояния дня d). "
            "Прежний расчёт — простые H, X цикла 2 (`CHANNELS_h1.json`); F, B0 = L прежнего расчёта обязаны совпасть побитно на общих ключах (ниже, разд. 7).", "", _t(t["sens"]), "",
            "М17 без 2022 (диагностика): " + ", ".join(f"{k} {r['m17_no2022'][k]:.4f}" for k in NAMES[:5]) + f" (подмножество: F {s['m17_no2022']['F']:.4f}).", "",
            f"Строк без состояния D1 (F = B0, ↺ (48)): {r['n_no_state']} на ключах FIX, {r['n_no_state_tp']} на подмножестве (толкование (62): 1355 на 39 471)."
            f" Общих ключей с прежним расчётом {p['n_common']} из {p['n_old']}.", ""]


def tables(r: dict, t: dict) -> list:
    y = t["years"]
    return ["## 3. Против трёх моделей на одних ключах (DM справочно; Холм и бутстрап — лист Р4-STAT)", _t(t["stats"]), "",
            f"## 4. По годам (М17 года); F лучше L в {int(y['F_lt_L'].sum())} из {len(y)}, лучше X в {int(y['F_lt_X'].sum())}, лучше H в {int(y['F_lt_H'].sum())}", _t(y), "",
            "## 5. По бумагам (QLIKE бумаги, 2017–2025)", _t(t["tick"]), ""]


def checks(r: dict) -> list:
    c2, p = r["c2"], r["prev"]
    ok = bool(r["m17"]["F"] <= GOAL)
    return ["## 6. Проверки", f"PIT: F на кадре, обрезанном по t⁺ ≤ 2021-12-31, побитно равен F полного кадра на {r['pit']['n_cut']} строках (максимум |разности| {r['pit']['max_abs']:.1e}). "
            f"к2: М17 перестановок {min(c2['m17_perm']):.4f}…{max(c2['m17_perm']):.4f}, p = {c2['p']:.3f}; по D1 p = {c2['p_d1']:.3f}. Зёрна каналов: H {r['n_seeds']['H']}, X {r['n_seeds']['X']}, L {r['n_seeds']['L']}.", "",
            "## 7. Сверка с прежним расчётом `T4C3H1.full_h1_O` на общих ключах (максимум |разности| ln-рядов)",
            ", ".join(f"{k} {p[k]:.1e}" for k in h1k.SAME) + ". Ряды F, B0, L, D1r, C1k зависят только от L и состояния; H, X прежнего расчёта — простые версии, не сверяются.", "",
            "## 8. Подпись (толкование (47))", f"Ступень D1 принята на dev цикла 2 (шкала С, к2 p = 0,050); достижение засчитывается только при цели {GOAL:.3f} на full с проверками. "
            f"На шкале О на ключах FIX цель {'достигнута' if ok else 'не достигнута'} ({r['m17']['F']:.4f}): гибрид h1 — «ступень принята, цель {'достигнута' if ok else 'не достигнута'}»."]


def outputs(r: dict) -> dict:
    t = dict(main=R3.main_table(r), years=R3.years_table(r), tick=R3.tick_table(r), stats=R3.stats_table(r, losses()), sens=sens_table(r), n_prog=n_at_registration())
    md = "\n".join(head(r, t) + sens(r, t) + tables(r, t) + checks(r)) + "\n"
    return {"H1_FIX_KEYS_F.csv": t["main"].to_csv(index=False), "H1_FIX_KEYS_YEARS.csv": t["years"].to_csv(index=False), "H1_FIX_KEYS_TICK.csv": t["tick"].to_csv(index=False),
            "H1_FIX_KEYS_STATS.csv": t["stats"].to_csv(index=False), "H1_FIX_KEYS_SENS.csv": t["sens"].to_csv(index=False), "H1_FIX_KEYS.md": md}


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
