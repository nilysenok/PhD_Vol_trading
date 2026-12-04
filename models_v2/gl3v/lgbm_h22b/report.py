"""H22B: таблицы, H22B_DEV.md и сверка (`check` ничего не пишет). Все числа текста берутся из словаря `build_all`."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h22b import evalh, sloy, store

TAB = store.RES / "H22B_TAB.csv"
STOP_CSV = store.RES / "STOP.csv"
DEV_MD = store.RES / "H22B_DEV.md"


def rows(R: dict) -> pd.DataFrame:
    """Плоская таблица: ряд → эффект/годы/бумаги/p."""
    items = [("кандидат H22-3 (3 зерна) против F3", R["final_vs_f3"]), ("кандидат H22-3 (3 зерна) против среза H22-5", R["final_vs_slice"]),
             ("срез H22-5 против F3", R["slice_vs_f3"]), ("контроль: перестановка цели (зерно 42) против F3", R["control"])]
    items += [(f"кандидат, зерно {s} против F3", v) for s, v in R["seeds"].items()]
    return pd.DataFrame([{"ряд": n, **v} for n, v in items])


def md(R: dict, st: pd.Series) -> str:
    r3, rs, sl = R["final_vs_f3"], R["final_vs_slice"], R["slice_vs_f3"]
    ys = " / ".join(f"{r3[f'y{y}_pct']:+.2f}" for y in range(2017, 2022))
    cond = "\n".join(f"- {k}: {'да' if v else 'НЕТ'}" for k, v in R["verdict"]["conditions"].items())
    sd = "; ".join(f"{s}: {v['effect_pct']:+.2f} %" for s, v in R["seeds"].items())
    return f"""# H22B_DEV — H22-3 (относительная цель), dev 2017–2021 (потолок; подбор и счёт на одних данных, full не считался)

## Правило остановки (записано до остальных 12 обучений, `STOP.csv`, {st['utc']} UTC)
Зерно 42, шаги 2017–2019 (3 обучения): М17 кандидата {st['M17_cand']:.6f}, среза {st['M17_slice']:.6f}; эффект к срезу {st['effect_vs_slice_pct']:+.2f} % (порог {st['limit_pct']:+.1f} %); к F3 {st['effect_vs_f3_pct']:+.2f} %. Решение: **{st['decision']}**.

## Итог (15 обучений, 3 зерна, геометрическое среднее)
- База М17 dev F3 = {r3['M17_base']:.6f} (ожидалось 0,526468); кандидат М17 = {r3['M17']:.6f}; срез М17 = {rs['M17_base']:.6f}.
- Эффект к F3: **{r3['effect_pct']:+.2f} %**; к срезу: **{rs['effect_pct']:+.2f} %** (срез к F3: {sl['effect_pct']:+.2f} %).
- Годы 2017…2021 к F3, %: {ys}; лет лучше {r3['years_better']} из {r3['n_years']}, худший {r3['worst_year_pct']:+.2f} %.
- Бумаг лучше F3: {r3['tickers_better']} из {r3['n_tickers']}; к срезу: {rs['tickers_better']} из {rs['n_tickers']}.
- p DM (NW, лаг 21, односторонний): к F3 {r3['dm_p1']:.4f}; к срезу {rs['dm_p1']:.4f}.
- По зёрнам к F3: {sd}.
- Контроль (цель обучения переставлена внутри даты цели, зерно 42, 5 обучений): эффект {R['control']['effect_pct']:+.2f} % (порог: меньше {0.5 * r3['effect_pct']:.2f} %).
- Тождество рынка: identity_max = {R['identity_max']:.2e} (порог 1e-12); max t⁺ = {R['max_tp']}; шаги {R['steps']}.

## Вердикт по условиям карточки
{cond}

R2 к F3 (а)–(д): **{'пройден' if R['verdict']['R2'] else 'не пройден'}**. Модель оправдана (R2 и срез ≥ 1,0 % при p < 0,10 и контроль): **{'да' if R['verdict']['justified'] else 'нет'}**.
Слой не в пользу модели: если «нет» — принимается более простой срез (карточка).
"""


def stop_rows(D: pd.DataFrame) -> dict:
    """Строки при остановке: зерно 42, шаги 2017–2019 (годы только эти)."""
    Z = store.read_all("Z", 42, evalh.STOP_YEARS)
    f3, fs, fc = D["f"].to_numpy(), sloy.slice_f(D), np.exp(evalh.cand_ln(D, Z).to_numpy())
    yr = evalh.STOP_YEARS
    return {"кандидат против среза": sloy.row(D, fs, fc, yr), "кандидат против F3": sloy.row(D, f3, fc, yr), "срез против F3": sloy.row(D, f3, fs, yr)}


def md_stop(S: dict, st: pd.Series) -> str:
    def line(n, v):
        ys = " / ".join(f"{v[f'y{y}_pct']:+.2f}" for y in evalh.STOP_YEARS)
        return (f"- {n}: М17 базы {v['M17_base']:.6f} → {v['M17']:.6f}; эффект **{v['effect_pct']:+.2f} %**; годы 2017/2018/2019: {ys}; "
                f"бумаг лучше {v['tickers_better']} из {v['n_tickers']}; p DM {v['dm_p1']:.4f}")
    body = "\n".join(line(n, v) for n, v in S.items())
    return f"""# H22B_DEV — H22-3 (относительная цель), dev (потолок; full не считался и не читался)

## Правило остановки (записано в `STOP.csv`, {st['utc']} UTC, до запуска остальных 12 обучений)
Зерно 42, шаги 2017–2019 (3 обучения, журнал `RUNLOG.csv`). Эффект к срезу H22-5 {st['effect_vs_slice_pct']:+.2f} % при пороге {st['limit_pct']:+.1f} %. Решение: **{st['decision']}**.
{body}

Остальные 12 обучений и контроль перестановкой **не запускались** (правило карточки). Итоговых М17 за 5 лет, по зёрнам, бумаг из 17 за 2017–2021 и вердикта по условиям R2 нет: остановка по карточке.
Следствие по карточке: принимается более простой срез (эффект и условия среза — `docs/plany/lgbm/gipotezy_h22/H22-5.md`, диагностика).
"""


def write(D: pd.DataFrame) -> None:
    st = pd.read_csv(STOP_CSV).iloc[0]
    if st["decision"] == "STOP":
        S = stop_rows(D)
        pairs = ((TAB, pd.DataFrame([{"ряд": n, **v} for n, v in S.items()]).to_csv(index=False)), (DEV_MD, md_stop(S, st)))
    else:
        R = evalh.build_all(D)
        pairs = ((TAB, rows(R).to_csv(index=False)), (DEV_MD, md(R, st)))
    for p, txt in pairs:
        if p.exists() and p.read_text() != txt:
            raise SystemExit(f"отказ: {p.name} уже записан с иным содержимым")
        p.write_text(txt)
    print(f"записано: {TAB.name}, {DEV_MD.name}")


def check(D: pd.DataFrame) -> list[str]:
    """Список расхождений (пусто = OK): STOP, таблица, тождество, границы, порядок обучений по журналу."""
    bad = []
    st = pd.read_csv(STOP_CSV).iloc[0]
    Z42 = pd.concat([store.read_all("Z", 42, evalh.STOP_YEARS)], ignore_index=True)
    s = evalh.stop_rule(D, Z42)
    if s["decision"] != st["decision"] or not np.isclose(s["effect_vs_slice_pct"], st["effect_vs_slice_pct"], atol=1e-9):
        bad.append("STOP.csv не совпал с пересчётом")
    if not TAB.exists() or not DEV_MD.exists():
        return bad + ["нет H22B_TAB.csv / H22B_DEV.md"]
    if st["decision"] == "STOP":
        S = stop_rows(D)
        if pd.read_csv(TAB)["ряд"].tolist() != list(S) or not np.allclose(
                pd.read_csv(TAB).drop(columns="ряд").to_numpy(float), pd.DataFrame(list(S.values())).to_numpy(float), atol=1e-9, equal_nan=True):
            bad.append("H22B_TAB.csv (остановка) не совпал с пересчётом")
        if DEV_MD.read_text() != md_stop(S, st):
            bad.append("H22B_DEV.md не совпал с таблицей")
        lg = pd.read_csv(store.LOG)
        if int(lg["trained"].sum()) != 3 or set(lg["year"]) != set(evalh.STOP_YEARS) or set(lg["seed"]) != {42}:
            bad.append("журнал: при остановке должно быть ровно 3 обучения (зерно 42, 2017–2019)")
        mx = max(store.read_all("Z", 42, evalh.STOP_YEARS)["tp"])
        if str(mx.date()) > "2021-12-30" or max(lg["year"]) >= 2022:
            bad.append("граница dev нарушена")
        print(f"max_tp={mx.date()} steps={sorted(set(lg['year']))} trained={int(lg['trained'].sum())}")
        return bad
    R = evalh.build_all(D)
    old, new = pd.read_csv(TAB), rows(R)
    if list(old["ряд"]) != list(new["ряд"]) or not np.allclose(old.drop(columns="ряд").to_numpy(float), new.drop(columns="ряд").to_numpy(float), atol=1e-9, equal_nan=True):
        bad.append("H22B_TAB.csv не совпал с пересчётом")
    if R["identity_max"] > 1e-12:
        bad.append(f"тождество рынка {R['identity_max']:.2e} > 1e-12")
    if R["max_tp"] > "2021-12-30" or not set(R["steps"]) <= set(range(2017, 2022)):
        bad.append(f"граница: max_tp {R['max_tp']}, шаги {R['steps']}")
    if DEV_MD.read_text() != md(R, st):
        bad.append("H22B_DEV.md не совпал с таблицей")
    lg = pd.read_csv(store.LOG)
    if int(lg["trained"].sum()) > 20:
        bad.append(f"обучений в журнале {int(lg['trained'].sum())} > 20")
    late = lg[~((lg["kind"] == "Z") & (lg["seed"] == 42) & (lg["year"] <= 2019))]
    if (late["utc"] <= st["utc"]).any():
        bad.append("обучение вне правила остановки начато до записи решения")
    return bad
