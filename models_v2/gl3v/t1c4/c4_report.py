"""T1 цикл 4 (h = 22): генератор отчёта C4_DEV.md из таблиц. python3 -m models_v2.gl3v.t1c4.c4_report --write | --check
--check ничего не пишет: пересобирает таблицы из рядов и текст из таблиц, сверяет с файлами; сверяет реестр цикла 4 (карточка, порядок «регистрация до результата»,
число пар по своим строкам цикла — не N программы, № 178/215). Все числа берутся из таблиц, в текст не вписаны."""
from __future__ import annotations

import hashlib
import json
import sys

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1c4 import c4_run, c4_spec as S, c4_tables as T

D = T.DOCS
c = lambda x, d=2, s=False: (f"{x:+.{d}f}" if s else f"{x:.{d}f}").replace(".", ",")
yes = lambda b: "да" if b else "нет"


def md(df: pd.DataFrame) -> str:
    rows = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    return "\n".join(rows + ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])


def resid_section() -> list:
    ry, rt, rs, rl = (pd.read_csv(D / f"dev_resid_{k}.csv") for k in ("year", "ticker", "sum", "level"))
    sm = rs.set_index("metric")["value"]
    y = pd.DataFrame({"год": ry["yr"], "строк": ry["n"], "QLIKE": ry["qlike"].map(lambda v: c(v, 3)), "смещение: среднее ln(y/f)": ry["bias_mean_e"].map(lambda v: c(v, 3, True)),
                      "медиана": ry["bias_median_e"].map(lambda v: c(v, 3, True)), "σ": ry["sd_e"].map(lambda v: c(v, 3))})
    t = rt.assign(qlike=rt["qlike"].map(lambda v: c(v, 3)), bias_mean_e=rt["bias_mean_e"].map(lambda v: c(v, 3, True)))
    lv = rl.assign(bias_mean_e=rl["bias_mean_e"].map(lambda v: c(v, 3, True)), qlike=rl["qlike"].map(lambda v: "" if pd.isna(v) else c(v, 3)))
    return ["## 1. Анализ остатков FINAL (`T1-C2-B0`, h = 22), dev 2017–2021, e = ln y − ln f (положительное — прогноз занижен)", "", md(y), "",
            f"Верхний 1 % строк даёт {c(100 * sm['top1pct_share_of_loss'], 1)} % суммы потерь. Доля дисперсии e, общая по бумагам в дате: {c(100 * sm['common_var_share'], 1)} %. "
            f"Автокорреляция дневного среднего e по бумагам: лаг 1 — {c(sm['autocorr_daily_mean_lag1'])}, 5 — {c(sm['autocorr_daily_mean_lag5'])}, 22 — {c(sm['autocorr_daily_mean_lag22'])}, 44 — {c(sm['autocorr_daily_mean_lag44'])}.", "",
            "По бумагам:", "", md(t), "",
            "**После просмотра результатов гипотез** (обосновывает следующую гипотезу, не выбор): терцили ln f и корреляции остатка с уровнем.", "", md(lv), ""]


def hyp_section(st: pd.DataFrame) -> list:
    t = pd.DataFrame({"гипотеза": st["hyp"], "Δ против B0, %": st["delta"].map(lambda v: c(v, 2, True)), "лучше в годах": st["better_years"], "худший год, %": st["worst_pct"].map(lambda v: c(v, 2, True)),
                      "бумаг лучше": st["ticker_better"], "p DM": st["p1"].map(lambda v: c(v, 4)), "p Холма (m = 3)": st["p_holm"].map(lambda v: c(v, 4)),
                      "контроль": st["ctrl"], "Δ контроля (среднее), %": st["ctrl_mean"].map(lambda v: c(v, 2, True)), "доля эффекта, %": st["ctrl_share_pct"].map(lambda v: c(v, 0)),
                      "решение": ["принята" if a else "не принята: " + f for a, f in zip(st["accepted"], st["failed"])]})
    d = pd.DataFrame({"контроль": st["ctrl"], "мин": st["ctrl_min"].map(lambda v: c(v, 2, True)), "медиана": st["ctrl_median"].map(lambda v: c(v, 2, True)), "среднее (решает)": st["ctrl_mean"].map(lambda v: c(v, 2, True)),
                      "q0,9": st["ctrl_q90"].map(lambda v: c(v, 2, True)), "макс": st["ctrl_max"].map(lambda v: c(v, 2, True)), "реализаций": st["n_draws"],
                      "с Δ ≥ 0,5·Δ(H)": st["n_ge_half"], "p по перестановкам": st["p_perm"].map(lambda v: c(v, 4))})
    return ["## 2. Гипотезы цикла 4 против B0 = FINAL (dev, h = 22; условия 1–6 карточки)", "", md(t), "",
            "Гипотезы: " + "; ".join(f"{k} — {v}" for k, v in S.HYP.items()) + ".", "",
            "## 3. Контроли по всему распределению (C1, C3 — 20 сдвигов добавленного блока; C2 — одно значение), Δ против B0, %", "", md(d), "",
            "C2 — ряд B0 со сдвигом ln F на κ шага (среднее ln yc − ln y по обучающим парам): уровень без модели обучения на новой цели. "
            "При доле эффекта выше 100 % эффект H2 целиком объясняется уровнем.", ""]


def text() -> str:  # xtask: длинная — линейная сборка разделов отчёта из таблиц
    st = pd.read_csv(D / "dev_stage.csv").fillna({"failed": ""})
    dec, meta = json.loads((D / "decision.json").read_text()), json.loads((D / "meta.json").read_text())
    nb, yr, m = pd.read_csv(D / "dev_neigh.csv"), pd.read_csv(D / "dev_years.csv"), pd.read_csv(D / "dev_m17.csv")
    fr = pd.read_csv(D / "full_ref.csv").iloc[0]
    best = st.loc[st["delta"].idxmax()]
    o = ["# C4_DEV — HAR-J, цикл 4 (h = 22): гипотезы H1–H3, scope dev (2017–2021)", "",
         f"Статус: **разработка; независимая проверка не проводилась; результат получен.** Карточка и правило — `C4_CARD.md` (sha256 `{c4_run.R.card_sha(c4_run.CYC)[:8]}…` в `note` реестра), регистрация до счёта. "
         "Раскрытие (карточка разд. 0): остатки FINAL на dev просмотрены до карточки; числа full гипотез не просматривались.", "",
         "## 0. Итог", "",
         f"- Принята на dev: **{dec['selected'] or 'ни одна'}** ({', '.join(k + ': ' + yes(v['accepted']) for k, v in dec['hyp'].items())}). Full не считается: ни одна гипотеза не принята.",
         f"- Лучшая по Δ на dev — {best['hyp']} ({c(best['delta'], 2, True)} %), но её контроль {best['ctrl']} даёт {c(best['ctrl_mean'], 2, True)} % — эффект {'целиком объясняется уровнем' if best['ctrl_share_pct'] >= 100 else 'частично объясняется уровнем'}; не принята.",
         f"- Цель М17 full ≤ {c(fr['target_M17'], 3)}: FINAL h = 22 — {c(fr['M17_full'], 4)} (D1 {c(fr['D1_full'], 4)}); результат цикла 4 не меняет число и **не достигает цели** (потолок: число full — просмотр). Калибровка h = 22 не принята (`KAL.md`), не применяется.", ""]
    o += resid_section() + hyp_section(st)
    o += ["## 4. Δ по годам dev против B0, %", "", md(yr.round(2).astype(str)), "",
          "## 5. Соседи и справочные ряды (Δ против B0, h = 22)", "",
          md(nb.assign(Qa=nb["Qa"].map(lambda v: c(v, 4)), Qb=nb["Qb"].map(lambda v: c(v, 4)), delta=nb["delta"].map(lambda v: c(v, 2, True)), p1=nb["p1"].map(lambda v: c(v, 4)),
                       worst_pct=nb["worst_pct"].map(lambda v: c(v, 2, True)))), "",
          "## 6. М17 и D1 dev (отдельные столбцы, Д7)", "", md(m.assign(M17=m["M17"].map(lambda v: c(v, 4)), D1=m["D1"].map(lambda v: c(v, 4)))), "",
          "## 7. Сверки", "",
          f"- D1 dev B0 = {c(meta['D1_B0'], 4)}; строк на общем наборе ключей: {meta['n_rows']}; κ по шагам (контроль C2): " + ", ".join(f"{k}: {c(v, 4, True)}" for k, v in meta["kappa"].items()) + ".",
          "- Вложение: `c4_walk` с регрессорами B0 воспроизводит ряд `T1-C2-B0` побитно (`tests/test_gl3v_t1c4_walk.py`).", "",
          "## 8. Следующая гипотеза (второй из двух дополнительных циклов, Ж-313 п. 10) — не принята к счёту, обоснование", "",
          "Остаток зависит от уровня прогноза (разд. 1, терцили ln f): чем выше прогноз, тем сильнее он завышен; корреляция с рыночным уровнем близка к нулю (H1 не помогла). "
          "Смещение велико и отрицательно в спокойные 2017–2019 и близко к нулю в 2020–2021 (разд. 1), поэтому постоянная поправка уровня (H2, C2, КЛ) не устойчива по годам. "
          "Кандидат цикла 5: сжатие наклонов — оценка с ограничением суммы коэффициентов ln RV (d + w + m) или сжатие ln ŷ к среднему бумаги. Карточка и контроль (сдвиг, перемешанный вход) — до счёта; решение за дирижёром.", "",
          "## 9. Что не сделано", "", "Независимая проверка; full (нет принятой гипотезы); h = 1, 5; К3 в FINAL; правка рядов и кода циклов 1–3B."]
    return "\n".join(o) + "\n"


def rows_c4() -> list:
    return [r for r in reestr.read() if r["team"] == "T1" and r["cycle"] == S.CYCLE]


def check() -> list:
    bad = []
    for name, want in T.build_dev().items():
        if (D / name).read_text() != want:
            bad.append(f"{name}: не совпадает с пересборкой из рядов")
    rows = rows_c4()
    card = hashlib.sha256(c4_run.CARD.read_bytes()).hexdigest()[:8]
    regs = [r for r in rows if r["kind"] == "reg"]
    if any(f"card={card}" not in r["note"] for r in regs):
        bad.append("карточка в note реестра не совпадает с файлом")
    pairs = {(r["id"], r["h"]) for r in regs}
    if len({p for p in pairs if not p[0].startswith(S.PFX + S.FULL_ID)}) != 6 or len(pairs) > 7:
        bad.append(f"пар цикла 4: {len(pairs)} (ожидалось 6 dev + ≤ 1 full)")
    order = {r["kind"] + r["id"] + r["h"]: i for i, r in enumerate(rows)}
    if any(order[f"reg{r['id']}{r['h']}"] > order[f"res{r['id']}{r['h']}"] for r in rows if r["kind"] == "res"):
        bad.append("результат записан раньше регистрации")
    if json.loads((D / "decision.json").read_text())["selected"] is not None:
        bad.append("принята гипотеза: отчёт построен для случая «ни одна не принята»; нужен лист full")
    if (D / "C4_DEV.md").read_text() != text():
        bad.append("C4_DEV.md не совпадает с текстом из таблиц")
    return bad


def main(argv: list) -> int:
    if argv not in (["--write"], ["--check"]):
        print("флаги: --write | --check")
        return 2
    if argv == ["--write"]:
        T.write_dev()
        (D / "C4_DEV.md").write_text(text())
        return 0
    bad = check()
    print("\n".join(bad) if bad else "C4 --check: ок")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
