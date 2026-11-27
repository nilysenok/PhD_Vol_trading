"""T1 цикл 3: генератор отчётов C3_DEV.md / C3_FULL.md из таблиц и рядов. python3 -m models_v2.gl3v.t1c3.c3_report --write | --check
--check ничего не пишет: пересобирает таблицы из рядов и текст из таблиц и сверяет с файлами; C3_FULL.md обязан быть тогда и только тогда,
когда ступень принята хотя бы на одном h. Неизвестный флаг — отказ без записи. N цикла — по строкам своего цикла (не N программы, № 178/215)."""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t1c3 import c3_spec as S, c3_tables as T

D = T.DOCS
SER = ["K0", "B0", "K6x0", "K6d", "C-K6d-sh", "HARC", "C-HARC-sh"]
NAME = {"B0": "B0 = FINAL (К1+К5a)", "HARC": "HAR-C (T1-C3-HARC)", "C-HARC-sh": "контроль C-HARC-sh (T1-C3-C-HARC-sh)"}
YES = lambda b: "да" if b else "нет"


def c(x, d=2, sign=False) -> str:
    return f"{x:+.{d}f}".replace(".", ",") if sign else f"{x:.{d}f}".replace(".", ",")


def md(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    cell = lambda col, v: "—" if isinstance(v, float) and pd.isna(v) else fmt[col](v) if col in fmt else (f"{v:.4f}" if isinstance(v, float) else str(v))
    rows = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    rows += ["| " + " | ".join(cell(col, v) for col, v in zip(df.columns, r)) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def own_pairs() -> dict:
    rows = [r for r in reestr.read() if r["kind"] == "reg" and r["team"] == "T1" and r["cycle"] == "3"]
    return {sc: len({(r["id"], r["h"]) for r in rows if r["scope"] == sc}) for sc in ("dev", "full")}


def dev_text() -> str:
    st = pd.read_csv(D / "dev_stage.csv").fillna({"failed": "", "failed_literal": ""}).set_index("h")
    dec = json.loads((D / "decision.json").read_text())
    m17, meta = pd.read_csv(D / "dev_m17.csv"), json.loads((D / "meta.json").read_text())
    out = ["# C3_DEV — T1-C3, HAR-C, цикл 3, h = 5 и 22, scope dev (2017–2021), шкала О", "",
           "**Раскрытие (первой строкой).** Аналитик круга 2 (Н3) видел эффект на dev до регистрации: приближение HAR-C — контроль C-K6d-sh цикла 2 "
           "(`C2_DEV.md` разд. 7.1). Сам ряд HAR-C до регистрации не считался. Гипотеза — из диагностики, dev по ней просмотрен: число ниже — проверка на тех же "
           "данных, не независимое подтверждение. Своих ошибок, меняющих числа, не найдено; в `--known` до регистрации исправлено побитное сравнение (R + D) − R.", "",
           "Статус: **разработка, до теста и независимой проверки; scope dev; данные ≥ 2022 в выборе не участвовали.** Карточка `C3_CARD.md` sha256 "
           "`ea8fc9b6…` (в `note` каждой строки реестра цикла 3). Δ = (1 − Q_A/Q_B)·100 %, положительное — лучше; база — B0 = FINAL. Таблицы собраны "
           "`python3 -m models_v2.gl3v.t1c3.c3_run --dev` из рядов `data/regen/gl3v/T1/T1-C3-*` и закрытых рядов цикла 2 (только чтение); отчёт — этим генератором.", "",
           "## 0. Итог", ""]
    rows = [{"h": h, "Δ HAR-C против B0, %": r["delta"], "контроль C-HARC-sh, % эффекта": r["ctrl_share_pct"], "не выполнено (основной контроль)": r["failed"].replace("c6_control", "6 контроль") or "—",
             "решение": "принята" if r["accepted"] else "не принята", "решение при контроле C-K6d-sh (% эффекта)": f"{'принята' if r['accepted_literal'] else 'не принята'} ({c(r['ctrl_literal_share_pct'], 0)} %)"}
            for h, r in st.iterrows()]
    out += [md(pd.DataFrame(rows), {"Δ HAR-C против B0, %": lambda v: c(v, 2, True), "контроль C-HARC-sh, % эффекта": lambda v: c(v, 0)}), "",
            "Решение по карточке (разд. 3, ↺): условие 6 считается по основному контролю C-HARC-sh. Контроль листа C-K6d-sh содержит проверяемый блок ln C и в этой "
            "роли воспроизводит эффект по построению; его чтение показано рядом. Ожидание карточки (разд. 6) до счёта: Δ около +1,1 % (h = 5) и около +0,5 % (h = 22), "
            f"DM при h = 22 не проходит. Факт: Δ {c(st.loc[5, 'delta'], 2, True)} % и {c(st.loc[22, 'delta'], 2, True)} %, p1 при h = 22 {c(st.loc[22, 'p1'], 4)} — ожидание по "
            f"h = 22 {'подтвердилось' if st.loc[22, 'p1'] > 0.10 else 'не подтвердилось'}.", "", "## 1. М17 и D1 dev (отдельными столбцами)", ""]
    for h in S.H2:
        t = m17[m17["h"] == h].set_index("series").loc[SER]
        b, k = t.loc["B0"], t.loc["K0"]
        tab = pd.DataFrame({"ряд": [NAME.get(s, s) for s in SER], "М17": t["M17"].to_numpy(), "D1": t["D1"].to_numpy(),
                            "Δ М17 против B0, %": 100 * (1 - t["M17"] / b["M17"]).to_numpy(), "Δ D1 против B0, %": 100 * (1 - t["D1"] / b["D1"]).to_numpy(),
                            "Δ D1 против К0, %": 100 * (1 - t["D1"] / k["D1"]).to_numpy()})
        out += [f"### h = {h}", "", md(tab, {k: (lambda v: c(v, 2, True)) for k in tab.columns if k.startswith("Δ")}), ""]
    out += ["М17 — основная агрегация (среднее по 17 бумагам QLIKE бумаги); D1 — среднее годовых пулов, исходное определение диссертации; решения правила — по D1 (карточка разд. 4).", "",
            "## 2. Условия 1–6 с числами", ""]
    for h, r in st.iterrows():
        out += [f"### h = {h}", "",
                f"1. Размер: Δ = {c(r['delta'], 2, True)} % (≥ 0,5) — {YES(r['c1_size'])}.",
                f"2. Годы: лучше в {r['better_years']} из 5, худший год {c(r['worst_pct'], 2, True)} % (путь {r['path']}; ≥ 3 лет и ≤ +5 %) — {YES(r['c2_years'])}.",
                f"3. Бумаги: лучше у {r['ticker_better']} из 17 (≥ 11) — {YES(r['c3_tickers'])}.",
                f"4. DM (NW, один вариант, без Холма): p1 = {c(r['p1'], 4)} (≤ 0,10) — {YES(r['c4_dm'])}.",
                f"5. Плато: вариант один, неупорядоченный — таблица соседей (разд. 3), условие не применяется.",
                f"6. Контроль C-HARC-sh: Δ = {c(r['ctrl_delta'], 2, True)} % = {c(r['ctrl_share_pct'], 0)} % эффекта (< 50 %) — {YES(r['c6_control'])}; "
                f"буквально C-K6d-sh: Δ = {c(r['ctrl_literal_delta'], 2, True)} % = {c(r['ctrl_literal_share_pct'], 0)} % — {YES('c6_control' not in r['failed_literal'])}.",
                f"Итог: **{'принята' if r['accepted'] else 'не принята'}**" + (f" (не выполнено: {r['failed'].replace('c6_control', '6 контроль')})" if not r["accepted"] else "") + ".", ""]
    nb, yr, tk, rb = (pd.read_csv(D / f"dev_{k}.csv") for k in ("neigh", "years", "tick", "robust"))
    pct = lambda v: c(v, 2, True)
    out += ["## 3. Таблица соседей (условие 5)", "", md(nb.drop(columns=["Qa", "Qb"]), {"delta": pct, "worst_pct": pct, "p1": lambda v: c(v, 4)}), "",
            "Строка «K6x0 → HARC» — вклад именно замены RV на C при том же составе регрессоров; «K6x0 → C-HARC-sh» — контроль относительно простого HAR.", "",
            "## 4. По годам (средний QLIKE; D1 = среднее пяти лет)", ""]
    for h in S.H2:
        out += [f"### h = {h}", "", md(yr[yr["h"] == h].drop(columns="h")), ""]
    out += ["## 5. По бумагам (QLIKE, пул 2017–2021)", ""]
    for h in S.H2:
        t = tk[tk["h"] == h].drop(columns="h").copy()
        t["HARC против B0, %"] = 100 * (1 - t["HARC"] / t["B0"])
        out += [f"### h = {h}", "", md(t, {"HARC против B0, %": pct}), ""]
    out += ["## 6. Устойчивость М17 (`m17.robust`, база B0)", "", md(rb[["h", "series", "median", "min_ticker", "max_ticker", "loto_range", "crisis только 2020", "crisis без 2020", "n_impr", "n_worse", "n_eq"]]), "",
            "## 7. Контроль и данные", "",
            f"- Автокорреляция поправки D = ln C − ln RV со своим значением 22 строки назад (внутри бумаги, dev): d {c(meta['ctrl_autocorr_lag22']['d'], 3)}, w {c(meta['ctrl_autocorr_lag22']['w'], 3)}, "
            f"m {c(meta['ctrl_autocorr_lag22']['m'], 3)} — малая: сдвиг на 22 строки привязку к дате разрушает; при h = 22 контроль всё же воспроизводит "
            f"{c(st.loc[22, 'ctrl_share_pct'], 0)} % эффекта (К6x0 даёт {c(nb[(nb.h == 22) & (nb.base == 'B0') & (nb.alt == 'K6x0')]['delta'].iloc[0], 2, True)} %); причина по данным не установлена, оговорка к решению h = 22.",
            f"- Д4: строк dev-панели с C_d ≤ 0 (RV − J, ln ограничен снизу 1e-10): {meta['n_c_nonpositive_dev_panel_rows']}; подстановок сверх `lg` нет.", "",
            "## 8. Реестр, отступления, не сделано", "",
            f"- Пар (id, h) цикла 3 в `REESTR.csv` (team = T1, cycle = 3): dev {own_pairs()['dev']} (карточка: 4), full {own_pairs()['full']} (≤ 2). N программы здесь не приводится (`reestr.n_program()`).",
            "- ↺ Контроль условия 6 — C-HARC-sh, а не C-K6d-sh (карточка разд. 3); откат: `ctrl_delta` по C-K6d-sh (результат выше, колонка «при контроле C-K6d-sh»).",
            "- Не сделано: h = 1; доли S над HAR-C отдельной ступенью; тесты и независимая проверка (тестировщик круга 2, мутации — `C3_CARD.md` разд. 8); К3 в FINAL (вопрос А1).",
            "- Full считался по карточке (разд. 5) только на принятых h: " + ("см. `C3_FULL.md`." if any(v["accepted"] for v in dec.values()) else "не считался: ступень не принята."), ""]
    return "\n".join(out)


def full_text() -> str:
    m, rb, dm = (pd.read_csv(D / f"full_{k}.csv") for k in ("m17", "robust", "dm"))
    out = ["# C3_FULL — T1-C3, HAR-C, full 2017–2025, шкала О (просмотр, потолок)", "",
           "Статус: **просмотр, не независимое подтверждение; число — потолок** (период 2022–2025 просмотрен; для выбора не использовался). "
           "Считалось только для h, где ступень принята на dev по карточке (разд. 5); ряд `T1-C3-HARC-F_h*`, регистрация до счёта. Сравнение — с `T1-FULL-FINAL` и `T1-FULL-K0`. "
           "Данные 2026 в оценку не входят (окно М17/D1 — 2017–2025).", ""]
    for h in sorted(m["h"].unique()):
        t = m[m["h"] == h].set_index("series").loc[["K0", "FINAL", "HARC-F"]]
        tab = pd.DataFrame({"ряд": t.index, "М17": t["M17"].to_numpy(), "D1": t["D1"].to_numpy(),
                            "Δ М17 против FINAL, %": 100 * (1 - t["M17"] / t.loc["FINAL", "M17"]).to_numpy(), "Δ D1 против FINAL, %": 100 * (1 - t["D1"] / t.loc["FINAL", "D1"]).to_numpy()})
        out += [f"## h = {h}", "", md(tab, {k: (lambda v: c(v, 2, True)) for k in tab.columns if k.startswith("Δ")}), "",
                "DM (NW, односторонний «HAR-C-F лучше базы»):", "", md(dm[dm["h"] == h].drop(columns="h"), {"delta_D1": lambda v: c(v, 2, True)}), "",
                "Устойчивость (`m17.robust`, база FINAL):", "", md(rb[rb["h"] == h].drop(columns="h")), ""]
    out += ["Ориентир листа (`k2_n3.md`): h = 5 — M17 FINAL 0,762, цель 0,740; цель в таблице не использовалась для выбора. Ступень на dev принята только при основном контроле; "
            "при контроле C-K6d-sh листа была бы не принята и full не считался бы (`C3_DEV.md`).", ""]
    return "\n".join(out)


def accepted_hs() -> list:
    dec = json.loads((D / "decision.json").read_text())
    return [h for h in S.H2 if dec[str(h)]["accepted"]]


def check() -> list:
    bad = []
    for name, text in T.build_dev().items():
        bad += [] if (D / name).read_text() == text else [f"{name}: не совпадает с пересборкой из рядов"]
    hs = accepted_hs()
    if hs:
        for name, text in T.build_full(hs).items():
            bad += [] if (D / name).exists() and (D / name).read_text() == text else [f"{name}: не совпадает с пересборкой из рядов"]
    bad += [] if (D / "C3_FULL.md").exists() == bool(hs) else ["C3_FULL.md есть/нет вопреки решению decision.json"]
    for name, fn in (("C3_DEV.md", dev_text), ("C3_FULL.md", full_text)):
        if (D / name).exists():
            bad += [] if (D / name).read_text() == fn() + "\n" else [f"{name}: не совпадает с генератором"]
    return bad


def main(argv: list) -> int:
    if argv not in (["--write"], ["--check"]):
        print("флаги: --write | --check")
        return 2
    if argv == ["--check"]:
        bad = check()
        print("ok" if not bad else "ПРОВАЛ: " + "; ".join(bad))
        return int(bool(bad))
    (D / "C3_DEV.md").write_text(dev_text() + "\n")
    if accepted_hs():
        (D / "C3_FULL.md").write_text(full_text() + "\n")
    print("записано")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
