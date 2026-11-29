"""Генератор отчётов листа T1S6 из таблиц каталога (`--write`; `--check` — сверка с файлами, ничего не пишет; живых реестра, FIX и кода расчёта не читает: входы — `inputs.json`,
`decision.json`, csv). python3 -W ignore -m models_v2.gl3v.t1s6.report --write | --check. Неизвестный флаг — отказ без записи."""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.kal import render
from . import spec as S

f4, f2 = render._f, (lambda x: render._f(x, 2))
YN = lambda b: "да" if b else "нет"  # noqa: E731
FORMULA = (r"$$\ln(RV_{i,t+5}+\varepsilon)=\alpha+\kappa\,m_{i,t}+\beta_d\ln RV^d_{i,t}+\beta_w\ln RV^w_{i,t}+\beta_m\ln RV^m_{i,t}+\gamma_0\ln J_{i,t}+u_{i,t},"
           r"\qquad m_{i,t}=\frac{1}{n_{i,t}}\sum_{s\le t}\ln(RV_{i,s}+\varepsilon),\ \varepsilon=10^{-10}.$$")


def load() -> dict:
    rd = lambda n: json.loads((S.DOCS / n).read_text(encoding="utf-8"))  # noqa: E731
    T = {"dec": rd("decision.json")["h5"], "inp": rd("inputs.json"), "var": pd.read_csv(S.DOCS / "s6_dev_variants.csv"), "perm": pd.read_csv(S.DOCS / "s6_dev_perm.csv")}
    if T["dec"]["accepted"]:
        T |= {k: pd.read_csv(S.DOCS / f"s6_full_{k}.csv") for k in ("rows", "years", "ticks")}
    return T


def kl(x: str) -> str:
    return x.replace("KL", "КЛ")


def verdict(s: dict) -> str:
    return "принята" if s["passed"] else "не принята"


def head(T: dict) -> list:
    s, e, c = T["dec"]["step"], T["inp"]["exact_h5"], T["inp"]["cjfe"]
    out = ["# T1S6: HAR-J h = 5, свободный член по геометрическому долгому уровню бумаги (Cjg) — dev", "",
           f"Статус: **исследовательский результат, разработка (dev, t⁺ ≤ 31.12.2021, шкала О, М17); окно 2022–2025 просмотрено в прежних циклах (70)**. Карточка `RAZBOR_9/LIST_HJ5.md` sha {S.card_sha()[:12]}, "
           f"спецификация sha {S.spec_sha()[:12]}, B = 2000, seed 2811. Числа — из `decision.json`, `s6_dev_variants.csv`, `s6_dev_perm.csv`, `inputs.json`.", "", "## 0. Итог", "",
           f"- **Cjg {verdict(s)} по (42)** против точной (`{S.FINAL_ID}` + КЛ1): потеря М17 {f2(s['loss_pct'])} % (порог (а) ≤ 0,5 %: {YN(s['cond_a'])}), граница 90 % {f2(s['upper90_pct'])} % "
           f"(порог (б) ≤ 1,0 %: {YN(s['cond_b'])}). М17 dev {f4(s['m17_simple'])} при точной {f4(s['m17_exact'])}; КЛ по (24) на своём ряде: {kl(s['selected_kl'])}.",
           f"- Справочно против текущей рекомендованной `{S.CJFE_ID}` + КЛ1 (22 параметра, М17 dev {f4(c['m17_simple'])}): потеря {f2(s['cjfe_loss_pct'])} %, граница {f2(s['cjfe_upper90_pct'])} % — только описание.",
           f"- Параметров {s['params']} (рекомендованная Cjfe — {c['params']}), признаков {s['features']} (m, d, w, m-окно RV, ln J_t); скачок сохранён (Ж-317 п. 2, (101)); свободных членов 1; переобучений 2017–2025: {s['refits']}.",
           f"- Цель М17 full {e['goal']:.3f}: " + ("full считается только по принятой (разд. 8)." if T["dec"]["accepted"] else "full не считался (не принята): по (50) остаётся `T1S4.h5.Cjfe` + КЛ1."), ""]
    return out


def spec_md(T: dict) -> list:
    s4, s2, d = T["inp"]["s4_p1"], T["inp"]["s2_p1"], T["dec"]["step"]
    return ["## 1. Формула и чем отличается от отвергнутого", "", FORMULA, "",
            f"МНК (sklearn) по пулу 17 бумаг, общий свободный член α, расширяющееся окно, режим `diss`, переобучение раз в год; m — расширяющееся среднее ln(RV + ε) по дням ≤ t бумаги, строка при < {S.LMIN} дней истории непригодна; "
            f"параметров {S.n_params(S.Spec(), 'KL1')} = 4 наклона + κ + α + КЛ; признаков 5.", "",
            "| что | уровень бумаги | свободный член | наклон по уровню | потеря, % | граница, % |", "|---|---|---|---|---|---|",
            f"| S4 P1 (отвергнута) | нет | общий | нет | {f2(s4['loss_pct'])} | {f2(s4['upper90_pct'])} |",
            f"| S2 P1 (отвергнута, HAR-RV) | среднее RV в уровнях, ln L | общий | да | {f2(s2['loss_pct'])} | {f2(s2['upper90_pct'])} |",
            f"| **Cjg (эта карточка)** | среднее ln RV (геометрическое) | общий | да (κ) | {f2(d['loss_pct'])} | {f2(d['upper90_pct'])} |", "",
            "Отличие: P1 убирает различие уровней бумаг целиком; S2 P1 даёт уровень в **уровнях** RV (ln среднего), а Cjg — **среднее ln RV**. По диагностике карточки (`RAZBOR_9/diag/d2_harj_h5_intercepts.py`, dev) "
            "разность свободных членов Cjfe и P1 по бумаге и году коррелирует со средним ln RV на 0,928 (R² 0,861), с ln L из S2 — на 0,389. Это новая гипотеза, а не повтор отвергнутых (Ж-315 п. 17).", ""]


def tables_md(T: dict) -> list:
    d, s = T["dec"], T["dec"]["step"]
    out = ["## 2. Решение (42) на dev", "", "| версия | параметров | признаков | М17 dev | потеря, % | граница, % | (а) ≤ 0,5 % | (б) ≤ 1,0 % | решение | лет лучше из 5 | бумаг лучше из 17 |", "|---|---|---|---|---|---|---|---|---|---|---|",
           f"| Cjg + {kl(s['selected_kl'])} против точной | {s['params']} | {s['features']} | {f4(s['m17_simple'])} | {f2(s['loss_pct'])} | {f2(s['upper90_pct'])} | {YN(s['cond_a'])} | {YN(s['cond_b'])} | {verdict(s)} | {s['years_ok']} | {s['tickers_ok']} |",
           f"| Cjg + {kl(s['selected_kl'])} против `{S.CJFE_ID}` (справочно) | {s['params']} | {s['features']} | {f4(s['m17_simple'])} | {f2(s['cjfe_loss_pct'])} | {f2(s['cjfe_upper90_pct'])} | {YN(s['cjfe_cond_a'])} | {YN(s['cjfe_cond_b'])} | — | — | — |",
           "", "## 3. Выбор калибровки (правило (24), собственный ряд, (37))", "", "| КЛ | М17 dev | М17 dev КЛ0 | снижение, % | лет лучше из 5 | DM p | принята по (24) | выбрана |", "|---|---|---|---|---|---|---|---|"]
    out += [f"| {kl(r.variant)} | {f4(r.M17)} | {f4(r.M17_KL0)} | {f2(r.rel_pct)} | {r.years_better} | {f4(r.dm_p1, 3)} | {YN(r.accepted)} | {YN(r.selected)} |" for r in T["var"].itertuples()]
    out += ["", "## 4. Годы dev (М17)", "", "| год | Cjg | точная | разность, % |", "|---|---|---|---|"]
    out += [f"| {y['year']} | {f4(y['m17'])} | {f4(y['m17_exact'])} | {f2(100 * (y['m17'] / y['m17_exact'] - 1))} |" for y in d["years"]]
    out += ["", "## 5. Бумаги dev (QLIKE), вклад MTLR", "", f"Вклад MTLR в сумму разностей QLIKE против точной: {f2(s['mtlr_share_pct'])} % (разность MTLR {f4(s['mtlr_diff'])}, сумма {f4(s['sum_diff'])}); у S4 P1 — 145 % (карточка).", "",
            "| бумага | Cjg | точная | разность |", "|---|---|---|---|"]
    out += [f"| {t['ticker']} | {f4(t['qlike'])} | {f4(t['qlike_exact'])} | {f4(t['qlike'] - t['qlike_exact'])} |" for t in d["ticks"]]
    out += ["", "## 6. Наклон по уровню κ̂ по шагам переобучения", "", "| шаг (год) | κ̂ |", "|---|---|"] + [f"| {k['step']} | {f4(k['kappa'])} |" for k in d["kappa"]]
    pm = d["perm"]
    return out + ["", "## 7. Контроль CjgP (описание, решение — только (42))", "",
                  f"Значения m переставляются между бумагами внутри года ({pm['n']} реализаций, seed {S.SEED_PERM}); КЛ выбирается на ряде каждой реализации. Реализаций не хуже Cjg: k = {pm['k']} из {pm['n']}, "
                  f"p = (1 + k)/{pm['n'] + 1} = {f4(pm['p'], 3)}. М17 dev Cjg {f4(pm['m17_cjg'])}; реализации: минимум {f4(pm['m17_min'])}, среднее {f4(pm['m17_mean'])}.", ""]


def dev_md(T: dict) -> str:
    out = head(T) + spec_md(T) + tables_md(T)
    return "\n".join(out + ["## 8. Оговорки", "",
                            "- Решение по (б) зависит от seed бутстрапа (2811, объявлен до счёта); порогов после просмотра не добавлялось. «Лет лучше», «бумаг лучше», вклад MTLR и CjgP — описание устойчивости, не критерий (87).",
                            "- Определение уровня единственное (карточка, разд. 7): окно, LMIN и ε не подбирались. Независимая проверка не проводилась.", ""])


def full_md(T: dict) -> str:
    r = T["rows"].iloc[0]
    out = ["# T1S6: Cjg — full принятой", "", "Статус: **просмотр (потолок), на выбор не влияет (70); в диссертацию без решения владельца не идёт; независимая проверка не проводилась.** Числа — из `s6_full_*.csv`.", "",
           "| версия | КЛ | М17 full | точная | разность, % (> 0 — Cjg лучше) | цель | достигнута | DM p (одност.) | лет не хуже | бумаг не хуже |", "|---|---|---|---|---|---|---|---|---|---|",
           f"| Cjg | {kl(r['kl'])} | {f4(r['m17_full'])} | {f4(r['m17_exact_full'])} | {f2(r['rel_pct'])} | {r['goal']:.3f} | {YN(r['goal_met'])} | {f4(r['dm_p1'], 3)} | {int(r['years_ok'])} из {int(r['n_years'])} | {int(r['tickers_ok'])} из {int(r['n_tickers'])} |",
           "", "### По годам (М17)", "", "| год | Cjg | точная |", "|---|---|---|"]
    out += [f"| {y.year} | {f4(y.m17)} | {f4(y.m17_exact)} |" for y in T["years"].itertuples()]
    out += ["", "### По бумагам (QLIKE)", "", "| бумага | Cjg | точная |", "|---|---|---|"]
    return "\n".join(out + [f"| {t.ticker} | {f4(t.qlike)} | {f4(t.qlike_exact)} |" for t in T["ticks"].itertuples()] + [""])


def build() -> dict:
    T = load()
    return {"S6_DEV.md": dev_md(T)} | ({"S6_FULL.md": full_md(T)} if T["dec"]["accepted"] else {})


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print("usage: report --write | --check", file=sys.stderr)
        return 2
    T = build()
    if argv[0] == "--write":
        for n, t in T.items():
            (S.DOCS / n).write_text(t, encoding="utf-8")
        print("записано:", *T)
        return 0
    bad = [n for n, t in T.items() if not (S.DOCS / n).exists() or (S.DOCS / n).read_text(encoding="utf-8") != t]
    print("OK: отчёты совпадают с пересчётом" if not bad else f"ОТКАЗ: расходятся {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
