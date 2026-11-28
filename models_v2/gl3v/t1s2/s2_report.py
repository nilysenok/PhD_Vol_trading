"""Генератор отчётов листа T1S2 из таблиц каталога (`--write`; `--check` — сверка с файлами, ничего не пишет, живых реестра, FIX и кода не читает; входы — `inputs.json`).
python3 -W ignore -m models_v2.gl3v.t1s2.s2_report --write | --check"""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.kal import render
from . import s2_spec as S, s2_specdoc as SD

f4, f2 = render._f, (lambda x: render._f(x, 2))
YN = lambda b: "да" if b else "нет"  # noqa: E731
OUTS = ("S2_DEV.md", "S2_FULL.md", "S2_SLOZHNOST.csv", "SPEC_REKOM.md")


def load() -> dict:
    rd = lambda n: json.loads((S.DOCS / n).read_text(encoding="utf-8"))  # noqa: E731
    full = S.DOCS / "s2_full_rows.csv"
    return {"dec": rd("decision.json"), "tim": rd("timing.json"), "ref": rd("inputs.json"), "var": pd.read_csv(S.DOCS / "s2_dev_variants.csv"),
            "fr": pd.read_csv(full) if full.exists() else pd.DataFrame(), "fy": pd.read_csv(S.DOCS / "s2_full_years.csv"), "ft": pd.read_csv(S.DOCS / "s2_full_ticks.csv")}


def what(name: str) -> str:
    return S.WHAT[name] if name in S.WHAT else "сочетание: " + "; ".join(S.WHAT[c] for c in SD.comps_of(name))


def kl(x: str) -> str:
    return x.replace("KL", "КЛ")


def slozhnost(T: dict) -> pd.DataFrame:
    """Строки (43), (88): параметры, признаки, компоненты, переобучения, время (1 поток), устойчивость; Парето по (М17 dev, параметры)."""
    rows = []
    for h in S.HS:
        ex, cu, tm = T["ref"][f"h{h}.exact"], T["ref"][f"h{h}.current"], T["tim"]
        rows += [{"h": h, "version": f"{ex['series_id']} + КЛ1", "role": "точная", "m17_dev": ex["m17_dev"], "m17_full": ex["m17_full"], "params_model": 25, "params_calib": 1, "features": 8,
                  "components": 10, "refits": 9, "k": 1, **tm[f"h{h}.exact"]},
                 {"h": h, "version": f"{cu['series_id']} + КЛ1", "role": "текущая простейшая (55)", "m17_dev": cu["m17_dev"], "m17_full": cu["m17_full"],
                  "params_model": S.n_params(S.base_spec(h), "KL1") - 1, "params_calib": 1, "features": 3, "components": 5 if h == 5 else 4, "refits": 9, "k": 1, **tm[f"h{h}.current"]}]
        for s in T["dec"][f"h{h}"]["steps"]:
            fr = T["fr"][(T["fr"]["h"] == h) & (T["fr"]["cand"] == s["cand"])] if len(T["fr"]) else T["fr"]
            c = S.CALIB0.get(s["selected_kl"], 1)
            rows.append({"h": h, "version": f"{s['cand']} + {kl(s['selected_kl'])}", "role": "принят" if s["passed"] else "не принят", "m17_dev": s["m17_simple"],
                         "m17_full": float(fr["m17_full"].iloc[0]) if len(fr) else "не считался", "params_model": s["params"] - c, "params_calib": c, "features": s["slopes"],
                         "components": s["components"], "refits": s["refits"], "k": s["refit_k"], **tm[f"h{h}.{s['cand']}"]})
    df = pd.DataFrame(rows)
    df["params_total"] = df["params_model"] + df["params_calib"]
    df["train_total_ms_2017_2025"] = (df["refits"] * df["fit_ms_panel"]).round(3)
    df["hyperparams"], df["seeds"] = 1 + (df["k"] > 1).astype(int), 1  # выбор КЛ (24) + шаг переобучения у R (карточка, разд. 5)
    df["pareto"] = [YN(not ((d["h"] == r.h) & (d["m17_dev"] <= r.m17_dev) & (d["params_total"] <= r.params_total) & ((d["m17_dev"] < r.m17_dev) | (d["params_total"] < r.params_total))).any())
                    for d in [df] for r in df.itertuples()]
    return df


def dev_md(T: dict) -> str:
    out = ["# T1S2: глубокое упрощение HAR-J h = 1 и h = 5 — dev", "",
           f"Статус: **исследовательский результат, разработка (dev, t⁺ ≤ 31.12.2021, шкала О, М17); окно 2022–2025 просмотрено в прежних циклах (70)**. Карточка `S2_CARD.md` sha {S.card_sha()[:12]}, "
           "B = 2000, seed 2811. Числа — из `decision.json`, `s2_dev_variants.csv`, `timing.json`, `inputs.json`.", "", "## 0. Итог", ""]
    for h in S.HS:
        d = T["dec"][f"h{h}"]["recommended"]
        out.append(f"- h = {h}: " + (f"остаётся текущая простейшая `{d['cand']}` + КЛ1 — ни один кандидат не прошёл (42)." if d["current"] else
                   f"рекомендована **{d['cand']}** ({what(d['cand'])}), {d['params']} параметров против {S.n_params(S.base_spec(h), 'KL1')} у текущей простейшей, переобучений за 2017–2025: {d['refits']}; "
                   f"потеря {f2(d['loss_pct'])} %, граница {f2(d['upper90_pct'])} %."))
    out += ["", "## 1. Кандидаты: решение (42) на dev против точной (FINAL + КЛ1)", "",
            "| h | кандидат | что меняется | КЛ (24) | параметров | М17 dev | М17 dev точной | потеря, % | граница, % | (а) ≤ 0,5 % | (б) ≤ 1,0 % | принят | лет лучше точной из 5 | бумаг лучше из 17 | потеря против текущей, % |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for h in S.HS:
        out += [f"| {h} | {s['cand']} | {what(s['cand'])} | {kl(s['selected_kl'])} | {s['params']} | {f4(s['m17_simple'])} | {f4(s['m17_exact'])} | {f2(s['loss_pct'])} | {f2(s['upper90_pct'])} | "
                f"{YN(s['cond_a'])} | {YN(s['cond_b'])} | {YN(s['passed'])} | {s['years_ok']} | {s['tickers_ok']} | {f2(s['loss_vs_current_pct'])} |" for s in T["dec"][f"h{h}"]["steps"]]
    out += ["", "Цепочка размерности останавливается на первом не прошедшем кандидате (R2 не считается, если R1 не принят); сочетание считается, если принято не менее двух шагов разных размерностей. "
            "Устойчивость — графами рядом, порогов нет (87).", "", "## 2. Выбор калибровки на кандидате (правило (24), собственный ряд, (37))", "",
            "| h | кандидат | КЛ | М17 dev | М17 dev КЛ0 | снижение, % | лет лучше из 5 | DM p | принята по (24) | выбрана |", "|---|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r.h} | {r.cand} | {kl(r.variant)} | {f4(r.M17)} | {f4(r.M17_KL0)} | {f2(r.rel_pct)} | {r.years_better} | {f4(r.dm_p1, 3)} | {YN(r.accepted)} | {YN(r.selected)} |" for r in T["var"].itertuples()]
    return "\n".join(out + _tail(T))


def _vs_current(T: dict) -> list:
    """Оговорка: рекомендованная против текущей простейшей на dev и на full (знаки), из таблиц."""
    out = []
    for h in S.HS:
        d = T["dec"][f"h{h}"]["recommended"]
        if d["current"] or not len(T["fr"]):
            continue
        r, cu = T["fr"][(T["fr"]["h"] == h) & (T["fr"]["cand"] == d["cand"])].iloc[0], T["ref"][f"h{h}.current"]
        full = 100 * (r.m17_full / cu["m17_full"] - 1)
        same = (d["loss_vs_current_pct"] < 0) == (full < 0)
        out.append(f"- h = {h}: рекомендованная {d['cand']} против текущей простейшей {cu['series_id']}: dev {f2(d['loss_vs_current_pct'])} % (< 0 — рекомендованная лучше), full (просмотр) {f4(r.m17_full)} против {f4(cu['m17_full'])} = {f2(full)} %. "
                   + ("Знаки совпадают." if same else "Знаки dev и full разные: преимущество не доказано; выигрыш — только в числе переобучений при тех же параметрах (рекомендация следует правилу карточки, разд. 4)."))
    return out


def _tail(T: dict) -> list:
    sl = slozhnost(T)
    out = ["", "## 3. Сложность (43), (88): граница Парето по (М17 dev, параметры); время — вычисление, не выбор", "",
           "| h | версия | роль | М17 dev | М17 full | параметров (модель + КЛ) | признаков | компонентов | гиперпараметров | переобучений 2017–2025 | обучение шага, мс (одна бумага SBER / панель 17) | прогноз теста, мс (одна / панель) | "
           "обучение за 2017–2025, мс (панель) | Парето |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sl.itertuples():
        mf = f4(r.m17_full) if not isinstance(r.m17_full, str) else r.m17_full
        out.append(f"| {r.h} | {r.version} | {r.role} | {f4(r.m17_dev)} | {mf} | {r.params_model} + {r.params_calib} = {r.params_total} | {r.features} | {r.components} | {r.hyperparams} | {r.refits} | "
                   f"{r.fit_ms_one:.3f} / {r.fit_ms_panel:.3f} | {r.pred_ms_one:.4f} / {r.pred_ms_panel:.4f} | {r.train_total_ms_2017_2025:.2f} | {r.pareto} |")
    out += ["", "Деревья, глубина, листья — не применимо (линейные модели). Время: одно обучение шага 2021 (dev) и прогноз его теста, медиана 15 повторов, 1 поток (`threadpoolctl`); «одна бумага» — SBER "
            "(у моделей с общими параметрами пул на одной бумаге вырожден: в «панели» стоимость настоящая); «за 2017–2025» = число переобучений × обучение на панели. Разница версий со своими свободными членами (17 дамми, `lstsq`) и с общим (`LinearRegression`) — в основном реализация, не число параметров. Время зависит от машины и загрузки — вычисление, а не выбор.", "",
            "## 4. Оговорки", "",
            "- Решение по (б) зависит от seed бутстрапа (2811, объявлен до счёта); запас до порога виден в таблице разд. 1; порогов после просмотра не добавлялось.",
            "- Окно dev 2017–2021 — всего 5 лет: «лет лучше из 5» и «бумаг лучше из 17» — описание устойчивости, не критерий.",
            "- Выбор — на dev; full (`S2_FULL.md`) — оценка принятых, потолок. Независимая проверка не проводилась."] + _vs_current(T) + [""]
    return out


def full_md(T: dict) -> str:
    out = ["# T1S2: глубокое упрощение HAR-J — full принятых кандидатов", "",
           "Статус: **просмотр (потолок), на выбор не влияет (70); в диссертацию без решения владельца не идёт; независимая проверка не проводилась.** Числа — из `s2_full_*.csv`, `inputs.json`.", ""]
    for h in S.HS:
        cu, ex = T["ref"][f"h{h}.current"], T["ref"][f"h{h}.exact"]
        rows = T["fr"][T["fr"]["h"] == h] if len(T["fr"]) else T["fr"]
        out += [f"## h = {h}", "", f"Цель {S.GOALS[h]:.3f}. Точная {ex['series_id']} + КЛ1: М17 full {f4(ex['m17_full'])}; текущая простейшая {cu['series_id']} + КЛ1: {f4(cu['m17_full'])} (из FIX).", ""]
        if not len(rows):
            out += ["Принятых кандидатов нет — full не считался.", ""]
        for r in rows.itertuples():
            ye, te = T["fy"][(T["fy"]["h"] == h) & (T["fy"]["cand"] == r.cand)], T["ft"][(T["ft"]["h"] == h) & (T["ft"]["cand"] == r.cand)]
            out += [f"### {r.cand}: {what(r.cand)}, {kl(r.kl)}", "",
                    f"- М17 full {f4(r.m17_full)} против точной {f4(r.m17_exact_full)}: разность {f2(r.rel_pct)} % (> 0 — кандидат лучше); цель {r.goal:.3f}: **{'достигнута' if r.goal_met else 'не достигнута'}**; "
                    f"односторонний DM p (кандидат лучше) {f4(r.dm_p1, 3)}; строк {int(r.n_rows)}; лет не хуже точной {int(r.years_ok)} из {int(r.n_years)}, бумаг не хуже {int(r.tickers_ok)} из {int(r.n_tickers)}.", "",
                    "| год | М17 кандидата | М17 точной |", "|---|---|---|"] + [f"| {int(y.year)} | {f4(y.m17)} | {f4(y.m17_exact)} |" for y in ye.itertuples()]
            out += ["", "| бумага | QLIKE кандидата | QLIKE точной |", "|---|---|---|"] + [f"| {t.ticker} | {f4(t.qlike)} | {f4(t.qlike_exact)} |" for t in te.itertuples()] + [""]
    return "\n".join(out)


def build() -> dict:
    T = load()
    return {"S2_DEV.md": dev_md(T), "S2_FULL.md": full_md(T), "S2_SLOZHNOST.csv": render.csv_text(slozhnost(T)), "SPEC_REKOM.md": SD.spec_md(T)}


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print("usage: s2_report --write | --check", file=sys.stderr)
        return 2
    if argv[0] == "--write":
        SD.write_refs()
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
