"""Генератор отчётов листа T1S: `S_DEV.md`, `S_FULL.md`, `S_SLOZHNOST.csv` из таблиц (`--write`; `--check` — сверка с файлами, ничего не пишет, реестр не читает).
python3 -W ignore -m models_v2.gl3v.t1s.s_report --write | --check"""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.kal import render
from . import s_spec as S

f4, f2 = render._f, (lambda x: render._f(x, 2))
YN = lambda b: "да" if b else "нет"  # noqa: E731
WHAT = {"S1": "общие коэффициенты (один свободный член вместо 17)", "S2": "одна общая калибровка (без КЛ4)", "S3": "без недельного члена",
        "S4": "один месячный член"}
NIFIX = S.ROOT / "docs/otchety/gl3v/STAT/NI_FIX.csv"


def _load() -> tuple:
    dec = json.loads((S.DOCS / "decision.json").read_text(encoding="utf-8"))
    tim = json.loads((S.DOCS / "timing.json").read_text(encoding="utf-8"))
    ni = pd.read_csv(NIFIX)
    return dec, tim, pd.read_csv(S.DOCS / "s_dev_variants.csv"), ni


def _ref(ni: pd.DataFrame, h: int) -> dict:
    """Эталоны из закрытого `NI_FIX.csv`: точная FINAL + КЛ1 и текущая простая K6x0 + КЛ1 на dev."""
    r = ni[(ni["h"] == h) & (ni["exact_id"] == S.EXACT[0]) & (ni["simple_id"] == S.S0[h])].iloc[0]
    return {"m17_exact": float(r["m17_exact"]), "m17_s0": float(r["m17_simple"]), "loss_s0": float(r["loss_pct"]), "upper_s0": float(r["upper90_pct"])}


def slozhnost(dec: dict, tim: dict, ni: pd.DataFrame) -> pd.DataFrame:
    """Строки (43): параметры модели + калибровки, признаки, гиперпараметры, зёрна, время; Парето по (М17 dev, параметры)."""
    rows = []
    for h in S.HS:
        ref = _ref(ni, h)
        rows += [{"h": h, "version": f"{S.EXACT[0]} + КЛ1", "role": "точная", "m17_dev": ref["m17_exact"], "params_model": 25, "params_calib": 1, "features": 8, "time_s": "не измерено"},
                 {"h": h, "version": f"{S.S0[h]} + КЛ1", "role": "S0 (текущая простая)", "m17_dev": ref["m17_s0"], "params_model": 20, "params_calib": 1, "features": 3,
                  "time_s": "не измерено"}]
        for s in dec[f"h{h}"]["steps"]:
            if "status" in s:
                continue
            kl = s["selected_kl"]
            rows.append({"h": h, "version": f"{s['cand']} + {kl.replace('KL', 'КЛ')}", "role": "принята" if s["passed"] else "не принята", "m17_dev": s["m17_simple"],
                         "params_model": s["params"] - S.CALIB_PARAMS.get(kl, 1), "params_calib": S.CALIB_PARAMS.get(kl, 1), "features": s["slopes"],
                         "time_s": tim.get(f"{s['cand']}.h{h}", "не измерено")})
    df = pd.DataFrame(rows)
    df["params_total"] = df["params_model"] + df["params_calib"]
    df["trees_depth_leaves"] = "не применимо"
    df["hyperparams"], df["seeds"] = 1, 1
    df["pareto"] = [YN(not ((d["h"] == r.h) & (d["m17_dev"] <= r.m17_dev) & (d["params_total"] <= r.params_total) & ((d["m17_dev"] < r.m17_dev) | (d["params_total"] < r.params_total))).any())
                    for d in [df] for r in df.itertuples()]
    return df


def _dev_md(dec: dict, tim: dict, v: pd.DataFrame, ni: pd.DataFrame) -> str:  # xtask: длинная — линейная сборка текста отчёта из таблиц
    out = ["# T1S: проверка простоты HAR-J h = 1 и h = 5 — dev", "",
           f"Статус: **исследовательский результат, разработка (dev, t⁺ ≤ 31.12.2021, шкала О, М17)**. Карточка `S_CARD.md` sha {S.card_sha()[:12]}, код sha {S.code_sha()[:12]}, "
           f"B = {S.B_NI}, seed {S.SEED_NI}. Числа — из `decision.json`, `s_dev_variants.csv`, `timing.json` этого каталога.", "", "## 0. Итог", ""]
    for h in S.HS:
        d, ref = dec[f"h{h}"], _ref(ni, h)
        last = next((s for s in d["steps"] if s.get("cand") == d["simplest"]), None)
        if last:
            out.append(f"- h = {h}: простейшая прошедшая версия — **{d['simplest']}** ({WHAT[d['simplest']]}), калибровка {last['selected_kl'].replace('KL', 'КЛ')}, {last['params']} параметров "
                       f"(против 26 у точной и 21 у S0); М17 dev {f4(last['m17_simple'])} против точной {f4(last['m17_exact'])} (потеря {f2(last['loss_pct'])} %, верхняя граница {f2(last['upper90_pct'])} %). "
                       f"Первая не прошедшая: {d['stopped_at'] or 'нет (лестница пройдена)'}.")
        else:
            bad = next(s for s in d["steps"] if s.get("passed") is False)
            out.append(f"- h = {h}: простейшая версия остаётся **S0** (`{S.S0[h]}` + КЛ1, 21 параметр, М17 dev {f4(ref['m17_s0'])}); первая ступень S1 не прошла: потеря {f2(bad['loss_pct'])} % "
                       f"(порог 0,5 %), верхняя граница {f2(bad['upper90_pct'])} % (порог 1,0 %).")
    out += ["", "## 1. Лестница: решение (42) на dev против точной (FINAL + КЛ1)", "",
            "| h | ступень | что убрано | КЛ (24) | параметров | М17 dev | М17 dev точной | потеря, % | верхняя граница, % | (а) ≤ 0,5 % | (б) ≤ 1,0 % | принята | потеря против предыдущей, % |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for h in S.HS:
        for s in dec[f"h{h}"]["steps"]:
            if "status" in s:
                out.append(f"| {h} | {s['cand']} | {WHAT[s['cand']]} | — | — | — | — | — | — | — | — | — | {s['status']} |")
                continue
            out.append(f"| {h} | {s['cand']} | {WHAT[s['cand']]} | {s['selected_kl'].replace('KL', 'КЛ')} | {s['params']} | {f4(s['m17_simple'])} | {f4(s['m17_exact'])} | {f2(s['loss_pct'])} | "
                       f"{f2(s['upper90_pct'])} | {YN(s['cond_a'])} | {YN(s['cond_b'])} | {YN(s['passed'])} | {f2(s['loss_vs_prev_pct'])} |")
    out += ["", "Справочно: текущая простая S0 против точной (`STAT/NI_FIX.csv`, закрыта): "
            + "; ".join(f"h = {h}: потеря {f2(_ref(ni, h)['loss_s0'])} %, граница {f2(_ref(ni, h)['upper_s0'])} %" for h in S.HS) + ". Остановка лестницы — на первой не прошедшей; ступени ниже не считались и не регистрировались.", "",
            "## 2. Выбор калибровки на ступени (правило (24), собственный ряд ступени)", "",
            "| h | ступень | КЛ | М17 dev | М17 dev КЛ0 | снижение, % | лет лучше из 5 | DM p | принята по (24) | выбрана |", "|---|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r.h} | {r.cand} | {r.variant.replace('KL', 'КЛ')} | {f4(r.M17)} | {f4(r.M17_KL0)} | {f2(r.rel_pct)} | {r.years_better} | {f4(r.dm_p1, 3)} | {YN(r.accepted)} | {YN(r.selected)} |"
            for r in v.itertuples()]
    sl = slozhnost(dec, tim, ni)
    out += ["", "## 3. Сложность (43) и граница Парето по (М17 dev, параметры)", "",
            "| h | версия | роль | М17 dev | параметров (модель + КЛ) | признаков | гиперпараметров | зёрен | время расчёта шагов, с | Парето |", "|---|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r.h} | {r.version} | {r.role} | {f4(r.m17_dev)} | {r.params_model} + {r.params_calib} = {r.params_total} | {r.features} | {r.hyperparams} | {r.seeds} | {r.time_s} | {r.pareto} |"
            for r in sl.itertuples()]
    out += ["", "Деревья, глубина, листья — не применимо (линейные модели). Время — wall-time `base_forecast` всех бумаг и годов dev на горизонт (журнал запусков `ZAPUSKI.csv`, задача T1S-dev); "
            "у точной и S0 — «не измерено» (нет записи времени), на одну бумагу — деление на 17 приблизительно.", "",
            "## 4. Оговорки", "",
            "- Решение по (б) зависит от seed бутстрапа (2811, как в `NI_FIX.csv`, объявлен до счёта); граница и seed не подбирались; запас до порога указан в таблице разд. 1.",
            "- Калибровка выбирается на собственном ряде ступени (толкование (37)); потикерная КЛ4 стоит 17 параметров и в подсчёт сложности входит.",
            "- Цель на full проверяется отдельно (`S_FULL.md`); число full — просмотр (потолок). Независимая проверка не проводилась.", ""]
    return "\n".join(out)


def _full_md(dec: dict) -> str:  # xtask: длинная — линейная сборка текста отчёта из таблиц
    out = ["# T1S: проверка простоты HAR-J — full простейшей прошедшей ступени", "",
           "Статус: **просмотр (потолок), в диссертацию без решения владельца не идёт; независимая проверка не проводилась.** Числа — из `s_full_*.csv`.", ""]
    f = S.DOCS / "s_full_rows.csv"
    if not f.exists():
        return "\n".join(out + ["Full не считался: ни на одном горизонте простейшая версия не отличается от текущей S0.", ""])
    rows, yr, tk = pd.read_csv(f), pd.read_csv(S.DOCS / "s_full_years.csv"), pd.read_csv(S.DOCS / "s_full_ticks.csv")
    for h in S.HS:
        d = dec[f"h{h}"]
        if h not in set(rows["h"]):
            out += [f"## h = {h}", "", f"Full не считался: простейшая версия — текущая S0 (`{S.S0[h]}` + КЛ1; ряд full уже есть, цель {S.GOALS[h]:.3f} — по `FIX_h{h}.json`).", ""]
            continue
        r = rows[rows["h"] == h].iloc[0]
        better = int((tk[tk["h"] == h]["qlike"] < tk[tk["h"] == h]["qlike_exact"]).sum())
        out += [f"## h = {h}: {r['cand']} ({WHAT[r['cand']]}), калибровка {r['kl'].replace('KL', 'КЛ')}", "",
                f"- М17 full {f4(r['m17_full'])} против точной (FINAL + КЛ1) {f4(r['m17_exact_full'])}: разность {f2(r['rel_pct'])} % (> 0 — простая лучше); цель {r['goal']:.3f}: "
                f"**{'достигнута' if r['goal_met'] else 'не достигнута'}**; односторонний DM p (простая лучше) {f4(r['dm_p1'], 3)}; строк {int(r['n_rows'])}.",
                f"- Бумаг, где простая не хуже точной: {better} из {len(tk[tk['h'] == h])}.", "",
                "| год | М17 простой | М17 точной |", "|---|---|---|"]
        out += [f"| {int(y.year)} | {f4(y.m17)} | {f4(y.m17_exact)} |" for y in yr[yr["h"] == h].itertuples()]
        out += ["", "| бумага | QLIKE простой | QLIKE точной |", "|---|---|---|"]
        out += [f"| {t.ticker} | {f4(t.qlike)} | {f4(t.qlike_exact)} |" for t in tk[tk["h"] == h].itertuples()] + [""]
    return "\n".join(out)


def build() -> dict:
    dec, tim, v, ni = _load()
    sl = slozhnost(dec, tim, ni)
    return {"S_DEV.md": _dev_md(dec, tim, v, ni), "S_FULL.md": _full_md(dec), "S_SLOZHNOST.csv": render.csv_text(sl)}


def main(argv: list) -> int:
    if len(argv) != 1 or argv[0] not in ("--write", "--check"):
        print("usage: s_report --write | --check", file=sys.stderr)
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
