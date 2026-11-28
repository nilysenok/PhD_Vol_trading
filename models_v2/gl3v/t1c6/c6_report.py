"""Генератор отчёта цикла 6: `--write`, `--check` (пересчёт и сверка; реестр не читает, ничего не пишет).

python3 -W ignore -m models_v2.gl3v.t1c6.c6_report --write | --check"""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.kal import render
from . import c6_calc as C, c6_run, c6_spec as S, c6_tables as TB

DEV_MD = S.DOCS / "C6_DEV.md"
f4, f2 = render._f, (lambda x: render._f(x, 2))


def kal_ref() -> dict:
    """Справочные строки HAR-J h22 из закрытых таблиц KAL: КЛ1 на dev и full (диагностика, не цель; толкование (39))."""
    d, f = (pd.read_csv(S.KAL_DOC / n) for n in ("KAL_DEV.csv", "KAL_FULL.csv"))
    sel = lambda t: t[(t["model"] == "HARJ") & (t["h"] == S.H) & (t["variant"] == "KL1")].iloc[0]
    return {"dev": sel(d), "full": sel(f)}


def _md(T: dict, dec: dict) -> str:  # xtask: длинная — линейная сборка текста отчёта из таблиц
    v, yr, tk, cc, dr = T["dev_variants.csv"], T["dev_years.csv"], T["dev_tick.csv"], T["dev_c.csv"], T["dev_draws.csv"]
    ref, names = kal_ref(), ("R3", "R1", "R2", "CL")
    h = v[v["variant"] != "CL"]
    out = ["# T1 цикл 6, HAR-J h = 22: калибровка уровня по рыночному режиму — dev", "",
           f"Статус: **исследовательский результат, разработка (dev, t⁺ ≤ 31.12.2021, шкала О, М17)**. Карточка `C6_CARD.md` sha {S.card_sha()[:12]}, код sha {S.code_sha()[:12]}, "
           f"seed контролей {C.SEED}, реализаций {C.N_DRAWS}. Числа — из таблиц `dev_*.csv` этого каталога.", "", "## 0. Итог", "",
           f"- Принято вариантов: {len(dec['accepted'])} из {len(h)}; выбран: {dec['selected'] or 'нет'}. "
           + ("Ступень **принята**." if dec["selected"] else "Ступень **не принята**: ни один вариант не прошёл правило карточки (разд. 5), full не считался."),
           f"- Лучший вариант по М17 dev: {h.loc[h['M17'].idxmin(), 'variant']} — {f4(h['M17'].min())} против КЛ0 {f4(h.iloc[0]['M17_KL0'])} "
           f"(разность против КЛ0, % снижения: {f2(h.loc[h['M17'].idxmin(), 'rel_pct'])}).",
           f"- Цель М17 full ≤ {S.GOAL:.3f}: не достигнута — основная версия остаётся КЛ0 (М17 full {f4(ref['full']['M17_KL0'])}, `KAL/KAL_FULL.csv`). "
           "Full цикла не считался (нет принятого варианта).", "",
           "## 1. Варианты и правило", "",
           "Множитель = среднее y/F по закрытым парам (t⁺ ≤ d) той же группы режима, что на дате d; режим — ln среднего MRV за 22 (R3, R1) или 66 (R2) рыночных дат; "
           "R3 — 2 группы, R1 и R2 — терцили; < 60 пар в группе — c = 1. Принят вариант, если (1) правило (24), (2) М17 dev ниже контроля CL (одна общая c), "
           "(3) p по перестановкам контроля CS < 0,10.", "",
           "## 2. Варианты на dev", "",
           "| вариант | групп | М17 dev | М17 КЛ0 | снижение, % | лет лучше из 5 | DM p | правило (24) | лучше CL | p перест. | принят |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    yn = lambda b: "да" if b else "нет"
    out += [f"| {r['variant']} | {r['groups']} | {f4(r['M17'])} | {f4(r['M17_KL0'])} | {f2(r['rel_pct'])} | {r['years_better']} | {f4(r['dm_p1'], 3)} | "
            f"{yn(r['ok24'])} | {yn(r['beats_CL'])} | {f4(r['p_perm'], 3)} | {yn(r['accepted'])} |" for _, r in h.iterrows()]
    cl = v[v["variant"] == "CL"].iloc[0]
    out += ["", f"Контроль CL (одна общая c, без режима): М17 dev {f4(cl['M17'])}, снижение против КЛ0 {f2(cl['rel_pct'])} %, лет лучше {cl['years_better']}, DM p {f4(cl['dm_p1'], 3)}.", "",
            "## 3. Контроль CS: режим сдвинут циклически (20 реализаций на вариант)", "",
            "| вариант | М17 варианта | min | медиана | max | реализаций не хуже варианта | p перест. |", "|---|---|---|---|---|---|---|"]
    out += [f"| {r['variant']} | {f4(r['M17'])} | {f4(r['ctrl_min'])} | {f4(r['ctrl_median'])} | {f4(r['ctrl_max'])} | {int(r['k_le'])} из {len(dr[dr['variant'] == r['variant']])} | {f4(r['p_perm'], 3)} |" for _, r in h.iterrows()]
    out += ["", "## 4. М17 по годам даты прогноза", "", "| год | КЛ0 | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for y in sorted(yr["year"].unique()):
        s = yr[yr["year"] == y].set_index("variant")
        out.append(f"| {y} | {f4(s['M17_KL0'].iloc[0])} | " + " | ".join(f4(s.loc[n, "M17"]) for n in names) + " |")
    out += ["", "## 5. QLIKE по бумагам (dev)", "", "| бумага | КЛ0 | " + " | ".join(names) + " |", "|---|---|" + "---|" * len(names)]
    for t in sorted(tk["ticker"].unique()):
        s = tk[tk["ticker"] == t].set_index("variant")
        out.append(f"| {t} | {f4(s['qlike_KL0'].iloc[0])} | " + " | ".join(f4(s.loc[n, "qlike"]) for n in names) + " |")
    out += ["", "## 6. Средний множитель c по годам (доля строк с c = 1 — в `dev_c.csv`)", "", "| год | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for y in sorted(cc["year"].unique()):
        s = cc[cc["year"] == y].set_index("variant")
        out.append(f"| {y} | " + " | ".join(f4(s.loc[n, "c_mean"], 3) for n in names) + " |")
    d, fu = ref["dev"], ref["full"]
    out += ["", "## 7. Справочно: КЛ1 (диагностика, не цель; толкование (39))", "",
            f"КЛ1 на dev: М17 {f4(d['M17'])} против КЛ0 {f4(d['M17_KL0'])} ({f2(d['rel_pct'])} %), лет лучше {d['years_better']} из 5, DM p {f4(d['dm_p1'], 3)} — правилом (24) не принята. "
            f"На full: М17 {f4(fu['M17'])} против {f4(fu['M17_KL0'])}. В основную модель не переносится и в выбор этого цикла не входит (`KAL/KAL_DEV.csv`, `KAL_FULL.csv`).", "",
            "## 8. Сверки и что не сделано", "",
            f"- Сетка контролей — даты ≤ 31.12.2021, {dec['n_dates_grid']} рыночных дат; реализации CS — те же лаги для всех вариантов; ряды — `data/regen/gl3v/T1/T1c6.<вариант>.dev.h22.parquet`.",
            "- Не сделано: full (нет принятого варианта); независимая проверка; проверка простоты по (42) (цель не достигнута).",
            "- Инцидент: тест отказа `run_full` на имени `CL` зарегистрировал в реестре пару `T1-C6-FCL` (scope full, h = 22) и упал с KeyError до счёта: ряда и результата нет, реестр только дополняется — N программы на 1 больше. "
            "Остаточный дефект: `run_full` принимает имя `CL` из `decision.json`; `build_dev` его выбрать не может (выбор только из R3/R1/R2); правка `c6_run.py` сменила бы `code_sha` зарегистрированных пар, поэтому не вносилась.",
            "- Следующая гипотеза (не считалась, решение за дирижёром, Ж-314 п. 8.3): ограничение суммы коэффициентов HAR на этапе оценки (restricted LS) — процедура, отличная от пост-калибровки циклов 5 и 6 (`T1/C5/C5_DEV.md`, разд. 8).", ""]
    return "\n".join(out)


def write() -> int:
    c6_run._need_registered(list(S.ITEMS), "dev")
    T, _, dec = TB.build_dev()
    DEV_MD.write_text(_md(T, dec), encoding="utf-8")
    print("C6_DEV.md записан")
    return 0


def check() -> int:
    """Пересчёт dev, сверка таблиц, decision.json и C6_DEV.md с файлами."""
    T, alts, dec = TB.build_dev()
    bad = [n for n, df in T.items() if (S.DOCS / n).read_text(encoding="utf-8") != render.csv_text(df)]
    if json.loads(c6_run.DEC.read_text()) != json.loads(json.dumps(dec)):
        bad.append("decision.json")
    if DEV_MD.read_text(encoding="utf-8") != _md(T, dec):
        bad.append("C6_DEV.md")
    for v, df in alts.items():
        p = S.series_path(v, "dev")
        if not p.exists() or not pd.read_parquet(p).equals(df[["date", "ticker", "rv", "tp", "f", "c"]]):
            bad.append(p.name)
    print("OK" if not bad else f"РАСХОЖДЕНИЕ: {bad}")
    return 1 if bad else 0


def main(argv: list) -> int:
    cmds = {"--write": write, "--check": check}
    if len(argv) != 1 or argv[0] not in cmds:
        print("использование: --write | --check", file=sys.stderr)
        return 2
    return cmds[argv[0]]()


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
