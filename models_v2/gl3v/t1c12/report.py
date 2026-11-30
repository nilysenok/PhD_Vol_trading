"""T1 цикл 12: отчёты C12_DEV.md и C12_FULL.md из таблиц снимка и `decision.json` (генератор: числа — только из файлов; живой реестр не читается, N — по снимку `dev_reg.csv`, класс № 178/215).
sha кода — из записи расчёта (`decision.json`), а не живого кода (№ 230 а).

python3 -W ignore -m models_v2.gl3v.t1c12.report --write | --check   (--check только читает; неизвестный флаг — rc 2 без записи)"""
from __future__ import annotations

import json
import sys

import pandas as pd

from . import spec as S


def f(x, n: int = 4) -> str:
    return f"{float(x):.{n}f}"


def tab(head: list, rows: list) -> list:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(S.DOCS / name)


def dev_text() -> list:
    dec = json.loads(S.DEC.read_text(encoding="utf-8"))
    v, ret, reg, yrs, kl = _csv("dev_variants.csv"), _csv("dev_return.csv"), _csv("dev_reg.csv"), _csv("dev_years.csv"), _csv("dev_kl.csv")
    sb = dec["step_b"]
    out = ["# C12_DEV — HAR-J h22: собственный прогноз HAR-J h5 внутри модели (A1, A2), dev 2017–2021", "",
           f"Статус: разработка 2018–2021 (строгое окно t⁺ ≤ 31.12.2021), исследовательский результат (потолок); окно 2022–2025 по HAR-J просмотрено в циклах 3–11 (70). Карточка `T1/C12/CARD.md` (sha `{dec['card_sha'][:12]}`), "
           f"регистрация до счёта; пар реестра `T1-C12-*` (по снимку `dev_reg.csv`): {len(reg)}. sha кода расчёта `{dec['code_sha'][:12]}`. База — J1b (КЛ0), М17 dev {f(dec['m17_base'])}; цель h22 {S.GOAL:.3f}. "
           f"Вложение: J1b движка = сохранённый ряд, A1 при ln ŷ5 ≡ 0 = J1b (максимум |Δ ln F| {dec['nest']['J1b_vs_saved']:.1e} и {dec['nest']['A1_g0_vs_J1b']:.1e}).", ""]
    rows = []
    for _, r in v[v["variant"].isin(S.VARIANTS)].iterrows():
        rows.append([r["variant"], r["selected_kl"], f(r["M17"]), f(r["M17_KL0"]), f"{r['rel_pct']:+.3f}", int(r["years_better"]), f(r["dm_p1"]), f(r["M17_CL"]), f(r["M17_CM"]), f(r["p_perm"]),
                     "да" if r["ok24"] else "нет", "да" if r["beats_CL"] else "нет", "да" if r["beats_CM"] else "нет", "да" if r["perm_ok"] else "нет", "принят" if r["accepted"] else "нет"])
    out += ["Решение по вариантам (правило карточки, разд. 4; М17 — с выбранной КЛ; «против J1b» — снижение М17 dev, %):", ""]
    out += tab(["вариант", "КЛ", "М17 dev", "М17 J1b", "снижение против J1b, %", "лет лучше из 5", "DM p1", "М17 CL", "М17 CM", "p по перестановкам CU", "(24)", "лучше CL", "лучше CM", "CU p < 0,10", "решение"], rows) + [""]
    out += [f"Выбран: **{dec['selected'] or 'никто'}**; принятые: {dec['accepted'] or 'нет'}. Порог не двигается; «почти прошёл» не принимается.", ""]
    out += ["Контроли (в решение входят как условия (2)–(4)): CL — J1b × c (КЛ3); CM — механизм разрушен, сдвиг уровня сохранён; CU — 20 циклических сдвигов δ внутри бумаги (интервал М17 по реализациям в `dev_draws.csv`).", ""]
    out += ["М17 dev по годам (выбранная КЛ; база — J1b):", ""]
    ys = yrs[yrs["variant"].isin(S.VARIANTS)]
    base_by_year = dict(zip(ys[ys["variant"] == S.VARIANTS[0]]["year"], ys[ys["variant"] == S.VARIANTS[0]]["M17_B0"]))
    out += tab(["год", "J1b"] + list(S.VARIANTS), [[y, f(base_by_year[y])] + [f(ys[(ys["variant"] == n) & (ys["year"] == y)]["M17"].iloc[0]) for n in S.VARIANTS] for y in sorted(base_by_year)]) + [""]
    out += ["Калибровка по (24)/(37) на собственном ряде варианта (снижение против КЛ0, %; лет лучше из 5):", ""]
    out += tab(["вариант", "КЛ", "М17 dev", "снижение, %", "лет лучше", "DM p1"], [[r["cand"], r["variant"], f(r["M17"]), f"{r['rel_pct']:+.3f}", int(r["years_better"]), f(r["dm_p1"])] for _, r in kl.iterrows()]) + [""]
    out += ["Коэффициент возврата к уровню (наклон (ln F − ln RV^y) на (ln RV^m − ln RV^y) внутри бумаги; dev, `ret0.py`):", ""]
    out += tab(["ряд", "коэффициент", "разрыв с фактом"], [[r["series"], f(r["return_coef"], 3), f"{r['gap_to_fact']:+.3f}"] for _, r in ret.iterrows()]) + [""]
    out += [f"Ступень (б), ограничение суммы персистентности: правило карточки — считается, только если коэффициент возврата J1b ниже факта больше чем на {sb['threshold']}. Факт {sb['fact']:.4f}, J1b {sb['coef_J1b']:.4f}, "
            f"разрыв {sb['gap']:+.4f}: **{'считается' if sb['runs'] else 'не считается (правило карточки, не ABANDON)'}**.", ""]
    out += ["Наклоны моделей по шагам — `dev_coef.csv` (столбец b4 у A1 — коэффициент ln ŷ5; у A2 b0 — коэффициент ln ŷ5, т. е. скорость возврата h5 → h22).", ""]
    out += ["↺ h5 строится внутри шага по закрытым парам шага (готовые ряды h5 не покрывают начало обучения h22; карточка, разд. 2 и 8 п. 1). "
            "↺ «Итерированная форма» заменена редуцированной A2 (карточка, разд. 8 п. 4). ↺ Ступени независимы; поправка на множественность не заложена: принятых нет, контроли и N — рядом.", ""]
    return out


def full_text() -> list:
    dec = json.loads(S.DEC.read_text(encoding="utf-8"))
    out = ["# C12_FULL — HAR-J h22, цикл C12, full 2017–2025", "", f"Статус: исследовательский результат (потолок); М17 full считается только у принятого на dev варианта (70). Цель h22 {S.GOAL:.3f}.", ""]
    if not dec["selected"]:
        return out + ["Принятых вариантов нет (ни A1, ни A2 не прошли правило карточки на dev): full не считался, строки `T1-C12-F*` в реестр не вносились.", ""]
    r = _csv("full_row.csv").iloc[0]
    return out + tab(["вариант", "КЛ", "М17 full", "М17 full базы J1b", "изменение, %", "цель", "цель достигнута", "DM p1"], [[r["cand"], r["kl"], f(r["m17_full"]), f(r["m17_base_full"]), f"{r['rel_pct']:+.2f}", f(r["goal"], 3), "да" if r["goal_met"] else "нет", f(r["dm_p1"])]]) + [""]


def outputs() -> dict:
    out = {}
    if S.DEC.exists():
        out[S.DOCS / "C12_DEV.md"] = "\n".join(dev_text()) + "\n"
        out[S.DOCS / "C12_FULL.md"] = "\n".join(full_text()) + "\n"
    return out


def main(argv: list) -> int:
    if argv not in (["--write"], ["--check"]):
        print("флаги: --write | --check")
        return 2
    out = outputs()
    if argv == ["--write"]:
        for p, t in out.items():
            p.write_text(t, encoding="utf-8")
        return 0
    ok = bool(out) and all(p.exists() and p.read_text(encoding="utf-8") == t for p, t in out.items())
    print("OK" if ok else "РАСХОЖДЕНИЕ отчёта C12 с таблицами")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
