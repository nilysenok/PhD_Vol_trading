"""Р5-T4C5R: отчёт `C5_DEV.md` (счёт dev цикла 5, шкала О), таблицы `C5_R1.csv`, `C5_LAMBDA.csv`, `C5_2X2_DEV.csv`; отчёт full `C5_FULL.md` — `rep_full.py`. Только чтение единиц `T4C5H<h>.unit_h<h>_O.pkl`.

  python3 -W ignore -m models_v2.gl3v.t4c5.rep --write   пишет (только новые файлы; иное содержимое — отказ)
  python3 -W ignore -m models_v2.gl3v.t4c5.rep --check   пересобирает и сверяет с файлами, ничего не пишет
  python3 -W ignore -m models_v2.gl3v.t4c5.rep --check dev|full   только свою часть

Любой другой аргумент — отказ. N программы — на день регистрации (последняя пара `T4C5*` реестра), не из живого реестра (классы № 178/215): проверка не зависит от последующих записей.
Числа — исследовательские (шкала О); окно 2022–2025 просмотрено (70), честной половины на dev нет; SBER и панель — потолок.
"""
from __future__ import annotations

import sys

import pandas as pd

from models_v2.gl3v.t4c2 import chan
from models_v2.gl3v.t4c5 import ladder as LD, rep_full, rep_tab as T

DOC = chan.ROOT / "docs/otchety/gl3v/T4/C5"
GOAL = {1: 0.300, 5: 0.600, 22: 0.700}
NAME = {1: "D1 над L (HAR-J/XGBoost/LightGBM, цикл 4: `T4C4K.F`)", 5: "HAR-C + КЛ1 (`T1-C3B-HARC-F`)", 22: "LightGBM `T3c3.F3` (КЛ0)"}


def md_ctl(u: dict) -> str:
    out = []
    for r in u["rows"]:
        if r["role"] == "cand":
            c = "; ".join(f"{k}: М17 {v['m17']:.4f}, p {v['p']:.3f}, {'лучше' if v['ok'] else 'не лучше'}" for k, v in r["ctl"].items())
            out.append(f"- {r['name']}: к базе слота {100 * r['adv']:+.2f} %, p DM {r['p_dm']:.3f}; контроли — {c}" + (f"; контроль совпал со ступенью {r['ctl_identical']}" if r["ctl_identical"] else ""))
    return "\n".join(out)


def verdict(u: dict) -> str:
    h, sc = u["h"], u["scores"]
    got = [r["name"] for r in u["rows"] if r["accepted"]]
    lam = {s: u["lam"][s] for s in ("B0", "F")}
    steps = f"принята цепочка {'+'.join(got)}" if got else "ни одна ступень не принята (все — не прошли R1 или контроль)"
    layer = "слой Λ выбран: " + ", ".join(f"{k}: {v}" for k, v in lam.items() if v) if any(lam.values()) else "слой Λ не выбран (Λ0): ни один не прошёл правило (24) вместе с контролем"
    res = "F ≡ B0 = D1 над L (принята в C2 цикла 2, не пересматривалась)" if h == 1 else "F ≡ B0 (резерв по (47))"
    end = f"{res}, М17 dev {sc['F']['m17']:.4f}" if not got else f"F М17 dev {sc['F']['m17']:.4f} против B0 {sc['B0']['m17']:.4f}"
    return f"**Итог.** {steps}; {layer}; {end}; ориентир цели {GOAL[h]:.3f} — решение только по full."


def md_h(h: int, u: dict, n: int) -> list:  # xtask: длинная — линейная сборка текста отчёта из таблиц
    g = T.grid_2x2(u["scores"], u["lam"])
    cand = T.ladder_table(h, u)
    ct = g.attrs["contrib"]
    abl = "нет принятых ступеней — абляций и к2 нет" if not u["chain"] else f"к2 p = {u['c2']['p']:.3f}; " + "; ".join(f"без {a['dropped']} {a['delta_pct']:+.2f} %" for a in u["abl"])
    return [f"## h = {h}", "", verdict(u), f"N программы на день регистрации: {n}. Кадр: {u['n_rows']} строк, даты и t⁺ ≤ 2021-12-31.", "",
            f"### {h}.1 База B0 = {NAME[h]}; треки geo и s42 у B0 — один ряд (одно зерно), условие (д) считается на нём же",
            f"М17 dev: B0 {u['scores']['B0']['m17']:.4f}; каналы H {u['scores']['H']['m17']:.4f}, X {u['scores']['X']['m17']:.4f}, L {u['scores']['L']['m17']:.4f}; к1 (C1k) {u['scores']['C1k']['m17']:.4f}.", "",
            f"### {h}.2 Правило R1 по М17 dev (p = 0,10): adv — преимущество к базе слота (доля); (а) ≥ 0,5 %, (б) ≥ 3 лет и худший год ≤ 5 %, (в) ≥ 10 бумаг, (г) p DM < 0,10, (д) зерно 42, f_ctl — лучше контролей",
            T.md(cand, 4), "", md_ctl(u), "",
            f"### {h}.3 Слой уровня Λ по правилу (24) (rel_pct ≥ 0,5 %, ≥ 3 лет, DM p < 0,10) и контроль Λ2s (для Λ2c — обязательно лучше); отдельно на B0 и на F",
            T.md(T.lam_table(h, u), 4), "", f"### {h}.4 Таблица 2×2 «B0 / Λ(B0) / F / Λ(F)», М17 dev", T.md(g, 4), "",
            "Вклады: " + "; ".join(f"{k} {v:+.2f} %" for k, v in ct.items()) + ".", "",
            f"### {h}.5 Контроли и абляции", f"к1 (C1k): М17 dev {u['scores']['C1k']['m17']:.4f}; {abl}.", "",
            f"### {h}.6 Мощность до счёта (карточки, разд. 3–4)", "; ".join(f"{k}: {v}" for k, v in u["power"].items()) + ".", ""]


def outputs() -> dict:
    us = {h: T.dev_unit(h) for h in LD.HS}
    n = T.n_registered()
    body = ["# Гибрид (команда 4), цикл 5, h = 1, 5, 22: счёт dev на шкале О (лестница от простого, слой уровня отдельно)", "",
            "Статус: **исследовательский результат**; dev 2017–2021, правило R1 и порог p = 0,10 прежние (Ж-315, (70)); карточки `C5_CARD_h{1,5,22}.md` (разд. 11 — правка кодера до счёта), "
            f"пары зарегистрированы до счёта ({len(LD.all_registered())}); N программы на день регистрации: {n}. K1, K1p (ждут ответа владельца, (79)) и K2 (Г0.3: 119 < 300 строк) не регистрировались и не считались. "
            "Выбор и счёт на одном dev, честной половины нет (окно 2022–2025 просмотрено, (70)); все числа SBER — потолок. "
            "Хэши единиц: " + ", ".join(f"h{h} {T.sha_of(h)}" for h in LD.HS) + ".", ""]
    for h in LD.HS:
        body += md_h(h, us[h], n)
    cat = lambda f: pd.concat([f(h, us[h]).assign(h=h) for h in LD.HS])  # noqa: E731
    g = pd.concat([T.grid_2x2(us[h]["scores"], us[h]["lam"]).assign(h=h) for h in LD.HS])
    return {"C5_DEV.md": "\n".join(body) + "\n", "C5_R1.csv": cat(T.ladder_table).to_csv(index=False), "C5_LAMBDA.csv": pd.concat([T.lam_table(h, us[h]) for h in LD.HS]).to_csv(index=False),
            "C5_2X2_DEV.csv": g.to_csv(index=False)}


def sync(out: dict, check: bool) -> list:
    bad = []
    for name, s in out.items():
        p = DOC / name
        old = p.read_text(encoding="utf-8") if p.exists() else None
        if check:
            if old != s:
                bad.append(name)
        elif old is None:
            p.write_text(s, encoding="utf-8")
        elif old != s:
            bad.append(name)
    return bad


def main(argv: list) -> None:
    flags = [a for a in argv if a.startswith("-")]
    rest = [a for a in argv if not a.startswith("-")]
    if len(flags) != 1 or flags[0] not in ("--write", "--check") or len(rest) > 1 or (rest and rest[0] not in ("dev", "full")):
        raise SystemExit(__doc__)
    part = rest[0] if rest else None
    out = {}
    if part in (None, "dev"):
        out.update(outputs())
    if part in (None, "full"):
        if flags[0] == "--write":
            for h in LD.HS:
                rep_full.snapshot(h, T.dev_unit(h))
        out.update(rep_full.outputs())
    bad = sync(out, flags[0] == "--check")
    if bad:
        raise SystemExit(f"расхождение с файлами: {bad}")
    print("ok", "(только проверка)" if flags[0] == "--check" else "(записано)")


if __name__ == "__main__":
    main(sys.argv[1:])
