"""Р5-T4C6R: отчёт `C6_DEV.md` (счёт dev цикла 6, шкала О), таблицы `C6_R1.csv`, `C6_2X2_DEV.csv`; full — `rep_full.py` (`C6_FULL*`), сравнение (98) — `rep_cmp.py` (`C6_CMP*`). Только чтение единиц `T4C6H<h>.unit_h<h>_O.pkl`.

  python3 -W ignore -m models_v2.gl3v.t4c6.rep --write [dev|full|cmp]   пишет (только новые файлы; иное содержимое — отказ)
  python3 -W ignore -m models_v2.gl3v.t4c6.rep --check [dev|full|cmp]   пересобирает и сверяет с файлами, ничего не пишет

Любой другой аргумент — отказ. N программы — на день регистрации (последняя пара `T4C6*` реестра), не из живого реестра (классы № 178/215): проверка не зависит от последующих записей.
Числа — исследовательские (шкала О); окно 2022–2025 просмотрено (70), честной половины на dev нет; SBER и панель — потолок. Последний шаг — `cmp` (по FIX на момент записи).
"""
from __future__ import annotations

import sys

import pandas as pd

from models_v2.gl3v.t4c2 import chan
from models_v2.gl3v.t4c6 import ladder as LD, rep_tab as T

DOC = chan.ROOT / "docs/otchety/gl3v/T4/C6"
GOAL = {1: 0.300, 5: 0.600, 22: 0.700}
NAME = {1: "D1 над L (HAR-J/XGBoost/LightGBM, цикл 4: `T4C4K.F`)", 5: "HAR-C + КЛ1 (`T1-C3B-HARC-F`)", 22: "LightGBM `T3c3.F3` (КЛ0)"}


def verdict(u: dict) -> str:
    sc, got = u["scores"], u["chain"]
    simple = [r["name"] for r in u["rows"] if r["accepted"] and r["role"] == "simple"]
    note = " (принята простая версия: вклад ML не показан; принята эконометрическая поправка / простой уровень)" if simple else ""
    steps = f"принята цепочка {'+'.join(got)}{note}" if got else "ни одна ступень не принята (не прошли R1 или контроль)"
    res = "F ≡ B0 = D1 над L (принята в C2 цикла 2, не пересматривалась)" if u["h"] == 1 else "F ≡ B0 (резерв по (47))"
    end = f"F М17 dev {sc['F']['m17']:.4f} против B0 {sc['B0']['m17']:.4f}" if got else f"{res}, М17 dev {sc['F']['m17']:.4f}"
    return f"**Итог.** {steps}; слоёв Λ нет (Λ = КЛ0 объявлен, вклад калибровки 0); {end}; ориентир цели {GOAL[u['h']]:.3f} — решение только по full."


def tail(h: int, u: dict) -> str:
    sc = u["scores"]
    k2 = "нет принятых ступеней — к2 и абляций нет" if not u["chain"] else (f"к2 p = {u['c2']['p']:.3f}" if u["c2"] else "к2 не определён (принятые ступени — уровень, он не переставляется; уровень проверяет CL)")
    abl = "; ".join(f"без {a['dropped']} {a['delta_pct']:+.2f} %" for a in u["abl"])
    ref = f" Справочно (диагностика вне (24)): B0 + КЛ1 по пулу — М17 dev {sc['ref.KL1']['m17']:.4f} ({100 * (sc['ref.KL1']['m17'] / sc['B0']['m17'] - 1):+.2f} % к B0)." if "ref.KL1" in sc else ""
    dg = "; ".join(f"{k}: М17 dev {sc[k]['m17']:.4f}" for k in u["diag"])
    return f"к1 (C1k): М17 dev {sc['C1k']['m17']:.4f}; {k2}" + (f"; {abl}" if abl else "") + (f". Справочные абляции — {dg}" if dg else "") + "." + ref


def md_h(h: int, u: dict, n: int) -> list:
    g = T.grid_2x2(u["scores"], u["lam"])
    ct = g.attrs["contrib"]
    s = u["scores"]
    return [f"## h = {h}", "", verdict(u), f"N программы на день регистрации: {n}. Кадр: {u['n_rows']} строк, даты и t⁺ ≤ 2021-12-31. Пар в реестре: {len(LD.ids(h))}.", "",
            f"### {h}.1 База B0 = {NAME[h]}; ряд — из единицы цикла 5 (не живой FIX)",
            f"М17 dev: B0 {s['B0']['m17']:.4f}; каналы H {s['H']['m17']:.4f}, X {s['X']['m17']:.4f}, L {s['L']['m17']:.4f}; к1 (C1k) {s['C1k']['m17']:.4f}.", "",
            f"### {h}.2 Правило R1 по М17 dev (p = 0,10): adv — преимущество к базе слота (доля); (а) ≥ 0,5 %, (б) ≥ 3 лет и худший год ≤ 5 %, (в) ≥ 10 бумаг, (г) p DM < 0,10, (д) зерно 42, f_ctl — не хуже контролей и DM p < 0,10",
            T.md(T.ladder_table(h, u), 4), "", T.md_ctl(u), "",
            f"### {h}.3 Таблица 2×2 «B0 / Λ(B0) / F / Λ(F)», М17 dev (Λ = КЛ0)", T.md(g, 4), "", "Вклады: " + "; ".join(f"{k} {v:+.2f} %" for k, v in ct.items()) + ".", "",
            f"### {h}.4 Контроли и абляции", tail(h, u), "",
            f"### {h}.5 Мощность до счёта (карточки, разд. 4)", "; ".join(f"{k}: {v}" for k, v in u["power"].items()) + ".", ""]


def outputs() -> dict:
    us = {h: T.dev_unit(h) for h in LD.HS}
    n = T.n_registered()
    body = ["# Гибрид (команда 4), цикл 6, h = 1, 5, 22: счёт dev на шкале О (лестница от простого)", "",
            "Статус: **исследовательский результат**; dev 2017–2021, правило R1 и порог p = 0,10 прежние (Ж-315, (70)); карточки `C6_CARD_h{1,5,22}.md` (разд. 11 — правка кодера до счёта), "
            f"пары зарегистрированы до счёта ({len(LD.all_registered())}); N программы на день регистрации: {n}. K1, K1p (ждут ответа владельца, (79)) не регистрировались и не считались. "
            "Выбор и счёт на одном dev, честной половины нет (окно 2022–2025 просмотрено, (70)); все числа SBER — потолок. Хэши единиц: " + ", ".join(f"h{h} {T.sha_of(h)}" for h in LD.HS) + ".", ""]
    for h in LD.HS:
        body += md_h(h, us[h], n)
    g = pd.concat([T.grid_2x2(us[h]["scores"], us[h]["lam"]).assign(h=h) for h in LD.HS])
    return {"C6_DEV.md": "\n".join(body) + "\n", "C6_R1.csv": pd.concat([T.ladder_table(h, us[h]) for h in LD.HS]).to_csv(index=False), "C6_2X2_DEV.csv": g.to_csv(index=False)}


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
    from models_v2.gl3v.t4c6 import rep_cmp, rep_full

    flags = [a for a in argv if a.startswith("-")]
    rest = [a for a in argv if not a.startswith("-")]
    if len(flags) != 1 or flags[0] not in ("--write", "--check") or len(rest) > 1 or (rest and rest[0] not in ("dev", "full", "cmp")):
        raise SystemExit(__doc__)
    part, chk = (rest[0] if rest else None), flags[0] == "--check"
    parts = {"dev": outputs, "full": rep_full.outputs, "cmp": lambda: rep_cmp.outputs(chk)}
    out = {}
    for k, fn in parts.items():
        if part in (None, k):
            out.update(fn())
    bad = sync(out, chk)
    if bad:
        raise SystemExit(f"расхождение с файлами: {bad}")
    print("ok", "(только проверка)" if chk else "(записано)")


if __name__ == "__main__":
    main(sys.argv[1:])
