"""Р5-C7R, K7-12: отчёт `C7_DEV.md` (счёт dev цикла 7, шкала О), таблицы `C7_R1.csv`, `C7_2X2_DEV.csv`, `C7_RFIT.csv`; full — `rep_full.py` (`C7_FULL*`), сравнение (98) — `rep_cmp.py` (`C7_CMP*`).

  python3 -W ignore -m models_v2.gl3v.t4c7.rep --write [dev|full|cmp]   пишет (только новые файлы; иное содержимое — отказ)
  python3 -W ignore -m models_v2.gl3v.t4c7.rep --check [dev|full|cmp]   пересобирает и сверяет с файлами, ничего не пишет

Любой другой аргумент — отказ. N программы — на день регистрации (последняя пара dev `T4C7*`), не из живого реестра (классы № 178/215).
Числа — исследовательские (шкала О); окно 2022–2025 просмотрено (70), честной половины на dev нет; SBER и панель — потолок.
Сравнение с текущим гибридом на dev: B0 в таблицах R1 — и есть текущий гибрид (h1 D1 над LightGBM, h5 HAR-C + КЛ1, h22 LightGBM); с самостоятельными — на full (`rep_cmp`)."""
from __future__ import annotations

import sys

import pandas as pd

from models_v2.gl3v.t4c2 import chan
from models_v2.gl3v.t4c7 import ladder as LD, rep_tab as T

DOC = chan.ROOT / "docs/otchety/gl3v/T4/C7"
GOAL = {1: 0.300, 5: 0.600, 22: 0.700}
NAME = {1: "D1 над L (HAR-J/XGBoost/LightGBM, цикл 4: `T4C4K.F`)", 5: "HAR-C + КЛ1 (`T1-C3B-HARC-F`)", 22: "LightGBM `T3c3.F3` (КЛ0)"}


def verdict(u: dict) -> str:
    sc, got = u["scores"], u["chain"]
    if u["accepted"]:
        gate = "ворот нет (B0 = ядро)" if not u["gate"]["applicable"] else "ворота замены против B0 пройдены"
        txt = f"принята ступень {'+'.join(got)} ({gate}); F М17 dev {sc['F']['m17']:.4f} против B0 {sc['B0']['m17']:.4f}"
    elif got:
        txt = (f"ступень {'+'.join(got)} прошла R1 против F⁰, но **не прошла ворота замены против B0** ({u['gate']['reason']}): F ≡ B0 (резерв по (47)), М17 dev {sc['F']['m17']:.4f}; "
               f"ступень справочно: {sc['F_c7']['m17']:.4f}")
    else:
        txt = f"ни одна ступень не принята (не прошли R1 или контроль); F ≡ B0 (резерв по (47)), М17 dev {sc['F']['m17']:.4f}"
    return f"**Итог.** {txt}; Λ = КЛ0 (вклад калибровки 0); ориентир цели {GOAL[u['h']]:.3f} — решение только по full."


def tail(u: dict) -> str:
    sc = u["scores"]
    if u["c2"] is not None:
        k2 = f"к2 p = {u['c2']['p']:.3f}"
    else:
        k2 = "к2 и абляции не считались: принятой ступени с блоками x нет (ANC — только ℓ; не принято — нет F)"
    abl = "; ".join(f"без {a['dropped']} {a['delta_pct']:+.2f} %" for a in u["abl"])
    dg = "; ".join(f"{k}: М17 dev {sc[k]['m17']:.4f}" for k in u["diag"])
    return f"к1 (C1k, единица цикла 5): М17 dev {sc['C1k']['m17']:.4f}; {k2}" + (f"; {abl}" if abl else "") + (f". Диагностические проходы — {dg}" if dg else "") + "."


def md_h(h: int, u: dict, n: int) -> list:
    s, cells = u["scores"], u["grid"]
    ct = T.contrib(cells)
    return [f"## h = {h}", "", verdict(u), f"N программы на день регистрации: {n}. Кадр: {u['n_rows']} строк, даты и t⁺ ≤ 2021-12-31. Пар dev в реестре: {len(LD.registered(h))}.", "",
            f"### {h}.1 База B0 = {NAME[h]}; ряд — из единицы цикла 5 (не живой FIX)", f"М17 dev: B0 {s['B0']['m17']:.4f}; F⁰ {s['F0']['m17']:.4f}; к1 (C1k) {s['C1k']['m17']:.4f}.", "",
            f"### {h}.2 Правило R1 по М17 dev (p = 0,10): adv — преимущество к F⁰ (доля); (а) ≥ 0,5 %, (б) ≥ 3 лет и худший год ≤ 5 %, (в) ≥ 10 бумаг, (г) p DM < 0,10, (д) зерно 42, f_ctl — не хуже контролей и DM p < 0,10",
            T.md(T.ladder_table(h, u), 4), "", T.md_ctl(u), "",
            f"### {h}.3 Таблица 2×2 по принятой ступени (даже при непройденных воротах), М17 dev (Λ = КЛ0)", T.md(T.grid_table(cells), 4) if cells else "Ступени нет — таблицы нет.", "",
            ("Вклады: " + "; ".join(f"{k} {v:+.2f} %" for k, v in ct.items()) + ".") if ct else "", "",
            f"### {h}.4 Контроли и абляции", tail(u), "",
            f"### {h}.5 Диагностика `RFit` (помесячная процедура R): активные месяцы — пул ≥ 252 дат; `theta0_share` — доля активных месяцев с θ = 0 (право отказа); `mean_won` — среднее число побед в 3 блоках",
            T.md(T.rfit_table(u), 3), "",
            f"### {h}.6 Мощность до счёта (карточки, разд. 4)", "; ".join(f"{k}: {v}" for k, v in u["power"].items()) + ".", ""]


def outputs() -> dict:
    us = {h: T.dev_unit(h) for h in LD.HS}
    n = T.n_registered()
    body = ["# Гибрид (команда 4), цикл 7, h = 1, 5, 22: счёт dev на шкале О (лестница ANC → LIN → GBM, процедура R)", "",
            f"Статус: **исследовательский результат**; dev 2017–2021, правило R1 и порог p = 0,10 прежние (Ж-315, (70)); карточки `C7_CARD_h{{1,5,22}}.md` (разд. 11 — правка кодера до счёта), пары зарегистрированы до счёта "
            f"({len(LD.all_registered())}); N программы на день регистрации: {n}. K1, K1p ждут ответа владельца ((79)) и не считались. Выбор и счёт на одном dev, честной половины нет (окно 2022–2025 просмотрено, (70)); "
            "все числа SBER — потолок. Хэши единиц: " + ", ".join(f"h{h} {T.sha_of(T.run.unit_path(h))}" for h in LD.HS) + ".", ""]
    for h in LD.HS:
        body += md_h(h, us[h], n)
    g = pd.concat([T.grid_table(us[h]["grid"]).assign(h=h) for h in LD.HS])
    rf = pd.concat([T.rfit_table(us[h]).assign(h=h) for h in LD.HS])
    return {"C7_DEV.md": "\n".join(body) + "\n", "C7_R1.csv": pd.concat([T.ladder_table(h, us[h]) for h in LD.HS]).to_csv(index=False), "C7_2X2_DEV.csv": g.to_csv(index=False),
            "C7_RFIT.csv": rf.to_csv(index=False)}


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
    from models_v2.gl3v.t4c7 import rep_cmp, rep_full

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
