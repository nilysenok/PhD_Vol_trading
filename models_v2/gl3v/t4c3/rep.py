"""Р4-T4C3: отчёт `C3_DEV.md` (счёт dev цикла 3, шкала О), таблицы `C3_R1.csv`, `C3_DEV_TABLE.csv` и отчёт full `C3_FULL.md` (см. `frep.py`) из сохранённых единиц
`T4C3H<h>.unit_h<h>_O.pkl` (только чтение).

  python3 -W ignore -m models_v2.gl3v.t4c3.rep          пишет (только новые файлы; иное содержимое — отказ)
  python3 -W ignore -m models_v2.gl3v.t4c3.rep --check  пересобирает и сверяет с файлами, ничего не пишет

N программы — на день регистрации (последняя из 38 пар `T4C3H*` реестра), не из живого реестра (класс № 178/215). Числа — исследовательские (шкала О; SBER — потолок).
"""
from __future__ import annotations

import pickle
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import reestr
from models_v2.gl3v.t4c2 import chan
from models_v2.gl3v.t4c3 import frep, reg

DOC = chan.ROOT / "docs/otchety/gl3v/T4/C3"
ROW_COLS = ["h", "slot", "name", "role", "m17_base", "m17_alt", "adv", "adv_d1", "years_better", "year_worst", "tickers_better", "p_dm", "a", "b", "c", "d", "e42", "f_ctl",
            "base_pass", "pass", "accepted", "reason"]


def unit(h: int) -> dict:
    with open(chan.ROOT / f"data/regen/gl3v/T4/T4C3H{h}.unit_h{h}_O.pkl", "rb") as f:
        return pickle.load(f)


def n_registered() -> int:
    rows = [r for r in reestr.read() if r["kind"] == "reg"]
    own = set(reg.ids(5)) | set(reg.ids(22))
    last = max(i for i, r in enumerate(rows) if r["id"] in own)
    return len({(r["id"], r.get("h")) for r in rows[: last + 1] if r["scope"] in reestr.COUNTED_SCOPES}) + reestr.n_prior()


def ladder_table(u: dict) -> pd.DataFrame:
    return pd.DataFrame([{k: v for k, v in r.items() if not isinstance(v, (dict, list, np.ndarray))} for r in u["rows"]])[ROW_COLS]


def dev_table(u: dict) -> pd.DataFrame:
    b = u["scores"]["B0"]["m17"]
    return pd.DataFrame([dict(series=k, m17_dev=v["m17"], d1_dev=v["d1"], vs_B0_pct=100 * (v["m17"] / b - 1)) for k, v in u["scores"].items()])


def _t(d: pd.DataFrame, nd: int = 4) -> str:
    return d.round(nd).to_markdown(index=False) if len(d) else "—"


def md_h(h: int, u: dict) -> list:  # xtask: длинная — линейная сборка текста отчёта из таблиц
    lad, dev = ladder_table(u), dev_table(u)
    chain = "+".join(u["chain"]) or "—"
    only_g = ", ".join(lad[(lad["role"] != "diag") & lad["a"] & lad["b"] & lad["c"] & lad["e42"] & ~lad["d"]]["name"]) or "таких нет"
    head = (f"**Итог.** Принятых ступеней нет: гибрид h{h} = резерв B0 = {u['b0']} (толкование (47)); М17 dev шкалы О {u['f_score']['m17']:.4f}. Ни одна ступень и ни один допустимый контроль "
            f"не прошли R1; ступени, у которых не выполнено только условие (г) (DM p < 0,10): {only_g}. Порог и правило R1 не менялись." if not u["chain"] else
            f"**Итог.** Принята цепочка {chain} над B0 = {u['b0']}: М17 dev {u['f_score']['m17']:.4f} против {u['scores']['B0']['m17']:.4f}.")
    best = lad[lad["role"] != "diag"].sort_values("adv", ascending=False).iloc[0]
    k2 = "не считается: в цепочке нет A6 (режим — единственная ступень состояния)" if u["c2"] is None else f"p = {u['c2']['p']:.3f}"
    abl = "нет принятых ступеней" if not u["abl"] else "; ".join(f"без {a['dropped']} {a['delta_pct']:+.2f} %" for a in u["abl"])
    txt = [f"## h = {h}", "", head, f"Лучшее преимущество к базе слота: {best['name']} {100 * best['adv']:+.2f} % (p DM {best['p_dm']:.3f}); цель 0,{'600' if h == 5 else '700'} на dev не проверяется (full — `C3_FULL.md`).", "",
           f"### {h}.1 Каналы (шкала О, М17 dev)", f"B0 = {u['b0']} (минимум М17 dev): " + ", ".join(f"{k} {v:.4f}" for k, v in u["m17_channels"].items())
           + f"; выбор по D1 {'расходится' if u['b0_d1_differs'] else 'совпадает'}. Кадр: {u['n_rows']} строк, даты и t⁺ ≤ 2021-12-31.", "",
           f"### {h}.2 Правило R1 по М17 dev (adv — преимущество к базе слота, доля; (а) ≥ 0,5 %, (б) годы, (в) ≥ 10 бумаг, (г) p < 0,10, (д) зерно 42, контроль)", _t(lad, 4), "",
           f"### {h}.3 Все ряды на dev", _t(dev, 5), "",
           f"Контроль к1 (C1k): М17 dev {u['scores']['C1k']['m17']:.4f}. к2 {k2}; абляции: {abl}.", ""]
    return txt


NOTES = ["## Замечания к ступеням (дефекты постановки автора карточки; код и регистрация не менялись)",
         "- **A4 (медиана ln-остатка) смещена по Йенсену:** медиана ln(y/F⁰) лежит ниже ln среднего отношения примерно на σ²/2, прогнозы уходят вниз, QLIKE штрафует недопрогноз — ступень хуже базы на 25–29 % (адресная ошибка "
         "класса № 219 (а): калибровка не в шкале оценки). Плацебо A4s ещё хуже. Робастный вариант в шкале оценки (например, усечённое среднее отношения y/F⁰ или L1 по закрытым парам) — гипотеза цикла 4 с регистрацией до счёта.",
         "- **A5 не исполнялась** (A4 не принята); вырожденность S над константной поправкой (ln A = 0) закреплена тестом `test_a5_is_identically_base_for_constant_shift`.",
         "- **A1e/A2e** (w = ½) на dev лучше обучаемых A1/A2 на обоих горизонтах: оценка w по закрытым парам на dev не даёт выигрыша над равными весами; p DM у них > 0,10, ступени не приняты.",
         "- **B0 h22** по М17 dev шкалы О — L (T3c3.F3), на full сильнейшая модель h22 — H (HAR-J FINAL): резерв = B0 хуже сильнейшей модели на full (см. `C3_FULL.md`); решение о базе — за дирижёром (правило карточки: B0 по dev)."]


def outputs() -> dict:
    us = {h: unit(h) for h in reg.HS}
    body = ["# Гибрид (команда 4), цикл 3, h = 5 и 22: счёт dev на шкале О (лестница от простого)", "",
            f"Статус: **исследовательский результат**; dev 2017–2021 (выбор ступеней по М17 dev), правило R1 и порог p = 0,10 прежние (Ж-314 п. 9.4). Карточка `C3_CARD.md` (разд. 7 — шкала О), "
            f"каналы `CHANNELS_h5.json`, `CHANNELS_h22.json`. N программы на день регистрации: {n_registered()}. Все числа SBER — потолок.", ""]
    for h in reg.HS:
        body += md_h(h, us[h])
    body += NOTES
    out = {"C3_DEV.md": "\n".join(body) + "\n",
           "C3_R1.csv": pd.concat([ladder_table(us[h]) for h in reg.HS]).to_csv(index=False),
           "C3_DEV_TABLE.csv": pd.concat([dev_table(us[h]).assign(h=h) for h in reg.HS]).to_csv(index=False)}
    return {**out, **frep.outputs(us, n_registered())}


def main(argv: list) -> None:
    out, bad = outputs(), []
    for n, s in out.items():
        p = DOC / n
        if "--check" in argv:
            if not p.exists() or p.read_text(encoding="utf-8") != s:
                bad.append(n)
        elif p.exists() and p.read_text(encoding="utf-8") != s:
            bad.append(n)
        elif not p.exists():
            p.write_text(s, encoding="utf-8")
    if bad:
        raise SystemExit(f"расхождение с файлами: {bad}")
    print("ok", "(только проверка)" if "--check" in argv else "(записано)")


if __name__ == "__main__":
    main(sys.argv[1:])
