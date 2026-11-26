"""Таблица docs/otchety/gl3v/T2/C1/C1_FULL.md: итог T2 (XGBoost) full по готовым рядам; ничего не считает заново, кроме потерь и статистик.

CLI: python3 -m models_v2.gl3v.t2.full_report [--check]. Читает ряды T2-FULL*, X0b, HAR-J FINAL full (T1) и JSON `FULL_h*.json`.
--check сверяет D1/D2/Y2026 со сборкой из рядов и с JSON, файл не пишет.
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from models_v2.gl3v.common import evalq, stats
from models_v2.gl3v.t2 import full, store
from models_v2.gl3v.t2.spec import SEEDS

OUT = store.OUT.parents[3] / "docs/otchety/gl3v/T2/C1/C1_FULL.md"
T1 = store.OUT.parent / "T1"
NOTE = "**Исследовательский результат, не подтверждение.** Шкала О, слой L0 (`evalq`); D1 — среднее годовых QLIKE 2017–2025, D2 — пул строк 2017–2025."


def ids(h: int) -> str:
    return full.full_id(h, full.frozen(h)[2])


def series(id_: str, h: int, years=None) -> dict:
    """Ряды зёрен -> {имя: (date, ticker, rv, f)}; years ограничивает строки по году даты."""
    out = {}
    for s in SEEDS:
        d = pd.read_parquet(store.path(id_, h, s)).rename(columns={"y": "rv", "F": "f"})[["date", "ticker", "rv", "f"]]
        out[f"s{s}"] = d
    return out


def common(frames: dict) -> dict:
    """Пересечение ключей (date, ticker) всех рядов (явно, не молча); возвращает обрезанные кадры."""
    keys = None
    for d in frames.values():
        k = d[d["rv"] > 0].set_index(["date", "ticker"]).index
        keys = k if keys is None else keys.intersection(k)
    return {n: d.set_index(["date", "ticker"]).loc[keys].reset_index() for n, d in frames.items()}


def build(id_: str, h: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(L_full: свои ключи T2, колонка t2 = среднее потерь трёх зёрен; L_har: общие ключи t2/har/(x0)); n пересечений."""
    s = series(id_, h)
    La = evalq.align(s)
    La["t2"] = La[[f"s{x}" for x in SEEDS]].mean(axis=1)
    har = pd.read_parquet(T1 / f"T1-FULL-FINAL_h{h}.parquet").rename(columns={"y": "rv", "f": "f"})[["date", "ticker", "rv", "f"]]
    fr = common({**s, "har": har})
    Lh = evalq.align(fr)
    Lh["t2"] = Lh[[f"s{x}" for x in SEEDS]].mean(axis=1)
    return La, Lh, {"n_t2": len(La), "n_har_common": len(Lh), "n_har": len(har)}


def x0_block(id_: str, h: int) -> dict | None:
    """Сравнение с X0b (воспроизведение диссертации, dev 2017–2021, 3 зерна) на общих ключах; None, если рядов нет."""
    if not all(store.path("T2-X0b", h, s).exists() for s in SEEDS):
        return None
    x = {f"x{s}": pd.read_parquet(store.path("T2-X0b", h, s)).rename(columns={"y": "rv", "F": "f"})[["date", "ticker", "rv", "f"]] for s in SEEDS}
    f = series(id_, h)
    L = evalq.align(common({**f, **x}))
    L["t2"] = L[[f"s{s}" for s in SEEDS]].mean(axis=1)
    L["x0"] = L[[f"x{s}" for s in SEEDS]].mean(axis=1)
    return {"L": L, "dm": stats.dm(L, "x0", "t2", h)}


def _dm_row(name: str, d: dict) -> str:
    if d["T"] < 30:  # NW/DK на нескольких днях не определены — не печатаем nan
        return f"| {name} | {d['n']} | {d['mean_diff']:+.5f} | {d['simple']['t']:+.2f} ({d['simple']['p1']:.3f}) | дней T={d['T']}: не определено | не определено |"
    return (f"| {name} | {d['n']} | {d['mean_diff']:+.5f} | {d['simple']['t']:+.2f} ({d['simple']['p1']:.3f}) | {d['nw']['t']:+.2f} ({d['nw']['p1']:.3f}) "
            f"| {d['dk']['t']:+.2f} ({d['dk']['p1']:.3f}) |")


def section(h: int) -> list:
    id_ = ids(h)
    La, Lh, n = build(id_, h)
    y1, y2 = tuple(range(2017, 2026)), (2026,)
    L1 = Lh[Lh["year"].isin(y1)]
    L2 = Lh[Lh["year"].isin(y2)]
    names = ["t2", "har"]
    out = [f"## h = {h} ({id_})", "",
           f"Строк T2 (rv > 0): {n['n_t2']}; общих с HAR-J FINAL full: {n['n_har_common']} из {n['n_har']} (пересечение ключей, шаги 2017–2026).", "",
           "### D1/D2, 2026 отдельно (общие ключи T2 и HAR-J; T2 — среднее потерь трёх зёрен)", "",
           "| ряд | D1 2017–2025 | D2 2017–2025 | 2026 | n 2026 |", "|---|---|---|---|---|"]
    t = evalq.table(Lh, names)
    n26 = int((Lh["year"] == 2026).sum())
    for nm, lab in (("t2", "XGBoost T2 FULL"), ("har", "HAR-J FINAL full")):
        out.append(f"| {lab} | {t.loc[nm, 'D1']:.5f} | {t.loc[nm, 'D2']:.5f} | {t.loc[nm, 'Y2026']:.5f} | {n26} |")
    k = json.loads((store.OUT / f"FULL_h{h}{id_[7:]}.json").read_text())["keys"]
    out += ["", f"Собственные ключи T2 (без пересечения): D1 {k['mean']['D1']:.5f}, D2 {k['mean']['D2']:.5f}, 2026 {k['mean']['Y2026']:.5f}; "
            f"по зёрнам D1: " + ", ".join(f"{s} {k[str(s)]['D1']:.5f}" for s in SEEDS) + ".", "",
            "### По годам (средний QLIKE)", "", "| год | T2 | HAR-J | T2 − HAR-J |", "|---|---|---|---|"]
    by = evalq.by_year(Lh, names)
    for y, r in by.iterrows():
        out.append(f"| {y} | {r['t2']:.5f} | {r['har']:.5f} | {r['t2'] - r['har']:+.5f} |")
    out += ["", "### По бумагам (2017–2025, пул)", "", "| бумага | T2 | HAR-J | T2 − HAR-J |", "|---|---|---|---|"]
    bt = evalq.by_ticker(Lh, names)
    for tk, r in bt.iterrows():
        out.append(f"| {tk} | {r['t2']:.5f} | {r['har']:.5f} | {r['t2'] - r['har']:+.5f} |")
    out += ["", f"### DM: T2 против HAR-J FINAL (d = потеря HAR-J − потеря T2; t > 0 — T2 лучше; в скобках односторонний p; NW — лаг {stats.lag_for(h)}; DK; pooled — простое по строкам, зависимость не учитывает)", "",
            "| окно | n | среднее d | pooled t (p) | NW t (p) | DK t (p) |", "|---|---|---|---|---|---|",
            _dm_row("2017–2025", stats.dm(L1, "har", "t2", h)), _dm_row("2026", stats.dm(L2, "har", "t2", h)) if len(L2) > 30 else "| 2026 | мало строк |||||",
            _dm_row("2017–2026", stats.dm(Lh, "har", "t2", h))]
    xb = x0_block(id_, h)
    out += ["", "### Сравнение с X0 (воспроизведение диссертации, X0b, 3 зерна; только dev 2017–2021)", ""]
    if xb is None:
        out.append("Рядов X0b нет.")
    else:
        L = xb["L"]
        out += ["| ряд | D1 2017–2021 | D2 2017–2021 | n |", "|---|---|---|---|"]
        for nm in ("x0", "t2"):
            out.append(f"| {nm} | {evalq.d1(L, ['x0', 't2'], years=range(2017, 2022))[nm]:.5f} | {evalq.d2(L, ['x0', 't2'], years=range(2017, 2022))[nm]:.5f} | {len(L)} |")
        out += ["", "| сравнение | n | среднее d | pooled t (p) | NW t (p) | DK t (p) |", "|---|---|---|---|---|---|", _dm_row("T2 против X0 (d = X0 − T2)", xb["dm"])]
    return out + [""]


def build_doc() -> str:
    head = ["# C1 FULL: XGBoost (команда T2), отчётный прогон 2017–2026", "", NOTE, "",
            "Расчёт моделей не повторялся: ряды `data/regen/gl3v/T2/T2-FULL*_h*_s{42,43,44}.parquet` сохранены прогоном дирижёра 26.11; здесь только потери и статистики.",
            "Код рядов sha `6ea5921a…` (реестр); запись итога исправлена и добавлен `--finish` (`code_fix` в `FULL_h*.json`).", ""]
    body = [ln for h in (1, 5, 22) for ln in section(h)]
    return "\n".join(head + body) + "\n"


def main() -> int:
    doc = build_doc()
    if "--check" in sys.argv:
        ok = OUT.exists() and OUT.read_text() == doc
        print("OK" if ok else "РАСХОЖДЕНИЕ с пересборкой")
        return 0 if ok else 1
    OUT.write_text(doc)
    print(f"записано {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
