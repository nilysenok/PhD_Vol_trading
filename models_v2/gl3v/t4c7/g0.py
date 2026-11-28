"""Р5-C7A, K7-2: расчёт Г0 карточек C7 (ARH7 разд. 9) — только свойства входов, без QLIKE кандидатов.

Г0: первая дата ряда вне выборки у ядра, X, L (dev-файлы); есть ли ряды за 2016 год (прогрев: в файлах ядра без КЛ и в KAL); число закрытых дат пула по месяцам
(пара закрыта, если t⁺ < D — первого торгового дня месяца); доля активных строк dev (месяц активен, если закрытых дат пула ≥ 252).
Запуск: `python3 -m models_v2.gl3v.t4c7.g0` — печатает таблицы для `G_h<h>.md` (dev: даты и t⁺ ≤ 2021-12-31).
"""
from __future__ import annotations

import pandas as pd
import pyarrow.parquet as pq

from models_v2.gl3v.t4c7 import inputs as I

HS = (1, 5, 22)


def file_first(rel: str) -> pd.Timestamp:
    """Первая дата файла ряда: читается только столбец date и только строки ≤ конца dev (строки позже не материализуются)."""
    d = pq.read_table(I.ROOT / I.R / rel, columns=["date"], filters=[("date", "<=", I.DEV_END)]).to_pandas()["date"]
    return pd.Timestamp(d.min())


def first_dates(h: int, scope: str = "dev") -> pd.DataFrame:
    """Строки ролей K (ядро), X, L: первая дата и первое t⁺ ряда окна dev, число строк, первая дата во всех файлах роли (включая исходный файл ядра без КЛ)."""
    K = I.keys(I.END[scope], (h,))
    rows = []
    for role, s in (("K", I.CORE[h]), ("X", I.CHAN[h]["X"]), ("L", I.CHAN[h]["L"])):
        d = I.read_series(s, h, scope, K)
        raw = pd.Series([file_first(p) for p in I._files(s)]).min()  # пустые файлы (добавка 2022–2025) дают NaT и пропускаются
        rows.append({"роль": role, "id": s.sid, "КЛ": s.kl, "зёрен": d.attrs["n_seeds"], "первая дата": d["date"].min(), "первое t⁺": d["tp"].min(),
                     "строк": len(d), "первая дата в файлах": raw})
    return pd.DataFrame(rows)


def common_first(fd: pd.DataFrame) -> pd.Timestamp:
    """Общая первая дата кадра C7 — максимум первых дат ролей (ключи обязаны совпадать)."""
    return pd.Timestamp(fd["первая дата"].max())


def warmup_2016(fd: pd.DataFrame) -> bool:
    """Прогрев 2016 возможен, только если у всех трёх ролей есть ряды за 2016 год (иначе пул начинается в 2017)."""
    return bool((fd["первая дата в файлах"] < pd.Timestamp("2017-01-01")).all())


def months(fr: pd.DataFrame) -> pd.DataFrame:
    """Таблица пула по месяцам (`inputs.pool_table`) + число строк кадра месяца и их доля активных."""
    pt = I.pool_table(fr)
    ym = fr["date"].dt.year * 100 + fr["date"].dt.month
    cnt = fr.groupby(ym).size()
    pt["месяц"] = pt["D"].dt.year * 100 + pt["D"].dt.month
    pt["строк"] = pt["месяц"].map(cnt).fillna(0).astype(int)
    return pt


def active_share(pt: pd.DataFrame) -> dict:
    """Доля активных строк dev, доля активных месяцев, первый активный месяц и число закрытых дат в нём."""
    n = int(pt["строк"].sum())
    a = pt[pt["active"]]
    return {"строк": n, "доля активных строк": float(a["строк"].sum() / n) if n else float("nan"), "месяцев": len(pt), "активных месяцев": len(a),
            "первый активный D": (a["D"].iloc[0].date().isoformat() if len(a) else None), "дат в нём": (int(a["n_dates"].iloc[0]) if len(a) else None)}


def render(h: int) -> str:
    """Таблицы Г0 для `G_h<h>.md`."""
    fr = I.frame(h, "dev")
    fd, pt = first_dates(h), months(fr)
    out = [f"Г0, h = {h}: общая первая дата {common_first(fd).date()}, прогрев 2016 (ряды у всех трёх ролей): {'есть' if warmup_2016(fd) else 'нет'}; кадр {len(fr)} строк.", ""]
    out += ["| роль | id | КЛ | зёрен | первая дата | первое t⁺ | строк | первая дата в файлах |", "|---|---|---|---|---|---|---|---|"]
    for r in fd.itertuples(index=False):
        out.append(f"| {r[0]} | {r[1]} | {r[2]} | {r[3]} | {r[4].date()} | {r[5].date()} | {r[6]} | {r[7].date()} |")
    a = active_share(pt)
    out += ["", f"Активных месяцев {a['активных месяцев']} из {a['месяцев']}; первый активный D = {a['первый активный D']} (закрытых дат {a['дат в нём']}); "
            f"доля активных строк dev = {a['доля активных строк']:.4f} ({a['строк']} строк).", "",
            "| D | закрытых пар | закрытых дат | строк месяца | активен |", "|---|---|---|---|---|"]
    out += [f"| {r.D.date()} | {r.n_pairs} | {r.n_dates} | {r.строк} | {'да' if r.active else 'нет'} |" for r in pt.itertuples(index=False)]
    return "\n".join(out)


def header(h: int) -> str:
    return (f"# G_h{h} — расчёт Г0 карточки C7 h = {h} (лист Р5-C7A, kodir, 29.11.2026)\n\n"
            f"Статус: диагностика входов на dev (даты и t⁺ ≤ 2021-12-31); QLIKE кандидатов не считался. Остальные Г h = {h} (разд. 2 карточки) — листы K7-6 (h5, h22). "
            "Файл пишет `python3 -m models_v2.gl3v.t4c7.g0 --write`; числа не вписаны рукой.\n\n## ")


def main(argv: list) -> None:
    for h in HS:
        if "--write" in argv and h != 1:  # G_h1.md целиком пишет `g1 --write` (Г0 + Г1)
            (I.ROOT / f"docs/otchety/gl3v/T4/C7/G_h{h}.md").write_text(header(h) + render(h) + "\n", encoding="utf-8")
        print(render(h), "\n")


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
