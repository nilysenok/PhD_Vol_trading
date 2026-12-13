"""Т-009, Л62: выбор трёх основ сигнала для семейства ZA круга 30 (CEL_KARTOCHKA.md, «Круг 30 — сетка разработки», Г63) — функцией, только по столбцам разработки реестра (`wr_t`, `sharpe`; ворота не читаются).
Правило карточки: точки S4 с хвостом `+dm63a63top3wNu+dv`; основа сигнала — часть имени до хвоста; основа `S4-H4-p40-m3-L-f0+mf100e50+uDN50` исключена; порядок — по `wr_t` убыванием, при равенстве — больший Шарп;
три первые получают хвост `+ch126a63top3wS50+dv`. Основа, несовместимая с хвостом (свой отбор, удержание, допуск или иное правило вне состояния сигнала), пропускается — берётся следующая.
Совместимость: у точки основы все поля, кроме состояния сигнала (`SIGNAL`: период и множитель полосы, канал, неполный вход, `cd`, `xd`, `ag`, правило-метка, таймфрейм) и имён, равны полям исключённой основы
(`S4-H4-p40-m3-L-f0+mf100e50+uDN50+dm63a63top3wNu+dv`), то есть отбор, удержание и допуск у неё — общие. Читаются только строки реестра круга < 30 (точки круга 30 хвоста `dm63…` не имеют)."""
from __future__ import annotations

import sys
from dataclasses import fields
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid29 as G29  # noqa: E402

TAIL, NEW_TAIL = "+dm63a63top3wNu+dv", "+ch126a63top3wS50+dv"
EXCLUDED = "S4-H4-p40-m3-L-f0+mf100e50+uDN50"
SIGNAL = ("a", "b", "dn", "e5", "cd", "xe", "ag", "rule", "tf")                                  # состояние сигнала: полоса, канал, неполный вход, правила состояния
NAMING = ("name", "fam", "base", "src", "desc", "cx", "bs", "krug")


def foreign_fields(osn, allp=None):
    """Поля точки `osn + TAIL`, отличающиеся от исключённой основы вне состояния сигнала и имён; пусто — основа совместима с хвостом (отбор, удержание, допуск — общие)."""
    allp = allp or G29.all_by_name29()
    x, y = G29.to29(allp[osn + TAIL]), G29.to29(allp[EXCLUDED + TAIL])
    return sorted(f.name for f in fields(x) if f.name not in SIGNAL + NAMING and getattr(x, f.name) != getattr(y, f.name))


def order_rows(d):
    """Порядок карточки: `wr_t` убыванием, при равенстве — больший Шарп (далее — меньший номер строки реестра, чтобы порядок был однозначным)."""
    return d.sort_values(["wr_t", "sharpe", "num"], ascending=[False, False, True], kind="mergesort")


def ranked(df):
    """Основы сигнала по правилу карточки (до проверки совместимости): DataFrame с колонкой `osn`, в порядке `order_rows`; читаются строки реестра круга < 30."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else 0
    d = df[(df["strat"] == "S4") & df["name"].str.endswith(TAIL) & (k < 30)]
    d = d.assign(osn=d["name"].str[:-len(TAIL)])
    return order_rows(d[d["osn"] != EXCLUDED])


def choose_bases(df, allp=None, n=3):
    """(n выбранных основ в порядке выбора, пропущенные [(основа, wr_t, Шарп, [несовместимые поля])]): по `ranked`, совместимые с хвостом; несовместимая пропускается, берётся следующая."""
    chosen, skipped = [], []
    for r in ranked(df).itertuples():
        bad = foreign_fields(r.osn, allp)
        if bad:
            skipped.append((r.osn, float(r.wr_t), float(r.sharpe), bad))
        elif len(chosen) < n:
            chosen.append(r.osn)
        if len(chosen) == n:
            break
    return chosen, skipped


def top_rows(df, allp=None, k=10):
    """Десять первых основ по правилу карточки: [(основа, wr_t, Шарп, [несовместимые поля])] — пустой список полей — основа совместима."""
    return [(r.osn, float(r.wr_t), float(r.sharpe), foreign_fields(r.osn, allp)) for r in ranked(df).head(k).itertuples()]


if __name__ == "__main__":
    import pandas as pd
    df = pd.DataFrame({"name": [EXCLUDED + TAIL, "S4-H4-p40-m5-L-f0+mf100e50+uDN50" + TAIL, "S4-H4-p40-m3-L-f0+mf100e50+uDN50+p2" + TAIL, "S4-H4-p40-m3-L-f0+mf100e50+aDN50" + TAIL],
                       "strat": "S4", "wr_t": [60.0, 51.2, 52.2, 51.6], "sharpe": [1.0, 0.96, 0.5, 1.3], "num": [1, 2, 3, 4], "krug": 14})
    got, skip = choose_bases(df)
    assert got == ["S4-H4-p40-m3-L-f0+mf100e50+aDN50", "S4-H4-p40-m5-L-f0+mf100e50+uDN50"] and [s[0] for s in skip] == ["S4-H4-p40-m3-L-f0+mf100e50+uDN50+p2"] and "sp" in skip[0][3]
    print("OK")
