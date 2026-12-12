"""Т-004, Л22: счёт точек круга 4 — состояние бумаги базы (движок `cel_strat2`, фильтр), отбор бумаг (`cel_sel4`), веса 1/N (scale = 17/N), показатели обоими исполнениями,
просадка портфеля `dd_port` (справочно; круги 3–4 с весами 1/N), K по соседям, реестр. Точки кругов 1–3 — `cel_run3.wides3`.
Реестр: столбец `dd_port` добавляется в конец (`add_ddport_column`; значения прежних столбцов не меняются, строки 1–548 получают пустое поле, кроме точек круга 3 с весами 1/N)."""
from __future__ import annotations

import csv
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_grid3 as G3  # noqa: E402
import cel_grid4 as G4  # noqa: E402
import cel_metr as M  # noqa: E402
import cel_run as R  # noqa: E402
import cel_run2 as R2  # noqa: E402
import cel_run3 as R3  # noqa: E402
import cel_sel as SEL  # noqa: E402
import cel_sel4 as SEL4  # noqa: E402

COLS4 = R2.COLS2 + ["dd_port"]


def base_key(pt):
    kind = getattr(pt, "kind", "eng")
    return (pt.strat, pt.tf, pt.a, pt.b, pt.filt) + (() if kind == "eng" else (kind,))        # Л24: F (mtf) на H1 не делит состояние с обычной точкой H1 тех же N, b


def states(mk, pt, cache=None):
    """Состояние бумаг базы точки до отбора {бумага: позиции баров}; cache {ключ базы: состояния} — расчёт состояния самый дорогой шаг."""
    key = base_key(pt)
    if cache is not None and key in cache:
        return cache[key]
    st = {t: R2.state_ticker(mk, pt, t) for t in mk.bars[pt.tf]}
    if cache is not None:
        cache[key] = st
    return st


def wides4(mk, pt, gchoice=None, cache=None):
    """Пара Wide (close, next) точки любого круга: круг 4 — здесь; кругов 1–3 — `cel_run3.wides3`."""
    if not isinstance(pt, G4.P4):
        return R3.wides3(mk, pt, gchoice)
    pos, _ = SEL4.selected4(mk, pt, states(mk, pt, cache))
    ser = {t: M.bar_series(mk.bars[pt.tf][t], s) for t, s in pos.items()}
    wc, wn = M.to_wide(mk, pt.tf, ser, "close"), M.to_wide(mk, pt.tf, ser, "next")
    wc.scale = wn.scale = R2.weight_k(pt.o("top"), pt.wts)
    return wc, wn


def selection_of(mk, pt, cache=None):
    """(отбор {ключ периода: маска 17}, период 'M' | 'W') точки круга 3–4 с отбором бумаг; None — у точки нет отбора (или это точка кругов 1–2: их рынок другой, доли не считались)."""
    if isinstance(pt, G4.P4):
        return SEL4.selected4(mk, pt, states(mk, pt, cache))[1], pt.per
    if isinstance(pt, G3.P3) and not pt.rule:
        if pt.o("top"):
            return SEL.top_select(mk, pt.o("top")), "M"
        if pt.o("prof"):
            return SEL.prof_select(mk, SEL4.nets_of(mk, pt, states(mk, pt, cache)), pt.o("prof")), "M"
    return None


def shares_of(mk, pt, cache=None):
    """Доли периодов отбора по бумагам за окно оценки: {"per", "periods", "share"} либо None (нет отбора)."""
    got = selection_of(mk, pt, cache)
    if got is None:
        return None
    share, n = SEL4.shares(got[0], got[1], R.WIN["full"][0], R.WIN["full"][1])
    return {"per": got[1], "periods": n, "share": share}


def is_nw(pt):
    """Веса 1/N в кругах 3–4 (просадка бумаги — единичной позиции; рядом справочно просадка портфеля)."""
    return isinstance(pt, G3.P3) and pt.wts == "1/N"


def port_dd(wc, win=R.WIN["full"]):
    return M.dd_port(wc, M.rows_of(wc, *win))


def add_k4(df4, df_prev):
    """K и допуск точек круга 4: соседи — по сетке круга 4 (мера соседа — из круга 4 или из реестра: точки круга 3 — узлы семейства M)."""
    mera = {**dict(zip(df_prev["name"], df_prev["mera"])), **dict(zip(df4["name"], df4["mera"]))}
    k = {n: float(np.mean([mera[n]] + [mera[m] for m in G4.neighbours_names(n)])) for n in df4["name"]}
    df4 = df4.assign(K=df4["name"].map(k))
    df4["admitted"] = [M.admitted(r.sharpe, r.sharpe_h1, r.sharpe_h2, r.sharpe_next) for r in df4.itertuples()]
    return df4


def run_krug4(mk, kr, df_prev, log=print):
    """102 точки круга 4 на разработке; номера — после последней строки реестра."""
    rows, t0, n0, cache = [], time.time(), len(df_prev), {}
    pts = G4.krug4()
    for i, pt in enumerate(pts, start=n0 + 1):
        wc, wn = wides4(mk, pt, None, cache)
        r = R.eval_wides(wc, wn, kr, pt.strat)
        rows.append({"num": i, "name": pt.name, "strat": pt.strat, "tf": pt.tf_label, "params": pt.params, "sides": "L", "filt": pt.filt, "a": pt.a, "b": pt.b, **r,
                     "krug": 4, "fam": pt.fam, "base": pt.base, "wts": pt.wts, "dd_port": port_dd(wc)})
        if (i - n0) % 10 == 0:
            log(f"  {i - n0}/{len(pts)}  {time.time() - t0:.0f} с")
    return add_k4(pd.DataFrame(rows), df_prev)[COLS4]


def dd_port_old(mk, df_prev, kr, log=print):
    """dd_port точек круга 3 с весами 1/N (12 точек `+top{N}wNu`): пересчёт на рынке круга 3; шесть показателей и допуск обязаны совпасть с реестром (иначе — отказ)."""
    pts, out = {p.name: p for p in G3.krug3()}, {}
    for _, r in df_prev[(df_prev["krug"] == 3) & (df_prev["wts"] == "1/N")].iterrows():
        wc, wn = R3.wides3(mk, pts[r["name"]])
        got = R.eval_wides(wc, wn, kr, r["strat"])
        bad = [k for k in ("sharpe", "ret", "expo", "tpy", "dd", "wr", "sharpe_next", "ret_next", "sharpe_h1", "sharpe_h2", "mera") if abs(got[k] - r[k]) > 1e-6]
        if bad:
            raise SystemExit(f"dd_port: {r['name']} не воспроизводит строку реестра ({bad}); реестр не меняется")
        out[r["name"]] = port_dd(wc)
    log(f"  dd_port круга 3 (веса 1/N): {len(out)} точек, прежние показатели воспроизведены")
    return out


def add_ddport_column(path, values):
    """Добавить в конец реестра столбец `dd_port`: заголовок и каждая строка получают `,значение` (пусто, если для имени значения нет); текст прежних столбцов не меняется.
    Повтор (столбец уже есть) — отказ."""
    raw = Path(path).read_bytes()
    lines = raw.split(b"\n")
    if not raw.endswith(b"\n") or lines[0].split(b",")[-1] == b"dd_port":
        raise SystemExit("реестр: столбец dd_port уже есть либо нет перевода строки в конце файла")
    out = [lines[0] + b",dd_port"]
    for ln in lines[1:-1]:
        name = next(csv.reader(io.StringIO(ln.decode("utf-8"))))[1]
        out.append(ln + b"," + (f"{values[name]:.10g}".encode() if name in values else b""))
    Path(path).write_bytes(b"\n".join(out) + b"\n")


def append_reestr4(df4, path=R.REESTR):
    """Дозапись круга 4 в конец файла (строки 1–548 не читаются и не переписываются); нужен столбец dd_port; повтор имени — отказ."""
    path = Path(path)
    old = pd.read_csv(path, usecols=["name", "num", "dd_port"])
    dup = set(old["name"]) & set(df4["name"])
    if dup:
        raise SystemExit(f"реестр: уже записаны {sorted(dup)[:3]}… (реестр только дополняется)")
    if list(df4["num"]) != list(range(len(old) + 1, len(old) + len(df4) + 1)):
        raise SystemExit("реестр: номера круга 4 должны идти подряд после последней строки")
    if not path.read_bytes().endswith(b"\n"):
        raise SystemExit("реестр: нет перевода строки в конце файла")
    df4[COLS4].to_csv(path, mode="a", header=False, index=False, float_format="%.10g")


def split4(df):
    """(круги 1–3, круг 4)."""
    k = df["krug"].fillna(1).astype(int) if "krug" in df else pd.Series(1, index=df.index)
    return df[k <= 3], df[k == 4]
