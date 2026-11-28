"""Р5-C7D, K7-6: расчёты Г5.2 и Г5.3 карточки `C7_CARD_h5.md` разд. 2 (ARH7 разд. 9) — свойства входов; QLIKE кандидатов не считается, отбора по R² нет.

Г5.2 — корреляции (Пирсон, пары без NaN, строки кадра C7 h5 dev) блоков CMP5, AGG5, LEV (и r^w справочно) с ln C^d, ln C^w, ln C^m ядра HAR-C (как Р-Г4 C6, `t4c6/h5_g.harc_x`) и с ℓ5;
      признак с |corr| > 0,95 с регрессором ядра — «не входит: дубль ядра».
Г5.3 — частный R² вне выборки ln(y/F⁰) сверх [a_i, ℓ5]: помесячная МНК по закрытым парам (t⁺ < D; эмбарго h = 5 сессий выполнено условием t⁺ < D: пара месяца D не делит с пулом ни цели, ни окна),
      активные месяцы (≥ 252 закрытых дат), свободные члены бумаг, x̃ стандартизованы по пулу бумаги. R² против базы = 1 − SSE/SSE(a_i + ℓ5).
Запуск: `python3 -m models_v2.gl3v.t4c7.g5` (печать) или `… --write` (заменяет в `T4/C7/G_h5.md` раздел с «## Г5.2» до конца файла; Г0 выше не трогается).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t1 import feat
from models_v2.gl3v.t4c7 import feat_h1 as FE, feat_h5 as F5, g1, inputs as I

DOC = I.ROOT / "docs/otchety/gl3v/T4/C7/G_h5.md"
MARK = "## Г5.2"
CORR_MAX = 0.95
HARC = ("lnC_d", "lnC_w", "lnC_m")


def harc_x(p: pd.DataFrame) -> pd.DataFrame:
    """ln C_d, ln C_w, ln C_m HAR-C (C = RV − J, J пропуск → 0, RV после `rv_pos`; окна d0, ln(clip 1e-10)); столбцы date, ticker сохранены."""
    c = feat.rv_pos(p)[0] - p["jump"].fillna(0.0)
    d, w, m = feat._win(p, c, 0)
    lg = lambda s: np.log(np.clip(s, 1e-10, None))
    return pd.DataFrame({"date": p["date"], "ticker": p["ticker"], "lnC_d": lg(d), "lnC_w": lg(w), "lnC_m": lg(m)})


def load() -> tuple:
    """(кадр C7 h5 dev, сырые блоки + ℓ5 + ln C ядра на его строках)."""
    fr = I.frame(5, "dev")
    K = I.keys(I.DEV_END, (5,))
    B = F5.blocks5(fr, FE.load_store(I.DEV_END), K[["date", "ticker", "rv"]], F5.load_parts("dev"), F5.closes(I.DEV_END))
    B["ell"] = fr["ell"].to_numpy()
    H = harc_x(data.load("dev", "diss", fill="median"))
    return fr, B.merge(H, on=["date", "ticker"], how="left", validate="one_to_one").set_axis(B.index)


def corr_table(B: pd.DataFrame, names: tuple) -> pd.DataFrame:
    """Корреляции признаков (строки) с ln C^d, ln C^w, ln C^m и ℓ5 (столбцы)."""
    return pd.DataFrame({h: {x: B[x].corr(B[h]) for x in names} for h in (*HARC, "ell")})


def dup_core(cr: pd.DataFrame, thr: float = CORR_MAX) -> list:
    """Признаки с |corr| > thr с регрессором ядра (ln C^d, ln C^w, ln C^m)."""
    return [x for x in cr.index if (cr.loc[x, list(HARC)].abs() > thr).any()]


def prep(fr: pd.DataFrame, B: pd.DataFrame, cols: tuple) -> dict:
    """Массивы помесячного прохода: X = [ℓ, cols…], y = ln(y/F⁰), коды бумаг, год·100 + месяц, t⁺, даты."""
    return {"X": np.column_stack([fr["ell"].to_numpy(float), B[list(cols)].to_numpy(float)]), "y": np.log(fr["y"].to_numpy(float)) - fr["lk"].to_numpy(float),
            "tk": pd.factorize(fr["ticker"], sort=True)[0], "ym": (fr["date"].dt.year * 100 + fr["date"].dt.month).to_numpy(), "tp": fr["tp"].to_numpy(),
            "dt": fr["date"].to_numpy()}


def month_sse(A: dict, D: pd.Timestamp, V: dict, n_std: int, min_pool: int = I.MIN_POOL):
    """(SSE по наборам, строк месяца) или None при < `min_pool` закрытых датах пула. Пул — пары с t⁺ < D; μ, s первых `n_std` блоков — по пулу бумаги; прогноз — строки месяца D."""
    pool = A["tp"] < np.datetime64(D)
    tk, nt = A["tk"], int(A["tk"].max()) + 1
    if len(np.unique(A["dt"][pool])) < min_pool:
        return None
    te = np.flatnonzero((A["ym"] == D.year * 100 + D.month) & (np.bincount(tk[pool], minlength=nt)[tk] > 0))
    Z = np.column_stack([A["X"][:, 0], FE.standardize(A["X"][:, 1:], tk, pool, n_std)])
    out = {}
    for k, cols in V.items():
        p = g1.ols_fe(Z[pool][:, cols], A["y"][pool], tk[pool], Z[te][:, cols], tk[te], nt)
        out[k] = float(((A["y"][te] - p) ** 2).sum())
    return out, len(te)


def partial_r2(fr: pd.DataFrame, B: pd.DataFrame, cols: tuple, V: dict, n_std: int) -> pd.DataFrame:
    """Таблица SSE и R² по наборам V, сумма `month_sse` по активным месяцам; атрибуты n (строк), months."""
    A = prep(fr, B, cols)
    sse, n, nm = {k: 0.0 for k in V}, 0, 0
    for D in I.month_starts(fr["date"]):
        r = month_sse(A, D, V, n_std)
        if r is not None:
            sse, n, nm = {k: sse[k] + r[0][k] for k in V}, n + r[1], nm + 1
    t = pd.DataFrame({"SSE": sse})
    t["R² против базы"] = 1.0 - t["SSE"] / t.loc["a_i + ℓ (база)", "SSE"]
    t["R² против a_i"] = 1.0 - t["SSE"] / t.loc["только a_i", "SSE"]
    t.attrs = {"n": n, "months": nm}
    return t


def variants(cols: tuple, blocks: dict, keep: tuple | None = None) -> dict:
    """Наборы столбцов (индексы в [ℓ, cols…]): ноль, база [ℓ], по блокам, все; при `keep` — ещё «оставшиеся после Г5.2»."""
    ix = {c: 1 + i for i, c in enumerate(cols)}
    V = {"только a_i": [], "a_i + ℓ (база)": [0]}
    V.update({f"+ {b}": [0] + [ix[c] for c in cs] for b, cs in blocks.items()})
    V["+ все блоки"] = list(range(1 + len(cols)))
    if keep is not None:
        V["+ оставшиеся после Г5.2"] = [0] + [ix[c] for b, cs in blocks.items() if b in keep for c in cs]
    return V


def render() -> str:
    fr, B = load()
    names = F5.COLS5
    cr = corr_table(B, names)
    drop = dup_core(cr)
    keep = tuple(b for b, cs in F5.BLOCKS5.items() if not set(cs) & set(drop))
    nan = B[list(names)].isna().mean().rename("доля NaN (до NaN → 0)").to_frame()
    V = variants(names, F5.BLOCKS5, keep)
    V["+ CMP5, AGG5, LEV без r (Г5.3 карточки)"] = [0] + [1 + names.index(c) for b in ("CMP5", "AGG5", "LEV") for c in F5.BLOCKS5[b]]
    t = partial_r2(fr, B, names, V, n_std=len(names) - 1)
    out = [f"{MARK} — корреляции блоков с регрессорами ядра HAR-C и ℓ5 (dev, {len(fr)} строк кадра C7 h5; Пирсон, пары без NaN, сырые значения)", "",
           *g1.md(cr.round(3).rename_axis("признак"), "{:.3f}"), "",
           f"Наибольший |corr| с ln C: {cr[list(HARC)].abs().max().max():.3f} ({cr[list(HARC)].abs().stack().idxmax()}). Порог 0,95 → «не входит: дубль ядра»: {', '.join(drop) or 'нет'}.", "",
           "Доля NaN блоков на строках кадра (NaN → 0 в стандартизованной шкале, Д4):", "", *g1.md(nan.rename_axis("признак"), "{:.4f}"), "",
           f"## Г5.3 — частный R² вне выборки (помесячная МНК по закрытым парам t⁺ < D, {t.attrs['months']} активных месяцев, {t.attrs['n']} строк)", "",
           "Оставшиеся блоки: " + (", ".join(keep) or "нет") + ".", "", *g1.md(t.rename_axis("набор"), "{:.6f}"), "",
           "Ожидание (ARH7 7.2): Δ % ≈ 100·R²; это только ожидание, отбора по R² нет. «+ CMP5» = набор LIN.cp (ℓ5 и состав RV).",
           "↺ Г5.3 читает y до регистрации пары `T4C7H5.G`: лист по заданию «без регистрации»; регистрирует лист K7-10 (№ 174). N реестра не менялся."]
    return "\n".join(out)


def write(doc, text: str, mark: str = MARK) -> None:
    """Заменяет в `doc` всё от `mark` до конца файла на `text` (чужие разделы выше не трогаются); при отсутствии `mark` — дописывает."""
    old = doc.read_text(encoding="utf-8")
    head = old.split(mark)[0].rstrip() + "\n\n" if mark in old else old.rstrip() + "\n\n"
    doc.write_text(head + text + "\n", encoding="utf-8")


def main(argv: list) -> None:
    text = render()
    if "--write" in argv:
        write(DOC, text)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1:])
