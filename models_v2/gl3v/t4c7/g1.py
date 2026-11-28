"""Р5-C7A, K7-4: расчёты Г1.1–Г1.3 карточки `C7_CARD_h1.md` разд. 2 (ARH7 разд. 9) — свойства входов; QLIKE кандидатов не считается, отбора по R² нет.

Г1.1 — корреляции ẽr (xD), z2, z3, z1, xWs, ln(BV/RV), ℓ, r на dev, в пуле и по бумагам; блок с |corr| > 0,9 с блоком более высокого приоритета (ER > CMP > ROB > SUR, по оставшимся) — «не входит: дубль».
Г1.2 — доля дней dev без xWs по 17 бумагам (кадр C7 и склад) и граничные θ фильтра W1-A по годам (`wa_filt.fit`, θ года Y — по сессиям < 01.01.Y, как в `c1_m10.filter_states`);
      > 20 % у ≥ 5 бумаг — ROB «не входит: покрытие».
Г1.3 — частный R² вне выборки: помесячная МНК по закрытым парам (t⁺ < D, активные месяцы ≥ 252 дат), свободные члены бумаг, зависимая ln(y/F⁰); x̃ стандартизованы по пулу бумаги.
Запуск: `python3 -m models_v2.gl3v.t4c7.g1` (печать) или `… --write` (пишет `docs/otchety/gl3v/T4/C7/G_h1.md`; Г0 — `g0.render`).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data
from models_v2.gl3v.t4 import c1_m10 as M
from models_v2.gl3v.t4c7 import feat_h1 as FE, g0, inputs as I
from models_v2.s18 import wa_filt as WF

DOC = I.ROOT / "docs/otchety/gl3v/T4/C7/G_h1.md"
BLOCKS = {"ER": ("er",), "CMP": ("z2", "z3"), "ROB": ("ws",), "SUR": ("z1",)}
PRIO = ("ER", "CMP", "ROB", "SUR")
VARS = ("er", "z2", "z3", "z1", "ws", "lnbv", "ell", "r")
CORR_MAX, COVER_MAX, COVER_N, TOL = 0.9, 0.20, 5, 1e-3
THETA = ("ω", "φ", "κ", "ν", "φ_N")
PREAMBLE = """# G_h1 — расчёты Г0 и Г1.1–Г1.3 карточки C7 h = 1 (лист Р5-C7A, kodir, 29.11.2026)

Статус: диагностика входов на dev (даты и t⁺ ≤ 2021-12-31, основа решений (71)). QLIKE кандидатов не считался; отбора по R² нет (R² задаёт только ожидание). Файл пишет
`python3 -m models_v2.gl3v.t4c7.g1 --write`; числа не вписаны рукой. Пути — от корня репозитория.

↺ Г1.3 читает y (цель) до регистрации пары `T4C7H1.G`: лист по заданию «без регистрации»; пару регистрирует лист K7-10 (№ 174) и фиксирует, что Г считалась до неё. N реестра не менялся.
↺ Г1.2 (θ фильтра W1-A) пересчитывает θ года Y по сессиям < 01.01.Y через `c1_m10.day_table`; функция читает бары склада ≤ 2025-12-31 (`c1_m10.END`) целиком, но `wa_filt.fit` бары сессий ≥ s_end не читает,
решения принимаются только по Y = 2017…2021.

"""


def load() -> tuple:
    """(кадр C7 h1 dev, сырые блоки + ln(BV/RV) на его строках). RV, BV — панель шкалы О (≤ 2021-12-31)."""
    fr = I.frame(1, "dev")
    K = I.keys(I.DEV_END, (1,))
    B = FE.blocks(fr, FE.load_store(I.DEV_END), K[["date", "ticker", "rv"]])
    bv = fr[["ticker", "date"]].merge(K[["ticker", "date", "bv", "rv"]], on=["ticker", "date"], how="left")
    B["lnbv"] = np.log(np.clip(bv["bv"].to_numpy(float), 1e-12, None) / bv["rv"].to_numpy(float))
    B["ell"] = fr["ell"].to_numpy()
    return fr, B


def corr_pooled(B: pd.DataFrame) -> pd.DataFrame:
    return B[list(VARS)].corr()


def corr_by_ticker(B: pd.DataFrame) -> dict:
    """По бумагам для каждой пары: медиана, минимум, максимум и число бумаг с |corr| > 0,9."""
    cs = np.stack([g[list(VARS)].corr().to_numpy() for _, g in B.groupby("ticker")])
    return {"med": np.nanmedian(cs, 0), "min": np.nanmin(cs, 0), "max": np.nanmax(cs, 0), "n90": (np.abs(cs) > CORR_MAX).sum(0)}


def duplicates(C: pd.DataFrame, thr: float = CORR_MAX) -> dict:
    """{блок: причина или ''}: блок снимается, если |corr| > thr с любой переменной оставшегося блока более высокого приоритета."""
    kept, out = [], {}
    for b in PRIO:
        hit = [(v, k, float(C.loc[v, k])) for v in BLOCKS[b] for kb in kept for k in BLOCKS[kb] if abs(C.loc[v, k]) > thr]
        out[b] = "" if not hit else "не входит: дубль (" + "; ".join(f"corr({v},{k}) = {c:.3f}" for v, k, c in hit) + ")"
        if not hit:
            kept.append(b)
    return out


def coverage(fr: pd.DataFrame, B: pd.DataFrame) -> pd.DataFrame:
    """Доля строк кадра без xWs по бумагам и по годам; условие карточки — > 20 % у ≥ 5 бумаг."""
    bad = B["ws"].isna()
    t = bad.groupby(fr["ticker"]).mean().rename("доля без xWs").to_frame()
    return t.join(bad.groupby([fr["ticker"], fr["date"].dt.year]).mean().unstack().add_prefix("y"))


def cover_verdict(cov: pd.DataFrame) -> tuple:
    n = int((cov["доля без xWs"] > COVER_MAX).sum())
    return n < COVER_N, n


def theta_bounds(tickers=data.TICKERS, years=range(2017, 2022)) -> pd.DataFrame:
    """θ фильтра W1-A по (бумага, год): параметры, число бумаголет у границы. Склад дней — `c1_m10.day_table`; θ года Y — по сессиям < 01.01.Y."""
    rows = []
    for k, t in enumerate(tickers):
        tab, inp = M.day_table(t, k)
        d = pd.DatetimeIndex(tab["date"])
        for Y in years:
            s_end = int((d < pd.Timestamp(Y, 1, 1)).sum())
            try:
                th, _ = WF.fit(inp["a"], inp["lm"], inp["start"], inp["reset"], s_end)
            except ValueError:
                rows.append({"ticker": t, "год": Y, "нет подгонки": True, **{n: np.nan for n in THETA}, "граница": ""})
                continue
            hit = [n for n, x, (lo, hi) in zip(THETA, th, WF.BOUNDS) if min(abs(x - lo), abs(x - hi)) <= TOL * (hi - lo)]
            rows.append({"ticker": t, "год": Y, "нет подгонки": False, **dict(zip(THETA, th)), "граница": ",".join(hit)})
    return pd.DataFrame(rows)


def ols_fe(Xp, yp, tp_, Xm, tm, nt: int) -> np.ndarray:
    """МНК со свободным членом на бумагу (внутри-преобразование): прогноз для строк (Xm, tm); бумаги без строк пула — NaN."""
    cnt = np.bincount(tp_, minlength=nt).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        my = np.bincount(tp_, weights=yp, minlength=nt) / cnt
        if Xp.shape[1] == 0:
            return my[tm]
        mx = np.stack([np.bincount(tp_, weights=Xp[:, j], minlength=nt) / cnt for j in range(Xp.shape[1])], 1)
    beta = np.linalg.lstsq(Xp - mx[tp_], yp - my[tp_], rcond=None)[0]
    with np.errstate(all="ignore"):  # numpy/Accelerate (macOS) шлёт ложные FP-предупреждения из matmul на конечных входах; конечность результата проверяется ниже
        out = my[tm] + (Xm - mx[tm]) @ beta
    if np.isfinite(Xm).all() and not np.isfinite(out).all():
        raise FloatingPointError("прогноз МНК не конечен при конечных входах")
    return out


def variants(keep: tuple) -> dict:
    """Наборы столбцов (индексы в [ℓ, er, z2, z3, z1, ws, rt]): ноль, база [ℓ], по блокам, все, после снятия по Г1.1–Г1.2."""
    ix = {"ER": [1], "CMP": [2, 3], "SUR": [4], "ROB": [5], "r": [6]}
    out = {"только a_i": [], "a_i + ℓ (база)": [0]}
    out.update({f"+ {b}": [0] + c for b, c in ix.items()})
    out["+ все блоки"] = list(range(7))
    out["+ оставшиеся после снятия"] = [0] + [j for b in (*PRIO, "r") for j in ix[b] if b == "r" or b in keep]
    return out


def prep(fr: pd.DataFrame, B: pd.DataFrame) -> dict:
    """Массивы для помесячного прохода: X = [ℓ, блоки по `FE.COLS`], y = ln(y/F⁰), коды бумаг, год·100 + месяц, t⁺, даты."""
    return {"X": np.column_stack([fr["ell"].to_numpy(float), B[list(FE.COLS)].to_numpy(float)]), "y": np.log(fr["y"].to_numpy(float)) - fr["lk"].to_numpy(float),
            "tk": pd.factorize(fr["ticker"], sort=True)[0], "ym": (fr["date"].dt.year * 100 + fr["date"].dt.month).to_numpy(), "tp": fr["tp"].to_numpy(),
            "dt": fr["date"].to_numpy()}


def month_sse(A: dict, D: pd.Timestamp, V: dict, min_pool: int = I.MIN_POOL):
    """(SSE по наборам, число строк месяца D) или None, если закрытых дат пула < `min_pool`. Пул — пары с t⁺ < D (строго); μ, s блоков — по пулу бумаги; прогнозируются строки с датой в месяце D."""
    pool = A["tp"] < np.datetime64(D)
    tk, nt = A["tk"], int(A["tk"].max()) + 1
    if len(np.unique(A["dt"][pool])) < min_pool:
        return None
    te = np.flatnonzero((A["ym"] == D.year * 100 + D.month) & (np.bincount(tk[pool], minlength=nt)[tk] > 0))  # бумаги без закрытых пар пула пропускаются
    Z = np.column_stack([A["X"][:, 0], FE.standardize(A["X"][:, 1:], tk, pool)])
    out = {}
    for k, cols in V.items():
        p = ols_fe(Z[pool][:, cols], A["y"][pool], tk[pool], Z[te][:, cols], tk[te], nt)
        out[k] = float(((A["y"][te] - p) ** 2).sum())
    return out, len(te)


def partial_r2(fr: pd.DataFrame, B: pd.DataFrame, keep: tuple = PRIO) -> tuple:
    """(таблица SSE и R² по наборам, число активных месяцев) — сумма `month_sse` по месяцам кадра."""
    A, V = prep(fr, B), variants(keep)
    sse, n, nm = {k: 0.0 for k in V}, 0, 0
    for D in I.month_starts(fr["date"]):
        r = month_sse(A, D, V)
        if r is not None:
            sse = {k: sse[k] + r[0][k] for k in V}
            n, nm = n + r[1], nm + 1
    t = pd.DataFrame({"SSE": sse})
    t["R² против базы"] = 1.0 - t["SSE"] / t.loc["a_i + ℓ (база)", "SSE"]
    t["R² против a_i"] = 1.0 - t["SSE"] / t.loc["только a_i", "SSE"]
    t.attrs = {"n": n, "months": nm}
    return t, nm


def md(df: pd.DataFrame, fmt: str = "{:.4f}") -> list:
    head = ["|" + "|".join([df.index.name or ""] + [str(c) for c in df.columns]) + "|", "|" + "---|" * (len(df.columns) + 1)]
    return head + ["| " + " | ".join([str(i)] + [("" if pd.isna(v) else fmt.format(v) if isinstance(v, float) else str(v)) for v in r]) + " |" for i, r in df.iterrows()]


def render(th: pd.DataFrame | None = None) -> str:
    fr, B = load()
    C, pt = corr_pooled(B), corr_by_ticker(B)
    dup = duplicates(C)
    cov = coverage(fr, B)
    ok_cov, n_cov = cover_verdict(cov)
    out = [f"## Г1.1 — корреляции (dev, {len(fr)} строк кадра C7; в пуле, парами без NaN)", ""]
    out += md(C.round(3).rename_axis("")) + ["", "По бумагам (медиана / min / max / бумаг с |corr| > 0,9) для пар блоков:", "", "| пара | медиана | min | max | бумаг > 0,9 |", "|---|---|---|---|---|"]
    ix = {v: i for i, v in enumerate(VARS)}
    for a, b in (("er", "z2"), ("er", "z3"), ("er", "z1"), ("er", "ws"), ("z2", "z3"), ("z2", "z1"), ("z3", "z1"), ("ws", "lnbv"), ("ws", "z1"), ("ell", "z1"), ("ell", "r")):
        i, j = ix[a], ix[b]
        out.append(f"| {a} – {b} | {pt['med'][i, j]:.3f} | {pt['min'][i, j]:.3f} | {pt['max'][i, j]:.3f} | {int(pt['n90'][i, j])} |")
    out += ["", "Решение по дублю (приоритет ER > CMP > ROB > SUR, порог 0,9 в пуле):", ""] + [f"- {b}: {v or 'входит'}" for b, v in dup.items()]
    out += ["", f"Отдельно (❓ REK2): corr(xD, z2) = {C.loc['er', 'z2']:.3f}; corr(xWs, ln(BV/RV)) = {C.loc['ws', 'lnbv']:.3f}; corr(xD, xWs) = {C.loc['er', 'ws']:.3f}. "
            "BV — панель шкалы О (столбец `bv`), поэтому ln(1 − J/RV) не нужен.", "", "## Г1.2 — покрытие xWs", ""]
    out += md(cov.rename_axis("ticker"), "{:.3f}") + ["", f"Бумаг с долей дней без xWs > 20 %: {n_cov} (порог ≥ 5) → ROB {'входит' if ok_cov else 'не входит: покрытие'}."]
    if th is not None:
        b = th[~th["нет подгонки"]]
        nb = int((b["граница"] != "").sum())
        out += ["", f"θ фильтра W1-A: {len(b)} бумаголет с подгонкой из {len(th)}, у границы хотя бы один параметр — {nb} ({nb / max(len(b), 1):.1%}); без подгонки — {int(th['нет подгонки'].sum())}.", "",
                "| параметр | бумаголет у границы |", "|---|---|"] + [f"| {n} | {int(b['граница'].str.split(',').apply(lambda s, n=n: n in s).sum())} |" for n in THETA]
    keep = tuple(b for b in PRIO if not dup[b] and (b != "ROB" or ok_cov))
    t, nm = partial_r2(fr, B, keep)
    out += ["", f"## Г1.3 — частный R² вне выборки (помесячная МНК по закрытым парам, {nm} активных месяцев, {t.attrs['n']} строк)", "", "Оставшиеся блоки: " + (", ".join(keep) or "нет") + " + r.", ""]
    out += md(t.rename_axis("набор"), "{:.6f}") + ["", "Ожидание (ARH7 7.2): Δ % ≈ 100·R²; это только ожидание, отбора по R² нет."]
    return "\n".join(out)


def main(argv: list) -> None:
    th = theta_bounds() if "--theta" in argv or "--write" in argv else None
    text = render(th)
    if "--write" in argv:
        DOC.write_text(PREAMBLE + g0.render(1).replace("Г0, h = 1", "## Г0, h = 1") + "\n\n" + text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1:])
