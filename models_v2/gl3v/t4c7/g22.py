"""Р5-C7D, K7-6: расчёт Г22.1 карточки `C7_CARD_h22.md` разд. 2 (ARH7 разд. 9) — свойства входов; QLIKE кандидатов не считается, отбора по R² нет.

Г22.1 (а) — частный R² вне выборки ln(y/F⁰) на ẽr^m, x̃Ws^m, x_s сверх [a_i, ℓ22] (метод и допущения — `g5`: помесячная МНК по закрытым парам t⁺ < D; эмбарго 22 сессии выполнено условием t⁺ < D).
(б) — число независимых эпизодов y/F⁰ > c_T в пуле бумаги (REK1 4.7): c_T — квантиль 0,99 отношения y/F⁰ по закрытым парам пула бумаги; превышения, у которых t⁺ идут не дальше h = 22 сессий
друг от друга (сессии — строки кадра бумаги), — один эпизод. Печатается по месяцам D (первый активный, начало каждого следующего года, последний); обрезка ρ_κ остаётся по процедуре.
Запуск: `python3 -m models_v2.gl3v.t4c7.g22` (печать) или `… --write` (заменяет в `T4/C7/G_h22.md` раздел с «## Г22.1» до конца файла).
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.t4c7 import feat_h1 as FE, feat_h5 as F5, feat_h22 as F22, g1, g5, inputs as I

DOC = I.ROOT / "docs/otchety/gl3v/T4/C7/G_h22.md"
MARK = "## Г22.1"
H, Q_CLIP, MIN_EP = 22, 0.99, 5


def episodes(pos: np.ndarray, gap: int = H) -> int:
    """Число эпизодов среди целочисленных позиций превышений (сессии бумаги): новый эпизод — разрыв больше `gap` сессий."""
    p = np.sort(np.asarray(pos, int))
    return 0 if len(p) == 0 else 1 + int((np.diff(p) > gap).sum())


def pool_episodes(fr: pd.DataFrame, D: pd.Timestamp, q: float = Q_CLIP, gap: int = H) -> pd.DataFrame:
    """По бумагам пула месяца D (пары с t⁺ < D): c_T, число превышений y/F⁰ > c_T и эпизодов."""
    rows = []
    for t, g in fr[fr["tp"] < D].groupby("ticker", sort=True):
        g = g.sort_values("tp")
        r = g["y"].to_numpy(float) / np.exp(g["lk"].to_numpy(float))
        cT = float(np.quantile(r, q))
        hit = np.flatnonzero(r > cT)
        rows.append({"ticker": t, "пар": len(g), "c_T": cT, "превышений": len(hit), "эпизодов": episodes(hit, gap)})
    return pd.DataFrame(rows)


def months_to_show(fr: pd.DataFrame) -> list:
    """Первый активный D, первые торговые дни следующих годов и последний D кадра."""
    pt = I.pool_table(fr)
    act = pt[pt["active"]]["D"]
    ds = [act.iloc[0]] + [act[act.dt.year == y].iloc[0] for y in sorted(set(act.dt.year))[1:]] + [pt["D"].iloc[-1]]
    return list(dict.fromkeys(ds))


def episode_table(fr: pd.DataFrame) -> pd.DataFrame:
    """По выбранным D: медиана, минимум, максимум эпизодов по 17 бумагам, число бумаг с эпизодов < 5 и медиана превышений."""
    out = []
    for D in months_to_show(fr):
        e = pool_episodes(fr, D)
        out.append({"D": D.date(), "бумаг": len(e), "медиана превышений": float(e["превышений"].median()), "эпизодов: медиана": float(e["эпизодов"].median()),
                    "min": int(e["эпизодов"].min()), "max": int(e["эпизодов"].max()), "бумаг с эпизодов < 5": int((e["эпизодов"] < MIN_EP).sum())})
    return pd.DataFrame(out).set_index("D")


def load() -> tuple:
    fr = I.frame(22, "dev")
    B = F22.blocks22(fr, FE.load_store(I.DEV_END), F5.load_parts("dev"))
    B["ell"] = fr["ell"].to_numpy()
    return fr, B


def render() -> str:
    fr, B = load()
    cols = F22.COLS22
    nan = B[list(cols)].isna().mean().rename("доля NaN (до NaN → 0)").to_frame()
    t = g5.partial_r2(fr, B, cols, g5.variants(cols, F22.BLOCKS22), n_std=len(cols))
    ep = episode_table(fr)
    med = float(ep["эпизодов: медиана"].iloc[-1])
    out = [f"{MARK} (а) — частный R² вне выборки (dev, помесячная МНК по закрытым парам t⁺ < D, {t.attrs['months']} активных месяцев, {t.attrs['n']} строк кадра C7 h22)", "",
           "Доля NaN блоков на строках кадра (NaN → 0 в стандартизованной шкале, Д4):", "", *g1.md(nan.rename_axis("признак"), "{:.4f}"), "",
           *g1.md(t.rename_axis("набор"), "{:.6f}"), "",
           "Ожидание (ARH7 7.2): Δ % ≈ 100·R²; это только ожидание, отбора по R² нет. Мощность h22 недостаточна и без этого расчёта (карточка, шапка).", "",
           f"## Г22.1 (б) — независимые эпизоды y/F⁰ > c_T (c_T = Q{Q_CLIP}, эпизод — превышения не дальше {H} сессий друг от друга; пул — пары с t⁺ < D)", "",
           *g1.md(ep, "{:g}"), "",
           f"На последнем D медиана эпизодов по бумагам {med:.1f}: " + ("ниже 5 — печатается, обрезка ρ_κ остаётся по процедуре." if med < MIN_EP else "не ниже 5."),
           "↺ Г22.1 читает y до регистрации пары `T4C7H22.G`: лист по заданию «без регистрации»; регистрирует лист K7-10 (№ 174). N реестра не менялся."]
    return "\n".join(out)


def main(argv: list) -> None:
    text = render()
    if "--write" in argv:
        g5.write(DOC, text, MARK)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1:])
