"""Т-004, Л26: раздел 5 `CEL_ITOG.md` — что дали элементы списка владельца и собственные идеи: по разработке (реестр, сравнение с базой точки) и по воротам (где открывалось).
Правило оценки объявлено в тексте раздела: «помогает» — Шарп выше базы у ≥ 2/3 сравнимых точек и медиана Δ Шарпа > 0; «не помогает» — выше базы у ≤ 1/3; иначе «смешанно»."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_itog_lib as L  # noqa: E402

OWNER, OWN = "список владельца", "своя идея"
# (элемент, источник, семейства реестра)
FAMS = [("Край сетки (короткие каналы, быстрые полосы) и 10-минутные бары", OWNER, ["A"]), ("Выходы: скользящий стоп, по времени, частичный, дополнительный канал", OWNER, ["B"]),
        ("Подтверждение входа: закрытия подряд, объём", OWNER, ["C"]), ("Длина скользящей средней в фильтре (50, 100 дней)", OWNER, ["D"]),
        ("Отбор: N сильнейших за 126 сессий; прибыльные на окне", OWNER, ["E"]), ("Вход на младшем таймфрейме по сигналу старшего", OWNER, ["F"]),
        ("Свои параметры у каждой бумаги (составная точка)", OWNER, ["G"]), ("Литературная точка без подбора (канал 55 / 20)", OWNER, ["H"]),
        ("Короткие только в медвежьем рынке (индекс ниже SMA 200)", OWNER, ["I"]), ("Абсолютный моментум против ставки; сочетание с короткими", OWN, ["J"]),
        ("Сочетания элементов круга 2 (выход по времени, прибыльные на окне)", OWNER, ["K"]), ("Окно и число бумаг отбора (N сильнейших, веса 1/N)", OWNER, ["M", "U"]),
        ("Двойной моментум (относительный + абсолютный против ставки)", OWN, ["N", "V"]), ("Отбор по результату самой стратегии за 252 сессии", OWNER, ["O"]),
        ("Отбор сильнейших + «прибыльные на окне»", OWNER, ["P"]), ("Недельный пересмотр отбора вместо месячного", OWN, ["Q", "Y"]),
        ("Смена стороны по состоянию рынка (длинные по сильным / короткие по слабым)", OWN, ["W", "AF:+sw"]), ("Деньги в медвежьем состоянии рынка", OWN, ["X", "AF:+cs"]),
        ("Параметры канала и полосы под отбором; вход на младшем ТФ под отбором", OWN, ["AA", "AB", "AC"]), ("Ансамбль окон отбора", OWN, ["AD"]),
        ("Ансамбль параметров стратегии", OWN, ["AE"]), ("Оба ансамбля сразу", OWN, ["AG"])]
PAIRS = [("Таймфрейм сигнала (D, H4, H1; длинные, без фильтра, круг 1)", OWNER, None), ("Короткие позиции без условий (круг 1)", OWNER, ("-LS-", "-L-")),
         ("Фильтр: свой долгий тренд (SMA 200 бумаги), круг 1", OWNER, ("-own", "-f0")), ("Фильтр: состояние рынка (индекс против SMA 200), круг 1", OWNER, ("-mkt", "-f0")),
         ("Выход по каналу вдвое короче (S3, M = N/2), круг 1", OWNER, ("MN2", "MN"))]


def family_mask(rr, fams):
    """Булева серия по имени точки: семейство из списка; запись «AF:+cs» — семейство AF, имя содержит «+cs» (AF смешивает смену стороны и деньги в медвежьем состоянии)."""
    m = pd.Series(False, index=rr.index)
    for x in fams:
        fam, _, sub = x.partition(":")
        m |= (rr["fam"] == fam) & (rr["name"].str.contains(sub, regex=False) if sub else True)
    return m


def verdict(share, med):
    return "помогает" if share >= 2 / 3 and med > 0 else ("не помогает" if share <= 1 / 3 else "смешанно")


def vs_base(g, rr):
    """Сравнение точек g с их базами (столбец `base`, база — строка реестра): (сравнимых, выше по Шарпу, медиана ΔШарпа, медиана Δдоходности, допущено, всего)."""
    ok = g["base"].isin(rr.index)
    h = g[ok]
    if not len(h):
        return len(g), 0, None, None, int(g["admitted"].sum())
    b = rr.loc[h["base"]]
    dsh, dret = h["sharpe"].to_numpy() - b["sharpe"].to_numpy(), h["ret"].to_numpy() - b["ret"].to_numpy()
    return len(g), int((dsh > 0).sum()), float(np.median(dsh)), float(np.median(dret)), int(g["admitted"].sum()), len(h)


def dev_text(g, rr):
    n, adm = len(g), int(g["admitted"].sum())
    t = vs_base(g, rr)
    if t[2] is None:
        return f"базы в реестре нет; медиана Шарпа {np.median(g['sharpe']):.3f}, допущено {adm} из {n} — сравнение с базой не определено"
    _, above, msh, mret, _, nb = t
    return f"{verdict(above / nb, msh)}: Шарп выше базы у {above} из {nb} сравнимых точек, медиана Δ Шарпа {msh:+.3f}, Δ доходности {mret:+.2f} п.п.; допущено {adm} из {n}"


def paired_text(rr, suffix):
    """Круг 1, точки «только длинные» (кроме сравниваемого суффикса) против партнёра с заменой: Шарп и доходность по парам."""
    c1 = rr[rr["krug"] == 1]
    src = [n for n in c1["name"] if suffix[0] in n and (suffix[0] != "MN2" or n.startswith("S3"))]
    pairs = [(n, n.replace(suffix[0], suffix[1])) for n in src if n.replace(suffix[0], suffix[1]) in c1.index]
    if not pairs:
        return "пар нет", set()
    a = c1.loc[[p[0] for p in pairs]]
    b = c1.loc[[p[1] for p in pairs]]
    d = a["sharpe"].to_numpy() - b["sharpe"].to_numpy()
    dr = a["ret"].to_numpy() - b["ret"].to_numpy()
    return (f"{verdict((d > 0).mean(), float(np.median(d)))}: Шарп выше пары без элемента у {int((d > 0).sum())} из {len(d)} пар, медиана Δ Шарпа {np.median(d):+.3f}, "
            f"Δ доходности {np.median(dr):+.2f} п.п."), set(src)


def tf_text(rr):
    c1 = rr[(rr["krug"] == 1) & (rr["sides"] == "L") & (rr["filt"] == "f0")]
    parts = []
    for s in ("S3", "S4"):
        for tf in ("D", "H4", "H1"):
            x = c1[(c1["strat"] == s) & (c1["tf"] == tf)]
            parts.append(f"{s} {tf}: медиана Шарпа {x['sharpe'].median():.3f} ({len(x)} точек)")
    return "; ".join(parts) + " — сравнение таймфреймов между собой, без базы"


def gate_text(rows, pred):
    out = []
    for r in rows:
        parts = [f"{s} {float(r[f'{s}_sharpe']):.3f}" for s in ("S3", "S4") if pred(r[s.lower()])]
        if parts:
            out.append(f"№ {r['num']}: " + ", ".join(parts))
    return "; ".join(out) if out else "не открывалось"


def nums_text(rr, mask):
    x = rr[mask]
    return f"{int(x['num'].min())}–{int(x['num'].max())} ({len(x)})" if len(x) else "—"


def rank_corr(rows, rr, s):
    """Ранговая связь Шарпа разработки (реестр) и Шарпа на воротах по различным открытым точкам стратегии `s` (как в разделе 2)."""
    seen = {}
    for r in rows:
        seen.setdefault(r[s.lower()], float(r[f"{s}_sharpe"]))
    return L.spearman([float(rr.loc[n, "sharpe"]) for n in seen], list(seen.values()))


def sec5(rows, dop, rr):
    out = ["## 5. Что дали элементы списка владельца и собственные идеи", "",
           "По разработке (05.01.2015 … 30.12.2021; цифры — потолок, подбор и счёт на одних данных): точка сравнивается со своей базой (столбец `base` реестра: та же точка без элемента); оценка — по "
           "объявленному правилу: «помогает» — Шарп выше базы у ≥ 2/3 сравнимых точек и медиана Δ Шарпа > 0; «не помогает» — у ≤ 1/3; иначе «смешанно». Для круга 1 база — пара без элемента "
           "(те же таймфрейм, параметры). По воротам — Шарп открытых точек из семейства (все открытия, где точка стратегии относится к семейству); ворота открывались не для каждого элемента. "
           "Номера — номера точек реестра (диапазон, число точек).", "",
           "| элемент | откуда | на разработке | на воротах (если открывалось) | номера точек |", "|---|---|---|---|---|"]
    c1 = rr["krug"] == 1
    for label, src, suffix in PAIRS:
        if suffix is None:
            dev, names = tf_text(rr), set(rr.index[c1])
        else:
            dev, names = paired_text(rr, suffix)
        out.append(f"| {label} | {src} | {dev} | {gate_text(rows, lambda n, ns=names: n in ns)} | {nums_text(rr, c1)} |")
    for label, src, fams in FAMS:
        mask = family_mask(rr, fams)
        out.append(f"| {label} | {src} | {dev_text(rr[mask], rr)} | {gate_text(rows, lambda n, m=mask: n in rr.index and bool(m[n]))} | {nums_text(rr, mask)} |")
    open_dm = [int(r["num"]) for r in rows if "+dm63" in r["s3"] and "+dm63" in r["s4"]]
    out += ["", f"Двойной моментум (точки V с окном моментума 63) — основа лучшего варианта (открытие {', '.join(map(str, open_dm))}). Строки круга 1 («только длинные» против «длинные и короткие» и т. д.) — "
            "сравнение внутри круга 1 по парам, не по базе.", "",
            "Оценки «помогает / не помогает / смешанно» в колонке «на разработке» относятся только к разработке; на воротах знак часто обратный (колонка «на воротах», раздел 2): ранговая связь "
            f"Шарпа разработки и Шарпа на воротах по открытым точкам — {rank_corr(rows, rr, 'S3'):.2f} у S3 и {rank_corr(rows, rr, 'S4'):.2f} у S4 (слабая: порядок точек по разработке на воротах почти не сохраняется).", ""]
    return out
