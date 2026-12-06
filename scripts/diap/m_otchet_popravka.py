"""M10b: поправка на число попыток (раздел 10 отчёта и блок «что следует для подхода A» итога) — одно место расчёта: ожидаемый максимум
Шарпа из N независимых попыток при нулевом истинном Шарпе и вероятность получить наблюдаемый Шарп. Нормальное приближение, длина периода —
по числу дат `l6_po_godam.csv` / 252. Оценка сверху по числу попыток: варианты зависимы."""
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m_otchet_chtenie as C  # noqa: E402
import m_otchet_pravilo as P  # noqa: E402

EULER = 0.5772156649015329
DNEJ_V_GODU = 252


def ozhidaemyj_maksimum(n, t_let):
    """(σ, E[max]): ожидаемый максимум n независимых оценок годового Шарпа при истинном нуле, σ = 1/√T лет."""
    nd = statistics.NormalDist()
    sig = math.sqrt(1.0 / t_let)
    return sig, sig * ((1 - EULER) * nd.inv_cdf(1 - 1 / n) + EULER * nd.inv_cdf(1 - 1 / (n * math.e)))


def verojatnost(nabl, sig, n):
    """Вероятность получить Шарп не ниже `nabl` хотя бы у одной из n попыток при нулевом истинном Шарпе."""
    return 1 - statistics.NormalDist().cdf(nabl / sig) ** n


def t_let(ctx):
    """Длина периода оценки в «годах» по 252 дня; нет `l6_po_godam.csv` — None."""
    rows = ctx.csv("l6_po_godam.csv")
    if not rows:
        return None
    dn = sum(int(r["dnej"]) for r in rows if r["strategiya"] == "S5" and r["god"] <= "2025")
    return dn / DNEJ_V_GODU if dn else None


def stroki(ctx):
    """По стратегиям: {s, n, n_raz, luch (лучший честный непустой вариант или None), nabl, sig, em, vyshe, pr, pr_raz}; нет реестра или длины
    периода — None."""
    pop, T = C.popytki(ctx), t_let(ctx)
    if pop is None or not T:
        return None
    res = []
    for s in C.STRATEGII:
        n, n_raz = pop["chestnyh"][s], pop["razlichnyh"][s]
        godnye = P.godnye(C.varianty(ctx), s)
        if not godnye:
            res.append({"s": s, "n": n, "n_raz": n_raz, "luch": None})
            continue
        luch = max(godnye, key=lambda v: (v["pokaz"]["sharpe_ew"], -v["krug"], -v["nomer"]))
        sig, em = ozhidaemyj_maksimum(n, T)
        nabl = float(luch["pokaz"]["sharpe_ew"])
        res.append({"s": s, "n": n, "n_raz": n_raz, "luch": luch, "nabl": nabl, "sig": sig, "em": em, "vyshe": nabl > em,
                    "pr": verojatnost(nabl, sig, n), "pr_raz": verojatnost(nabl, sig, n_raz), "T": T})
    return res
