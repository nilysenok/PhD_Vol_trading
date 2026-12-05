"""K13: цели, отставания, мера, планка, «мало сделок» — точно по PRAVILA_2.md, раздел «Отставание, мера, планки».

Отставание показателя, %: Шарп, доходность, доля прибыльных — max(0, (цель − значение)/цель)·100; просадка (значения положительные, как у
`metriki_bumagi`) — max(0, (|значение| − |цель|)/|цель|)·100. Превышение цели в меру не входит. Мера = наибольшее из восьми отставаний.
Планка — высшая ступень, у которой выполнены её условия и всех предыдущих:
0 «нет» → 1 «Шарп обеих > 0,5» → 2 «Шарп обеих > 1,0» → 3 «мера ≤ 20 %» → 4 «мера ≤ 10 %» → 5 «мера ≤ 5 %» → 6 «все не хуже цели» (мера = 0).
Сравнения меры с порогами — с допуском EPS = 1e-9 процентных пункта (плавающая арифметика).
«Мало сделок»: у S1 или S2 меньше 50 сделок по всем бумагам за период оценки.
"""
CELI = {
    "S1": {"sharpe_izbytochnyj": 2.00, "dohodnost_pct": 4.3, "prosadka_pct": 6.0, "pribylnyh_pct": 57.1},
    "S2": {"sharpe_izbytochnyj": 1.98, "dohodnost_pct": 4.4, "prosadka_pct": 4.8, "pribylnyh_pct": 58.8},
}
KLYUCHI_MERY = ("sharpe_izbytochnyj", "dohodnost_pct", "prosadka_pct", "pribylnyh_pct")
MIN_SDELOK = 50
EPS = 1e-9          # допуск на плавающую арифметику при сравнении меры с порогами планок (мера на границе 20/10/5 % не должна «падать» на 1e-15)
NAZVANIYA_PLANOK = {0: "нет", 1: "Шарп обеих > 0,5", 2: "Шарп обеих > 1,0", 3: "мера <= 20%", 4: "мера <= 10%", 5: "мера <= 5%",
                    6: "все показатели не хуже цели"}


def otstavanie(klyuch, znachenie, cel):
    """Отставание в процентах (>= 0). Для просадки сравниваются модули."""
    if klyuch == "prosadka_pct":
        return max(0.0, (abs(znachenie) - abs(cel)) / abs(cel) * 100.0)
    return max(0.0, (cel - znachenie) / cel * 100.0)


def otstavaniya(shest_s1, shest_s2):
    """{(стратегия, ключ): отставание %} по четырём показателям с правилом."""
    return {(s, k): otstavanie(k, z[k], CELI[s][k]) for s, z in (("S1", shest_s1), ("S2", shest_s2)) for k in KLYUCHI_MERY}


def mera(otst):
    return max(otst.values())


def planka(shest_s1, shest_s2, m):
    """Ступень 0–6 по двум наборам показателей и мере m."""
    if not (shest_s1["sharpe_izbytochnyj"] > 0.5 and shest_s2["sharpe_izbytochnyj"] > 0.5):
        return 0
    if not (shest_s1["sharpe_izbytochnyj"] > 1.0 and shest_s2["sharpe_izbytochnyj"] > 1.0):
        return 1
    for stupen, por in ((3, 20.0), (4, 10.0), (5, 5.0)):
        if not m <= por + EPS:
            return stupen - 1
    return 6 if m <= EPS else 5


def malo_sdelok(n_s1, n_s2):
    return n_s1 < MIN_SDELOK or n_s2 < MIN_SDELOK


def ocenka(shest_s1, shest_s2, n_s1, n_s2):
    """(отставания, мера, планка, мало сделок)."""
    o = otstavaniya(shest_s1, shest_s2)
    m = mera(o)
    return o, m, planka(shest_s1, shest_s2, m), malo_sdelok(n_s1, n_s2)
