"""K59: общее для тестов `test_kontr_pr_k59_*` — синтетика `ves.tormoz`, `razryv_otkr.otrasl_odin`, `razryv_otkr.vchera_obem` (10-минутные бары руками, помощники K28, K49, K51, K56, K57). Сети и настоящих данных нет.

Тормоз: 17 бумаг, история `T49.HIST20`, дни по плану `kontr_pr_k56.seriya` (`L` — длинная сделка, результат −2 · комиссия на единицу веса; `W` — цель на баре 1, прибыль). Комиссия `COMM` = 2⁻⁹ (степень двойки:
суммы убытков и порог «≥» считаются без округления). У всех бумаг сделки одинаковы: ряд одной бумаги — `nety`, просадка стратегии П = (число торгующих бумаг / 17) · просадка одной (среднее по 17 бумагам).
`ozhidaemye` — независимый ответ (цикл по дням, без numpy): вес дня по ряду, который ведётся по весам прошлых дней.
Отрасль и вчерашний объём: `dni17` и `istochnik` из `kontr_pr_k51` (история `HIST20`, день D = 24, σ20 = `T49.SIGMA20`; бумага с z = −s открывается в `T49.otkr(s)`).
"""
import kontr_pr_k28 as K
import kontr_pr_k49 as T49
import kontr_pr_k51 as T
import kontr_pr_k56 as H56
from moex_volatility.kontr.pravila import razryv_otkr

BUMAGI = T.BUMAGI
COMM = 2.0 ** -9
NB = K.NB
D0 = H56.D0


def ves_t(d, q, mnozhitel=1.0, **kw):
    """Словарь `ves` с тормозом (kw — прочие ключи: `posle`, `po_sigme`)."""
    return {"mnozhitel": mnozhitel, "tormoz": {"prosadka": d, "koef": q}, **kw}


def plan_n(plan, n=5):
    """План, одинаковый у первых n бумаг (у остальных сигнала нет)."""
    return {t: list(plan) for t in BUMAGI[:n]}


def baru(dni, p, comm=COMM, es=(0, 1), modul=razryv_otkr, pa_pb=None):
    """(pos, gro, kom, sdel) блока по 17 бумагам dni; pa_pb — границы периода показателей ({тикер: (a, b)}; по умолчанию весь ряд)."""
    ist = T.istochnik(dni)
    n = max(ist.ryad("10m", "osnovnaya", t, False, "osnovnaya").n for t in BUMAGI)
    return modul.baru(ist, "S1", p, es, BUMAGI, comm, 0, False, "osnovnaya", pa_pb or {t: (0, n) for t in BUMAGI})


def vesa(x, e, t, comm=COMM, mn=1.0):
    """Веса сделок бумаги t по исполнению e (по комиссии строки сделки: kom / (2 · comm · mn))."""
    return [round(float(r[3]) / (2 * comm * mn), 9) for r in H56.stroki(x, e, t)]


def nety(x, e, t):
    """Результат каждой сделки бумаги t по исполнению e (доход минус комиссия) — из прогона без тормоза это результат на единицу веса."""
    return [float(r[2]) - float(r[3]) for r in H56.stroki(x, e, t)]


def ozhidaemye(nets, d, q, chislo=5, bumag=17, baza=None):
    """Независимый ответ: nets — результаты сделок одной бумаги на единицу веса по торговым дням подряд (на каждый торговый день одна сделка на торгующую бумагу, до первого дня идут дни без сделок),
    d — порог П в процентах, q — множитель; chislo торгующих бумаг из bumag; baza — базовые веса дней (`posle`), по умолчанию 1. Возвращает (веса дней, П на закрытие предыдущего дня в процентах).
    Ряд — накопленная сумма, пик берётся и по дням без сделок до первой (значение 0)."""
    cum = peak = 0.0
    ves, pp = [], []
    for i, n in enumerate(nets):
        p = 100.0 * (peak - cum) * chislo / bumag
        w = (1.0 if baza is None else baza[i]) * (q if p >= d else 1.0)
        ves.append(w)
        pp.append(p)
        cum += w * n
        peak = max(peak, cum)
    return ves, pp


def dnevnye(x, e, t):
    """Дневной net бумаги t по исполнению e: {день (бар // NB): net} из pos / gro / kom."""
    out = {}
    for b, (g, k) in enumerate(zip(x[1][e][t], x[2][e][t])):
        if g or k:
            out[b // NB] = out.get(b // NB, 0.0) + g - k
    return out
