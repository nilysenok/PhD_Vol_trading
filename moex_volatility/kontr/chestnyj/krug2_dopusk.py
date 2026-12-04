"""K8: допуск бумаги по своему честному прошлому (W11, W12) — KRUG_2_opredeleniya.md, п. 3.

Допуск года Y для (стратегия, бумага, исполнение) = 1, если чистая сумма (комиссия 0,05 %) позиций той же схемы за годы Y−3…Y−1 (позиция каждого года — по
своему окну) строго больше 1e-12; последняя строка Y−1 в сумму не входит (её доходность берёт цену первой сессии Y). Правило лет — одно место, `pravilo_dopuska`
(тесты честности подменяют его мутантами «смотрит результат года Y» и «включает последнюю сессию Y−1»).
"""
import numpy as np

from . import krug_sborka, tri_ispolneniya as isp

EPS = 1e-12
GODY_DOP = (2019, 2020, 2021)           # годы, для которых выбор считается сверх 2022–2025


def pravilo_dopuska(kub, god):
    """(годы допуска подряд, минус_последняя_строка): Y−3…Y−1, у которых есть окно (не раньше второго года куба); не меньше одного — иначе пусто."""
    return [y for y in range(god - 3, god) if y > kub.goda[0] and y in kub.goda], True


def summa_proshlogo(kub, v, sid, t, god, e, vyb):
    """(сумма net, годы): vyb(год) -> выбор клетки (стратегия, бумага, год) схемы v."""
    gody, minus = pravilo_dopuska(kub, god)
    if not gody:
        return 0.0, gody
    p = np.concatenate([krug_sborka.pozicii_goda(kub, sid, t, y, [k for k, _ in vyb(y)["top10"][:v.top]], v.sborka) for y in gody])
    a, b = kub.granicy_goda(t, gody[0])[0], kub.granicy_goda(t, gody[-1])[1]
    c = kub.ceny(t)
    net = isp.chistaya(p, e, c["lr"][a:b], c["lo"][a:b], c["lc"][a:b], isp.KOMISSII[1])
    return float((net[:-1] if minus else net).sum()), gody


def dopusk(kub, v, sid, t, god, e, vyb):
    """(допуск 0/1, сумма, годы)."""
    s, gody = summa_proshlogo(kub, v, sid, t, god, e, vyb)
    return int(bool(gody) and s > EPS), s, gody


def mutanty():
    orig = pravilo_dopuska
    return {
        "dopusk_smotrit_god_Y": lambda kub, god: (lambda g, m: (g[1:] + [god] if g else g, m))(*orig(kub, god)),
        "dopusk_vklyuchaet_poslednyuyu_sessiyu_Y-1": lambda kub, god: (lambda g, m: (g, False))(*orig(kub, god)),
    }


def primenit(kub, per, v, poz, vyb, e):
    """Умножает позиции v (poz: {sid: {t: массив 2022–2025}}) на допуск года; vyb(sid, t, год) -> выбор. Возвращает (новые позиции, строки таблицы допусков)."""
    out, rows = {sid: {} for sid in poz}, []
    for sid in poz:
        for t in per.bumagi:
            p = np.array(poz[sid][t], float)
            for g in krug_sborka.GODY:
                d, s, gody = dopusk(kub, v, sid, t, g, e, lambda y, sid=sid, t=t: vyb(sid, t, y))
                a, b = kub.granicy_goda(t, g)
                p[a - per.a[t]:b - per.a[t]] *= d
                rows.append({"variant": v.nomer, "strategiya": sid, "bumaga": t, "god": g, "dopusk": d, "summa_proshlogo": s,
                             "gody_dopuska": "-".join(map(str, gody)), "e": e})
            out[sid][t] = p
    return out, rows
