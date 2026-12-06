"""M10a, раздел Б: п. 1.4 блока владельца (Д-008) по значениям параметров — «насколько параметры, лучшие на годе Y, отличаются от лучших
на годах до Y, по каждой бумаге». Разбор провала, не попытка: в реестр не пишется, ничего по таблицам не выбирается; год Y = 2022…2025
использован как год Y — только диагностика.
Определения — как в M1 (m_ustojchivost.py, п. 5 `M1_OTCHET.md`): «лучшая на годе Y» — конфигурация с наибольшим торговым Шарпом на барах
года Y; «лучшая на годах до Y» — с наибольшим Шарпом на окне [WARMUP, индекс(1 января Y) − 1) (год Y и его первый бар не входят); ничья —
меньший номер конфигурации; критерий — Шарп (mean/std(ddof=1)·√252 чистой доходности), комиссия 0,40 % и 0,05 % за сторону.
Таблицы: tables/m_sovpadenie_parametrov.csv (строка = пара «бумага × год Y» × комиссия × параметр) и m_sovpadenie_parametrov_svodka.csv
(по каждому параметру: доля совпадений по 68 парам, медиана расстояния в шагах сетки, доля при случайном выборе 1 / число значений).
Запуск: python3 scripts/diap/m_parametry_god.py [--processy 2] [--kesh vyhod/m]"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import m_krug_tablicy as T  # noqa: E402
import m_otbor as M  # noqa: E402
import m_ustojchivost as U  # noqa: E402
import m_yadro as YD  # noqa: E402
from m_chtenie import Kesh  # noqa: E402

F_PARY = T.TABL / "m_sovpadenie_parametrov.csv"
F_SVODKA = T.TABL / "m_sovpadenie_parametrov_svodka.csv"
POMETKA = "использует годы 2022–2025 как год Y: только диагностика"
NET = "—"  # параметра у конфигурации нет (или он равен None)
NE_PO_PORYADKU = ("filter_set",)  # номера наборов фильтров — метки, не шкала
VSE = "vse_parametry_sovpali"


def luchshie_bumagi(kesh, s, t):
    """[{strategiya, ticker, god, komissiya, cfg_proshlogo, cfg_goda, sharp_vybrannoj_v_proshlom, sharp_luchshej_goda}] по годам и двум
    комиссиям одной (стратегия, бумага). Окна — m_ustojchivost.okna_goda (одно определение с M1)."""
    pos, index = kesh.poz(s, t)
    pos = np.asarray(pos)
    itog = []
    for god in U.GODA:
        (a, b), (c, d) = U.okna_goda(kesh, t, god)
        for comm in U.KOMISSII:
            sp_u = YD.statistiki_okna(pos, kesh.lr(t), kesh.god_id(t), a, b, comm)
            sy_u = YD.statistiki_okna(pos, kesh.lr(t), kesh.god_id(t), c, d, comm)
            sp, sy = (YD.ocenki(x, n, "sharp")[0][index] for x, n in ((sp_u, b - a), (sy_u, d - c)))
            bp, by = min(U._top(sp, 1)), min(U._top(sy, 1))
            itog.append({"strategiya": s, "ticker": t, "god": god, "komissiya": comm, "cfg_proshlogo": bp, "cfg_goda": by,
                         "sharp_vybrannoj_v_proshlom": float(sp[bp]), "sharp_luchshej_goda": float(sy[by])})
    return itog


def _rab(a):
    papka, s, t = a
    return luchshie_bumagi(Kesh(papka), s, t)


def ploskij(kesh, s, cfg):
    """{«sig.dev_mult»: значение, …} конфигурации cfg: поля трёх ступеней с приставкой; значение None — как отсутствие."""
    return {f"{st}.{k}": v for st, d in kesh.opisat_konfig(s, cfg).items() for k, v in d.items()}


def setka_parametrov(kesh, s):
    """{параметр: отсортированные различные значения в сетке (None — если параметра нет хотя бы у одной записи ступени или он None)}."""
    itog = {}
    for st, spisok in zip(("sig", "rm", "ex"), kesh.opisanie(s)):
        imena = {k for d in spisok for k in d}
        for k in imena:
            znach = {d.get(k) for d in spisok}
            chisla = sorted(z for z in znach if z is not None)
            itog[f"{st}.{k}"] = chisla + ([None] if None in znach else [])
    return itog


def uporyadochen(imya, znach):
    """Шкала есть, если не меньше двух различных чисел (не bool) и параметр не метка (filter_set)."""
    chisla = [z for z in znach if z is not None]
    return (len(chisla) >= 2 and all(isinstance(z, (int, float)) and not isinstance(z, bool) for z in chisla)
            and imya.split(".", 1)[1] not in NE_PO_PORYADKU)


def rasstoyanie(znach, a, b):
    """Расстояние в шагах сетки между значениями a и b (число позиций в отсортированных различных значениях); None — нет шкалы у значения."""
    if a is None or b is None:
        return None
    chisla = [z for z in znach if z is not None]
    return abs(chisla.index(a) - chisla.index(b))


def _tekst(z):
    return NET if z is None else str(z)


def razvernut(kesh, vybory):
    """Строки таблицы пар: на каждую пару «бумага × год × комиссия» — по строке на параметр сетки стратегии."""
    setki, rows = {}, []
    for v in vybory:
        s = v["strategiya"]
        if s not in setki:
            setki[s] = setka_parametrov(kesh, s)
        f_g, f_p = ploskij(kesh, s, v["cfg_goda"]), ploskij(kesh, s, v["cfg_proshlogo"])
        vse = all(f_g.get(i) == f_p.get(i) for i in setki[s])
        for imya, znach in sorted(setki[s].items()):
            a, b = f_g.get(imya), f_p.get(imya)
            up = uporyadochen(imya, znach)
            rows.append({"strategiya": s, "ticker": v["ticker"], "god": v["god"], "komissiya": v["komissiya"], "parametr": imya,
                         "znachenie_goda": _tekst(a), "znachenie_proshlogo": _tekst(b), "sovpalo": "да" if a == b else "нет",
                         "uporyadochen": "да" if up else "нет", "rasstoyanie_shagov": rasstoyanie(znach, a, b) if up else None,
                         "nomer_konfig_goda": v["cfg_goda"], "nomer_konfig_proshlogo": v["cfg_proshlogo"],
                         "vse_parametry_sovpali": "да" if vse else "нет", "sharp_luchshej_goda": v["sharp_luchshej_goda"],
                         "sharp_vybrannoj_v_proshlom": v["sharp_vybrannoj_v_proshlom"], "pometka": POMETKA})
    return pd.DataFrame(rows)


def svodka(pary, kesh):
    """По (стратегия, комиссия, параметр): число пар, совпадений, доля, при случайном выборе 1 / число значений, медиана расстояния в
    шагах (по парам, где оба значения есть); строка «vse_parametry_sovpali» — доля пар с одинаковой конфигурацией, случайно 1 / число
    конфигураций сетки. «Нет параметра» у конфигурации (условные параметры: у конфигураций другой ветки управления их нет) — одно из
    значений сетки, и «нет» у обеих — совпадение; чтобы оно не раздувало долю, рядом — доля среди пар, где параметр есть у обеих
    (случайно — 1 / число значений без «нет»)."""
    rows = []
    for (s, comm), g in pary.groupby(["strategiya", "komissiya"]):
        setka = setka_parametrov(kesh, s)
        for imya, znach in sorted(setka.items()):
            x = g[g["parametr"] == imya]
            d = x["rasstoyanie_shagov"].dropna()
            oba = x[(x["znachenie_goda"] != NET) & (x["znachenie_proshlogo"] != NET)]
            n_est = len([z for z in znach if z is not None])
            rows.append({"strategiya": s, "komissiya": comm, "parametr": imya, "znachenij_v_setke": len(znach),
                         "uporyadochen": "да" if uporyadochen(imya, znach) else "нет", "par": len(x), "sovpalo": int((x["sovpalo"] == "да").sum()),
                         "dolya_sovpadenij": float((x["sovpalo"] == "да").mean()),
                         "dolya_pri_sluchajnom_vybore": 1.0 / len(znach), "mediana_rasstoyaniya_shagov": float(d.median()) if len(d) else None,
                         "par_parametr_u_obeih": len(oba),
                         "dolya_sovpadenij_sredi_nih": float((oba["sovpalo"] == "да").mean()) if len(oba) else None,
                         "dolya_pri_sluchajnom_sredi_nih": 1.0 / n_est if n_est else None, "pometka": POMETKA})
        pary_s = g.drop_duplicates(["ticker", "god"])
        rows.append({"strategiya": s, "komissiya": comm, "parametr": VSE, "znachenij_v_setke": kesh.chislo_konfig(s), "uporyadochen": "нет",
                     "par": len(pary_s), "sovpalo": int((pary_s["vse_parametry_sovpali"] == "да").sum()),
                     "dolya_sovpadenij": float((pary_s["vse_parametry_sovpali"] == "да").mean()),
                     "dolya_pri_sluchajnom_vybore": 1.0 / kesh.chislo_konfig(s), "mediana_rasstoyaniya_shagov": None,
                     "par_parametr_u_obeih": None, "dolya_sovpadenij_sredi_nih": None, "dolya_pri_sluchajnom_sredi_nih": None, "pometka": POMETKA})
    return pd.DataFrame(rows)


def sverka_s_m1(vybory, ust):
    """Макс. разность двух Шарпов (лучшей прошлого на окне прошлого, лучшей года на году) с одноимёнными столбцами таблицы M1
    `m_ustojchivost_po_bumagam.csv` (она округлена до 6 знаков: допуск main — 1e-6). Определения одни; расхождение — SystemExit."""
    a = pd.DataFrame(vybory).set_index(["strategiya", "ticker", "god", "komissiya"])
    b = ust.set_index(["strategiya", "ticker", "god", "komissiya"]).loc[a.index]
    return float(max((a[k] - b[k]).abs().max() for k in ("sharp_vybrannoj_v_proshlom", "sharp_luchshej_goda")))


def schitat(papka, processy):
    kesh = Kesh(papka)
    zad = [(str(papka), s, t) for s in kesh.strategii for t in kesh.tikery]
    if processy <= 1:
        res = [_rab(x) for x in zad]
    else:
        with mp.get_context("spawn").Pool(processy) as p:
            res = p.map(_rab, zad)
    return kesh, [r for x in res for r in x]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--processy", type=int, default=2)
    ap.add_argument("--kesh", default=str(M.KESH_PO_UMOLCHANIYU))
    ap.add_argument("--tabl", default=str(T.TABL))
    a = ap.parse_args()
    t0 = time.time()
    kesh, vybory = schitat(a.kesh, a.processy)
    pary = razvernut(kesh, vybory)
    sv = svodka(pary, kesh)
    tabl = Path(a.tabl)
    razn = sverka_s_m1(vybory, pd.read_csv(tabl / "m_ustojchivost_po_bumagam.csv"))
    print(f"сверка Шарпов с таблицей M1: макс. разность {razn:.2e}")
    if razn > 1e-6:
        raise SystemExit("Шарпы лучших не совпали с таблицей M1 (определения разошлись) — таблицы не записаны")
    pary.round(6).to_csv(tabl / F_PARY.name, index=False)
    sv.round(6).to_csv(tabl / F_SVODKA.name, index=False)
    print(f"записано: пар {len(vybory)}, строк {len(pary)} и {len(sv)}, {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
