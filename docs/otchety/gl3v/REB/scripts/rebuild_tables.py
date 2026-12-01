"""REB G4: независимая пересборка таблиц 3.1–3.9 (ячейки TAB_ITOG_*, TAB_CELLS, 3.8_63, 3.6_CELL, B8_TICKERS).

Запуск: python3 docs/otchety/gl3v/REB/scripts/rebuild_tables.py --check
Не импортирует tab3, fig4, svod, stat, common.m17*, kal, t2tab, t2019.
"""
import csv
import math
import os
import re
import sys

import numpy as np
import pandas as pd

import reb_cmp as K
import reb_ctx as X
import reb_lib as L

TAB = L.GL + "TAB/"
H3 = {1: "H = 1", 5: "H = 5", 22: "H = 22"}
SRC_NOTE = {}


class Rec:
    def __init__(self):
        self.rows = []

    def add(self, table, src, row, col, field, printed, rebuilt, status, d=None, diff=None, note=""):
        self.rows.append({"table": table, "file": src, "row": row, "col": col, "field": field,
                          "printed": printed, "rebuilt": rebuilt, "diff": diff, "digits": d,
                          "status": status, "note": note})

    def num(self, table, src, row, col, field, printed, rebuilt, note="", sig=False, min_d=0, why=None):
        """Сравнение числовой ячейки. printed — строка из файла выпуска."""
        pstr = "" if printed is None or (isinstance(printed, float) and math.isnan(printed)) else str(printed)
        p = K.parse_num(pstr)
        if p is None:
            if pstr.strip() == "":
                return
            self.add(table, src, row, col, field, pstr, rebuilt, "нет источника", note="напечатано не число; " + note)
            return
        if rebuilt is None:
            self.add(table, src, row, col, field, pstr, None, "нет источника",
                     note=why or ("нет ряда или определения для пересборки; " + note))
            return
        c = K.cmp_sig(pstr, rebuilt) if sig else K.cmp_abs(pstr, rebuilt, min_d)
        if c["ok"]:
            st = "совпало"
            if (not sig) and not c.get("strict", True) and c.get("d", 6) < 6:
                st = "совпало (по напечатанным %d зн.)" % c["d"]
        else:
            st = "расхождение"
        self.add(table, src, row, col, field, pstr, rebuilt, st, d=c.get("d"), diff=c["diff"], note=note)

    def text(self, table, src, row, col, field, printed, rebuilt, note=""):
        st = "совпало" if str(printed).strip() == str(rebuilt).strip() else "расхождение"
        self.add(table, src, row, col, field, printed, rebuilt, st, note=note)


def rd(name):
    return pd.read_csv(TAB + name, dtype=str, keep_default_na=False)


def pct(a, b):
    return (a - b) / b * 100.0


def build(x):
    R = Rec()
    uid = x.uid
    hm = {"H=1": 1, "H=5": 5, "H = 1": 1, "H = 5": 5, "H = 22": 22, "H=22": 22}

    def old19(m, h):
        return x.old_t19[(m, h)][0]

    def ex19(m, h):
        return x.t19_a[(m, h)][0][0]

    def rc19(m, h):
        return x.t19_a[(m, h)][1][0]

    # ---------------- 3.1
    df = rd("TAB_ITOG_3.1.csv")
    for _, r in df.iterrows():
        h = hm[r["строка"]]
        col = r["столбец"]
        src = "TAB_ITOG_3.1.csv"
        t = "3.1"
        if col in ("HAR-J", "GJR-GARCH"):
            R.num(t, src, r["строка"], col, "воспроизведённый", r["воспроизведённый"], old19(col, h))
            R.num(t, src, r["строка"], col, "исправленный", r["исправленный"], ex19(col, h))
            R.num(t, src, r["строка"], col, "итоговый", r["итоговый"], rc19(col, h))
        elif col.startswith("GJR − HAR-J"):
            R.num(t, src, r["строка"], col, "итоговый", r["итоговый"], rc19("GJR-GARCH", h) - rc19("HAR-J", h))
            _roundchain(R, t, src, r["строка"], col, r["итоговый"], 0,
                        round(rc19("GJR-GARCH", h), 4) - round(rc19("HAR-J", h), 4))
        elif col.startswith("Разница"):
            g, hr = rc19("GJR-GARCH", h), rc19("HAR-J", h)
            R.num(t, src, r["строка"], col, "воспроизведённый", r["воспроизведённый"],
                  pct(old19("GJR-GARCH", h), old19("HAR-J", h)))
            _roundchain(R, t, src, r["строка"], col, r["воспроизведённый"], 0,
                        pct(round(old19("GJR-GARCH", h), 4), round(old19("HAR-J", h), 4)))
            # итоговый: % от округлённых до 4 знаков значений (цепочка округления) и от неокруглённых
            ch = pct(round(g, 4), round(hr, 4))
            R.num(t, src, r["строка"], col, "итоговый", r["итоговый"], pct(g, hr),
                  note="от неокруглённых; от округлённых до 4 зн. = %.6f" % ch)
            _roundchain(R, t, src, r["строка"], col, r["итоговый"], pct(g, hr), ch)

    # ---------------- 3.2
    df = rd("TAB_ITOG_3.2.csv")
    for _, r in df.iterrows():
        row, col = r["строка"], r["столбец"]
        h = int(col.split("=")[1])
        src, t = "TAB_ITOG_3.2.csv", "3.2"
        if row.startswith("Среднее"):
            R.num(t, src, row, col, "воспроизведённый", r["воспроизведённый"], x.old_d1[("HAR-J", h)][0])
            R.num(t, src, row, col, "исправленный", r["исправленный"], x.m17_own[("HAR-J", h)])
            R.num(t, src, row, col, "итоговый", r["итоговый"], x.d1_com[("HAR-J", h)])
            R.num(t, src, row, col, "n", r["n"], float(x.n_com[("HAR-J", h)]))
        elif row.endswith("*"):
            y = int(row[:-1])
            R.num(t, src, row, col, "воспроизведённый", r["воспроизведённый"], x.old_year[("HAR-J", h, y)][0])
            R.add(t, src, row, col, "итоговый", r["итоговый"] or "", None,
                  "совпало" if r["итоговый"] == "" and r["исправленный"] == "" else "расхождение",
                  note="2026*: вне окна М17 full (даты прогноза ≤ 2025-12-31); пусто — верно")
        else:
            y = int(row)
            R.num(t, src, row, col, "воспроизведённый", r["воспроизведённый"], x.old_year[("HAR-J", h, y)][0])
            own = x.yr_own[("HAR-J", h, y)]
            com = x.yr_com[("HAR-J", h, y)]
            R.num(t, src, row, col, "исправленный", r["исправленный"], own[0])
            if com[0] is None:
                R.add(t, src, row, col, "итоговый", r["итоговый"], None,
                      "совпало" if r["итоговый"] == "" else "расхождение",
                      note="на общих ключах семи рядов в этом году < 17 бумаг (у GJR-GARCH нет MTLR в 2017): М17 не определён — пусто верно")
            else:
                R.num(t, src, row, col, "итоговый", r["итоговый"], com[0])
                R.num(t, src, row, col, "n", r["n"], float(com[1]))
                m = re.search(r"вклад года в среднее девяти лет: ([0-9,]+)", r["объяснение"])
                if m:
                    R.num(t, src, row, col, "вклад года (объяснение)", m.group(1), com[0] / 9.0)

    # ---------------- 3.3
    df = rd("TAB_ITOG_3.3.csv")
    for _, r in df.iterrows():
        m = r["строка"]
        col = r["столбец"]
        src, t = "TAB_ITOG_3.3.csv", "3.3"
        if "преимущество" in col:
            h = int(re.search(r"H = (\d+)", col).group(1))
            adv = pct(rc19("HAR-J", h) - (rc19("HAR-J", h) - rc19(m, h)), rc19("HAR-J", h))
            adv = (rc19("HAR-J", h) - rc19(m, h)) / rc19("HAR-J", h) * 100.0
            ch = (round(rc19("HAR-J", h), 4) - round(rc19(m, h), 4)) / round(rc19("HAR-J", h), 4) * 100.0
            R.num(t, src, m, col, "итоговый", r["итоговый"], adv, note="от неокруглённых; от округлённых до 4 зн. = %.6f" % ch)
            _roundchain(R, t, src, m, col, r["итоговый"], adv, ch)
        else:
            h = int(col.split("=")[1])
            R.num(t, src, m, col, "воспроизведённый", r["воспроизведённый"], old19(m, h))
            R.num(t, src, m, col, "исправленный", r["исправленный"], ex19(m, h))
            R.num(t, src, m, col, "итоговый", r["итоговый"], rc19(m, h))

    # ---------------- 3.4
    df = rd("TAB_ITOG_3.4.csv")
    for _, r in df.iterrows():
        m = r["строка"]
        col = r["столбец"]
        src, t = "TAB_ITOG_3.4.csv", "3.4"
        mm = re.match(r"H = (\d+)", col)
        h = int(mm.group(1))
        if "Δ" in col:
            continue                      # только «оригинал»: проверяется ниже
        R.num(t, src, m, col, "воспроизведённый", r["воспроизведённый"], old19(m, h))
        R.num(t, src, m, col, "исправленный", r["исправленный"], ex19(m, h))
        R.num(t, src, m, col, "итоговый", r["итоговый"], rc19(m, h))

    # ---------------- 3.5
    df = rd("TAB_ITOG_3.5.csv")
    src, t = "TAB_ITOG_3.5.csv", "3.5"
    for _, r in df.iterrows():
        m = r["строка"]
        col = r["столбец"]
        h = int(col.split("=")[1])
        if m == "первое место":
            cand = {k: rc19(k, h) for k in X.T19_MODELS}
            if h in (5, 22):
                cand.pop("Гибрид")          # резерв, в сравнение не входит (47)
            best = min(cand, key=cand.get)
            R.text(t, src, m, col, "итоговый", r["итоговый"], best)
            continue
        R.num(t, src, m, col, "воспроизведённый", r["воспроизведённый"], old19(m, h))
        R.num(t, src, m, col, "исправленный", r["исправленный"], ex19(m, h))
        R.num(t, src, m, col, "итоговый", r["итоговый"], rc19(m, h))

    # ---------------- 3.6
    df = rd("TAB_ITOG_3.6.csv")
    tg = pd.read_csv(L.GL + "SVOD/TSELI.csv", dtype=str)
    tgt = {}
    for _, r in tg.iterrows():
        try:
            tgt[(r["модель"], int(r["h"]))] = float(r["цель Ж-312"])
        except ValueError:
            pass
    tgt[("Гибрид", 1)] = tgt.get(("Гибрид", 1))
    src, t = "TAB_ITOG_3.6.csv", "3.6"
    for _, r in df.iterrows():
        m = r["строка"]
        col = r["столбец"]
        h = int(col.split("=")[1])
        if m in ("HAR-J", "XGBoost", "LightGBM", "Гибрид"):
            R.num(t, src, m, col, "воспроизведённый", r["воспроизведённый"], x.old_d1[(m, h)][0])
        if m in ("HAR-J", "XGBoost", "LightGBM"):
            R.num(t, src, m, col, "исправленный", r["исправленный"], x.ex_m17[(m, h)])
        R.num(t, src, m, col, "итоговый", r["итоговый"], x.m17_com[(m, h)])
        R.num(t, src, m, col, "n", r["n"], float(x.n_com[(m, h)]))
        # статус по ячейке: совпадение оригинала и воспроизведения до напечатанных знаков
        if m in ("HAR-J", "XGBoost", "LightGBM", "Гибрид"):
            orig = K.parse_num(r["оригинал"])
            mine = round(x.old_d1[(m, h)][0], orig[1])
            my_st = "совпало" if abs(mine - orig[0]) < 1e-9 else "не совпало"
            R.text(t, src, m, col, "статус(оригинал vs воспроизв.)", r["статус"], my_st)
        # объяснение: «цель достигнута (-21,4 %; цель 0,48)»
        mm = re.search(r"цель (не )?достигнута \(([+-]?[0-9,]+) %; цель ([0-9,]+)\)", r["объяснение"])
        if mm and tgt.get((m, h)) is not None:
            T_ = tgt[(m, h)]
            v = x.m17_com[(m, h)]
            R.num(t, src, m, col, "объяснение: % к цели", mm.group(2), pct(v, T_))
            R.num(t, src, m, col, "объяснение: цель", mm.group(3), T_)
            reached = "не " if v > T_ else ""
            R.text(t, src, m, col, "объяснение: достигнута", mm.group(1) or "", reached)
    df = rd("TAB_ITOG_3.6_CELL.csv")
    src, t = "TAB_ITOG_3.6_CELL.csv", "3.6"
    for _, r in df.iterrows():
        m = r["модель"]
        h = int(r["h"])
        # текущая М17 full (рекомендованная, свои ключи) и лучшая (точная)
        if m == "Гибрид":
            cur, best = x.m17_own[(m, h)], x.m17_own[(m, h)]
        else:
            cur = x.m17_own[(m, h)]
            best = x.ex_m17[(m, h)]
        R.num(t, src, "%s h=%d" % (m, h), "текущая М17 full", "текущая", r["текущая М17 full (рекомендованная)"], cur)
        R.num(t, src, "%s h=%d" % (m, h), "лучшая М17 full (точная)", "лучшая", r["лучшая М17 full (точная)"], best)
        T_ = tgt.get((m, h))
        if T_ is not None:
            R.num(t, src, "%s h=%d" % (m, h), "цель", "цель", r["цель"], T_)
            R.text(t, src, "%s h=%d" % (m, h), "достигнута", "достигнута", r["достигнута (текущая ≤ цели)"],
                   "да" if cur <= T_ else "нет")

    # ---------------- 3.7
    df = rd("TAB_ITOG_3.7.csv")
    src, t = "TAB_ITOG_3.7.csv", "3.7"
    fam = {}
    for _, r in df.iterrows():
        row = r["строка"]
        col = r["столбец"]
        h = int(re.search(r"h=(\d+)", row).group(1))
        if col.startswith("t (оригинал"):
            R.num(t, src, row, col, "воспроизведённый", r["воспроизведённый"], x.t_simple[h][0], sig=True)
            R.num(t, src, row, col, "n", r["n"], float(x.t_simple[h][1]))
            continue
        name = row.split(": ", 1)[1]
        m = {"HAR-J": "HAR-J", "XGBoost": "XGBoost", "LightGBM": "LightGBM", "GJR-GARCH (M7-GJRZ)": "GJR-GARCH",
             "GRU (M7)": "GRU", "LSTM (M7)": "LSTM"}[name]
        d = x.dm[(m, h)]
        parts = [p.strip() for p in r["итоговый"].split("/")]
        R.num(t, src, row, col, "DM (HLN)", parts[0], d["dm_hln"], sig=True)
        R.num(t, src, row, col, "p1", parts[1], d["p1"], sig=True)
        R.num(t, src, row, col, "p Холма (m=9)", parts[2], d["p_holm"], sig=True)
        # p бутстрапа — случайная величина: статистическое согласие при B = 9999
        pb = float(parts[3].replace(",", ".").replace("<", ""))
        se = math.sqrt(max(pb * (1 - pb), 1e-12) / 9999.0)
        ok = abs(d["p_boot"] - pb) <= 4 * se + 2.0 / 10000
        R.add(t, src, row, col, "p бутстрапа", parts[3], d["p_boot"], "совпало (статистически)" if ok else "расхождение",
              diff=d["p_boot"] - pb, note="RNG источника неизвестен: сверка по допуску 4·SE_биномиальное + 2/(B+1), B = 9999, seed 2811 (свой генератор)")
        R.num(t, src, row, col, "n", r["n"], float(d["n"]))
        word = {"подтверждена": "подтверждена по принятому критерию", "частично": "подтверждена частично",
                "не подтверждена": "не подтверждена"}[d["status"]]
        R.text(t, src, row, col, "статус", r["статус"], word)

    # ---------------- 3.8
    df = rd("TAB_ITOG_3.8.csv")
    src, t = "TAB_ITOG_3.8.csv", "3.8"
    ofr = {}
    for h in L.HS:
        for m in ("HAR-J", "Гибрид"):
            o = X.O.wf_frame(m, h)
            o = o[(o["date"] <= L.CUT) & (o.y > 0) & (o.f > 0)]
            ofr[(m, h)] = (1e4 * math.sqrt(float(np.mean((o.y - o.f) ** 2))), 1e4 * float(np.mean(np.abs(o.y - o.f))))
    for _, r in df.iterrows():
        row = r["строка"]
        col = r["столбец"]
        h = int(re.search(r"h = (\d+)", col).group(1))
        m = "HAR-J" if "HAR-J" in row else "Гибрид"
        if row.startswith("QLIKE"):
            R.num(t, src, row, col, "воспроизведённый", r["воспроизведённый"], x.old_d1[(m, h)][0])
            R.num(t, src, row, col, "итоговый", r["итоговый"], x.m17_com[(m, h)])
        elif row.startswith("RMSE"):
            R.num(t, src, row, col, "воспроизведённый", r["воспроизведённый"], ofr[(m, h)][0])
            R.num(t, src, row, col, "итоговый", r["итоговый"], x.rm[(m, h)][0])
        else:
            R.num(t, src, row, col, "воспроизведённый", r["воспроизведённый"], ofr[(m, h)][1])
            R.num(t, src, row, col, "итоговый", r["итоговый"], x.rm[(m, h)][1])
        R.num(t, src, row, col, "n", r["n"], float(x.n_com[(m, h)]))
    # 63 значения
    df = rd("TAB_ITOG_3.8_63.csv")
    src, t = "TAB_ITOG_3.8_63.csv", "3.8"
    for _, r in df.iterrows():
        m, h, met = r["модель"], int(r["h"]), r["метрика"]
        if met.startswith("QLIKE"):
            v = x.m17_com[(m, h)]
        elif met.startswith("RMSE"):
            v = x.rm[(m, h)][0]
        else:
            v = x.rm[(m, h)][1]
        R.num(t, src, "%s h=%d" % (m, h), met, "значение", r["значение"], v, min_d=6)
        R.num(t, src, "%s h=%d" % (m, h), met, "n_ключей", r["n_ключей"], float(x.n_com[(m, h)]))
    df = rd("TAB_ITOG_B8_TICKERS.csv")
    src, t = "TAB_ITOG_B8_TICKERS.csv", "3.8"
    pt = {}
    for (m, h), lf in x.cf.items():
        g = lf.groupby("ticker")["loss"].mean()
        for tk, v in g.items():
            pt[(m, h, tk)] = float(v)
    for _, r in df.iterrows():
        k = (r["модель"], int(r["h"]), r["бумага"])
        R.num(t, src, "%s h=%d %s" % k, "QLIKE бумаги", "QLIKE", r["QLIKE"], pt.get(k), min_d=6)

    # ---------------- 3.9
    df = rd("TAB_ITOG_3.9.csv")
    src, t = "TAB_ITOG_3.9.csv", "3.9"
    for _, r in df.iterrows():
        h = hm[r["строка"]]
        R.num(t, src, r["строка"], r["столбец"], "воспроизведённый", r["воспроизведённый"], x.old_d1[("HAR-J", h)][0])
        R.num(t, src, r["строка"], r["столбец"], "исправленный", r["исправленный"], x.ex_m17[("HAR-J", h)])
        R.num(t, src, r["строка"], r["столбец"], "итоговый", r["итоговый"], x.m17_com[("HAR-J", h)])
        R.num(t, src, r["строка"], r["столбец"], "n", r["n"], float(x.n_com[("HAR-J", h)]))

    _tab_cells(R, x, ofr)
    _originals(R)
    return R


def _roundchain(R, t, src, row, col, printed, unr, ch):
    """Если печатное % равно цепочке округления, а не неокруглённому — расхождение с установленной причиной."""
    last = R.rows[-1]
    c = K.cmp_abs(printed, ch)
    if last["status"] == "расхождение" and c and c["ok"]:
        last["status"] = "расхождение (цепочка округления)"
        last["note"] += "; печатное = % от значений, округлённых до 4 знаков"


def _tab_cells(R, x, ofr):
    df = pd.read_csv(TAB + "TAB_CELLS.csv", dtype=str, keep_default_na=False)
    src = "TAB_CELLS.csv"
    om = {"HAR-J": "HAR-J", "XGBoost": "XGBoost", "LightGBM": "LightGBM", "Гибридная": "Гибрид",
          "LSTM": "LSTM", "GRU": "GRU", "GJR-GARCH": "GJR-GARCH"}
    for _, r in df.iterrows():
        t, row, col = r["таблица"], r["строка"], r["столбец"]
        pr = r["воспроизведено"]
        h = None
        mm = re.search(r"H ?= ?(\d+)", row + " " + col)
        if t == "3.9":
            mm = re.search(r"h=(\d+)", col)
        if mm:
            h = int(mm.group(1))
        v = None
        why = None
        if t == "3.1":
            if col in ("HAR-J", "GJR-GARCH"):
                v = x.old_t19[(col, h)][0]
            else:
                v = pct(x.old_t19[("GJR-GARCH", h)][0], x.old_t19[("HAR-J", h)][0])
        elif t == "3.2":
            if row.startswith("Среднее"):
                v = x.old_d1[("HAR-J", h)][0]
            else:
                y = int(row.rstrip("*"))
                v = x.old_year[("HAR-J", h, y)][0]
        elif t == "3.3":
            v = x.old_d1[("HAR-J", h)][0]
        elif t == "3.4":
            v = x.old_t19[(row, h)][0]
        elif t == "3.5":
            if col.startswith("QLIKE"):
                v = x.old_t19[(row, 1)][0]
            elif col == "Δ vs XGBoost":
                if row == "XGBoost":
                    continue
                v = pct(x.old_t19[(row, 1)][0], x.old_t19[("XGBoost", 1)][0])
            else:
                if row == "HAR-J":
                    continue
                v = pct(x.old_t19[(row, 1)][0], x.old_t19[("HAR-J", 1)][0])
        elif t == "3.6":
            v = x.old_t19[(om[row], h)][0]
        elif t == "3.7":
            v = x.old_d1[(om[row], h)][0]
        elif t == "3.8":
            if col.startswith("t-стат"):
                R.add(t, src, row, col, "воспроизведено", pr, x.t_simple[h][0], "см. ниже",
                      note="текст ячейки; число t сверяется отдельной строкой")
                m2 = re.search(r"простое t по пулу строк: ([0-9.]+)", pr)
                R.num(t, src, row, col, "воспроизведено: простое t", m2.group(1), x.t_simple[h][0], sig=True)
                continue
            m2 = re.search(r"простое p2 ([0-9.]+)", pr)
            from scipy import stats as _st
            n = x.t_simple[h][1]
            tt = x.t_simple[h][0]
            p2 = float(2 * _st.t.sf(abs(tt), n - 1))
            R.num(t, src, row, col, "воспроизведено: простое p2", m2.group(1), p2, min_d=4)
            continue
        elif t == "3.9":
            mdl = "HAR-J" if "HAR-J" in row else "Гибрид"
            if row.startswith("QLIKE"):
                v = x.old_d1[(mdl, h)][0]
            elif row.startswith("RMSE"):
                v = ofr[(mdl, h)][0]
            else:
                v = ofr[(mdl, h)][1]
        if v is None:
            R.add(t, src, row, col, "воспроизведено", pr, None, "нет источника", note=why or "")
        else:
            R.num(t, src, row, col, "воспроизведено", pr, v)


def _originals(R):
    """Печатные «оригинал» в TAB_ITOG_*: сверяются с DISS/ISHODNYE.csv (значение таблицы docx)."""
    dis = pd.read_csv(L.GL + "DISS/ISHODNYE.csv", dtype=str, keep_default_na=False)
    docx = {"3.1": "3.1", "3.2": "3.2", "3.3": "3.4", "3.4": "3.5", "3.5": "3.6", "3.6": "3.7", "3.7": "3.8",
            "3.8": "3.9", "3.9": "3.3"}
    for tb, dn in docx.items():
        f = "TAB_ITOG_%s.csv" % tb
        df = pd.read_csv(TAB + f, dtype=str, keep_default_na=False)
        sub = dis[dis["таблица"] == "Таблица " + dn]
        vals = {}
        for _, s in sub.iterrows():
            vals.setdefault(s["значение"].strip(), []).append((s["строка"], s["столбец"]))
        for _, r in df.iterrows():
            o = r["оригинал"].strip()
            if o == "":
                continue
            found = o in vals
            R.add(tb, f, r["строка"], r["столбец"], "оригинал", o, o if found else None,
                  "совпало" if found else "расхождение",
                  note="значение найдено в DISS/ISHODNYE.csv (Таблица %s)" % dn if found else "в DISS/ISHODNYE.csv значения нет")


def summary(R):
    df = pd.DataFrame(R.rows)
    st = df["status"]
    ok = st.str.startswith("совпало").sum()
    bad = st.str.startswith("расхождение").sum()
    nos = (st == "нет источника").sum()
    oth = len(df) - ok - bad - nos
    return df, int(ok), int(bad), int(nos), int(oth)


def write_outputs(df):
    out = L.REB + "REB_CELLS.csv"
    d = df.copy()
    d.to_csv(out, index=False, encoding="utf-8")
    dd = d[~d["status"].str.startswith("совпало")]
    dd.to_csv(L.REB + "DIFF.csv", index=False, encoding="utf-8")
    return out


def main():
    check = "--check" in sys.argv
    x = X.compute()
    R = build(x)
    df, ok, bad, nos, oth = summary(R)
    if check:
        write_outputs(df)
    print("ячеек %d, совпало %d, расхождений %d, нет источника %d (прочее %d); таблиц 9" % (len(df), ok, bad, nos, oth))
    return x, df


if __name__ == "__main__":
    main()
