"""HARJ-PRIL, `P_z_irao.md`: дефект IRAO (20.01.2015, консолидация акций, цена не скорректирована) — правило исключения (`DEFEKT/PRAVILO.md`, `PARY.csv`, `SKAN_17.csv`), что исключено (пар на горизонт из обучения, из строк оценки) и как это влияет на шесть чисел
новой базовой: с исключением (пакет `ITOG2/`) и без него (справочный счёт `PRILOZHENIE/SCHET_SPRAVKA.json`, `pr_spravka`)."""
from __future__ import annotations

import json

from models_v2.gl3v.harj_centr import ct_metr as M, ct_spec as S

from . import pr_fmt as F, pr_src as R, pr_spravka as SP

FILE = "P_z_irao.md"
NAMES = [("h1 full", "full", "1"), ("h5 full", "full", "5"), ("h22 full", "full", "22"), ("h1 т2019", "t2019", "1"), ("h5 т2019", "t2019", "5"), ("h22 т2019", "t2019", "22")]


def spravka() -> dict:
    return json.loads(SP.FILE.read_text(encoding="utf-8"))


def pairs_rows(sp: dict) -> list:
    p = R.csv("DEFEKT/PARY.csv")
    rows = []
    for h in R.H:
        s, n = p[p["горизонт"] == h], sp["пары"][str(h)]
        if len(s) != n["pary_iz_obucheniya"]:
            raise ValueError(f"h{h}: пар в PARY.csv {len(s)}, у движка {n['pary_iz_obucheniya']}")
        rows.append([f"h{h}", str(len(s)), s["дата_t"].min(), s["дата_t"].max(), str(n["v_strokah_ocenki_2017_2025"])])
    return rows


def scan_rows() -> list:
    s = R.csv("DEFEKT/SKAN_17.csv")
    d = s[s["раздел"] == "д"]
    n_def = int(d["вывод"].str.startswith("дефект").sum())
    by = d[~d["вывод"].str.startswith("дефект")]["вывод"].value_counts()
    a = int((s["раздел"] == "а").sum())
    return [["по правилу (цена изменилась > 5 раз)", str(a)]] + [[f"сверх правила: {k}", str(int(v))] for k, v in by.items()] + [["сверх правила: дефект", str(n_def - a)]]


def numbers_rows(sp: dict) -> list:
    w, wo = sp["с_исключением"], sp["без_исключения"]
    return [[n, F.num(w[k][h], 6), F.num(wo[k][h], 6), F.pct((wo[k][h] / w[k][h] - 1) * 100, 1)] for n, k, h in NAMES]


def devs(x: dict) -> tuple:
    full, test = {int(h): v for h, v in x["full"].items()}, {int(h): v for h, v in x["t2019"].items()}
    d = M.deviations(full, test)
    return [d[("F", h)] for h in R.H] + [d[("T", h)] for h in R.H], M.dist(full, test)


def plank(d: float) -> str:
    ok = [b for b, lim in M.BANDS.items() if d <= lim + M.EPS_BAND]
    return str(max(ok)) if ok else "нет"


def dev_rows(sp: dict) -> list:
    (a, da), (b, db) = devs(sp["с_исключением"]), devs(sp["без_исключения"])
    goals = [S.FULL_GOAL[h] for h in R.H] + [S.TEST_GOAL[h] for h in R.H]
    rows = [[n, F.num(g, 3), F.pct(x, 2), F.pct(y, 2)] for (n, _, _), g, x, y in zip(NAMES, goals, a, b)]
    return rows + [["D, %", "—", F.dnum(da), F.dnum(db)], ["планка", "—", plank(da), plank(db)]]


def build() -> str:
    d = F.Doc("з", "Приложение (з): дефект IRAO", [R.STATUS, "Источники: `docs/plany/harj/DEFEKT/` (`PRAVILO.md`, `PARY.csv`, `SKAN_17.csv`), `docs/plany/harj/ITOG2/PERIOD_CHISLA.csv` (шесть чисел с исключением), `docs/plany/harj/PRILOZHENIE/SCHET_SPRAVKA.json` (справочный счёт без исключения; модуль `pr_spravka`). "
                                                                            "Справочный счёт — не круг отбора и не клетка реестра: счётчики отбора не менялись; ряды — `data/regen/gl3v/HARJ/PRIL/`.", R.BUILD])
    for ln in R.section("DEFEKT/PRAVILO.md", "1. Правило")[:1] + R.section("DEFEKT/PRAVILO.md", "2. Причина")[:1]:
        d.para(ln)
    sp = spravka()
    d.table("Что исключено из обучения: пары (бумага IRAO, день t) на горизонт", ["h", "пар", "t от", "t до", "в оценке"], pairs_rows(sp),
            f"Из обучения каждого якоря исключены пары IRAO с дефектным днём 2015-01-20: {sp['пары']['1']['pary_iz_obucheniya']} на горизонт; из строк оценки 2017–2025 — {sum(v['v_strokah_ocenki_2017_2025'] for v in sp['пары'].values())}.")
    sr = scan_rows()
    d.table("Скан 17 бумаг по панели до 31.12.2025: дни", ["день", "число"], sr,
            f"Правило находит {sr[0][1]} день (IRAO 20.01.2015), остальные просмотренные кандидаты — рыночные движения и неясные случаи, дефектов среди них {sr[-1][1]}.")
    nr = numbers_rows(sp)
    raw = {n: (sp["без_исключения"][k][h] / sp["с_исключением"][k][h] - 1) * 100 for n, k, h in NAMES}  # по неокруглённым значениям: подписи крайних строк не зависят от округления
    lo, hi = min(nr, key=lambda r: raw[r[0]]), max(nr, key=lambda r: raw[r[0]])
    verb = "выше" if F.val(lo[3]) > 0 else "не все выше"
    d.table("Шесть чисел базовой: с исключением и без него", ["число", "с исключ.", "без исключ.", "изм., %"], nr,
            f"Без исключения шесть чисел {verb}: от {lo[3]} % ({lo[0]}) до {hi[3]} % ({hi[0]}).")
    dr = dev_rows(sp)
    d.table("Отклонения от целей, %, D и планка: с исключением и без него", ["число", "цель", "с исключ.", "без исключ."], dr,
            f"D равна {dr[-2][2]} % с исключением (планка {dr[-1][2]}) и {dr[-2][3]} % без него (планка {dr[-1][3]}).")
    return d.text()
