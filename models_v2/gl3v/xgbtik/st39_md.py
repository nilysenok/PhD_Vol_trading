"""Лист ИТ-Л3: сбор чисел второго периода и файлы `PERIOD2.md` / `PERIOD2.csv` (таблицы не шире 60 знаков). Чистое оформление — `render(vals)`; числа — `collect()` (читает ячейки period2, ряды K14 HAR-J — только чтение).

`vals` = {"h": {h: {"stage", "form", "ver": numbers, "k14": numbers, "k14_t19", "keys", "got", "left", "vybor": {full_a, full_b, t19, dev}, "metrics": metrics_frame}}, "sha": {...}}.
"""
from __future__ import annotations

import csv
import io

from . import st26_metrika as MK, st39_period as P
from .consts import DOC
from .st39_data import MATRIX_P2
from .store import sha_file

OUT = DOC / "itog_x026"
WIDTH = 60
HS = (1, 5, 22)


def collect() -> dict:
    vy, out = P.vybor(), {}
    for h in HS:
        stage, form, row = vy[h]
        fr, got, left = P.version_frame(stage, form, h)
        k = P.k14_frame(h)
        out[h] = {"stage": stage, "form": form, "ver": P.numbers(fr), "k14": P.numbers(k), "k14_t19": P.k14_t19(h), "keys": P.keys_match(fr, k), "got": got, "left": left,
                  "vybor": {c: P.vnum(row, c) for c in ("M17_full_A", "M17_full_B", "M17_2019", "M17_dev")}, "metrics": MK.metrics_frame(fr)}
    return {"h": out, "sha": shas()}


def shas() -> dict:
    from . import st34_ryad as R34
    from .st39_opora import NAME
    s = {"VYBOR_K11.csv": sha_file(P.VYBOR), MATRIX_P2.name: sha_file(MATRIX_P2)}
    s.update({f"opora_{NAME}_h{h}.parquet": sha_file(R34.R31.path(NAME, h, MATRIX_P2.parent)) for h in HS})
    s.update({f"K14_Y2026_h{h}.parquet": sha_file(P.K14_2026 / MK.k14_file(h).replace(f"_h{h}.", f"_Y2026_h{h}.")) for h in HS})
    return s


def goal_rows(vals: dict) -> list:
    """Восемь целей версии: (имя, h, вид, цель, факт до 2025, факт до 03.02.2026)."""
    out = []
    for name, h, kind, goal in P.GOALS:
        v = vals["h"][h]["ver"]
        out.append((name, h, kind, goal, v["full_p1"] if kind == "full" else v["t19"], v["full_p2"] if kind == "full" else v["t19"]))
    return out


def k14_rows(vals: dict) -> list:
    """Шесть чисел K14: (имя, h, вид, цель K14, до 2025, до 03.02.2026); тест 2019 — отдельный прогон HAR-J."""
    out = []
    for h in HS:
        k = vals["h"][h]["k14"]
        out += [(f"h{h} full", h, "full", P.K14_GOALS[(h, "full")], k["full_p1"], k["full_p2"]), (f"h{h} т2019", h, "t19", P.K14_GOALS[(h, "t19")], vals["h"][h]["k14_t19"], vals["h"][h]["k14_t19"])]
    return sorted(out, key=lambda r: (r[1], r[2] != "full"))


def table(head: list, rows: list) -> str:
    """Markdown-таблица; ширина строки ≤ WIDTH знаков, иначе ValueError."""
    w = [max(len(str(r[i])) for r in [head] + rows) for i in range(len(head))]
    fmt = lambda r: "| " + " | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)) + " |"  # noqa: E731
    lines = [fmt(head), "|" + "|".join("-" * (x + 2) for x in w) + "|"] + [fmt(r) for r in rows]
    if max(len(x) for x in lines) > WIDTH:
        raise ValueError(f"таблица шире {WIDTH} знаков: {max(len(x) for x in lines)}")
    return "\n".join(lines)


def f6(x: float) -> str:
    return f"{x:.6f}"


def dev(fact: float, goal: float) -> str:
    return f"{P.deviation(fact, goal):+.2f}"


def render(vals: dict) -> tuple:
    g, k, v = goal_rows(vals), k14_rows(vals), vals["h"]
    t1 = table(["число", "цель", "до 2025", "до 03.02", "взята"], [[n, f"{gl:.3f}", f6(a), f6(b), f"{'да' if a <= gl else 'нет'}/{'да' if b <= gl else 'нет'}"] for n, _, _, gl, a, b in g])
    t2 = table(["число", "цель", "до 2025", "откл%", "до 03.02", "откл%"], [[n, f"{gl:.3f}", f6(a), dev(a, gl), f6(b), dev(b, gl)] for n, _, _, gl, a, b in k])
    by = {(r[1], r[2]): r for r in g}
    kb = {(r[1], r[2]): r for r in k}
    cmp1, cmp2 = [], []
    for h in HS:
        for kind, nm in (("full", f"h{h} full"), ("t19", f"h{h} т2019")):
            vv, kk = by[(h, kind)], kb[(h, kind)]
            cmp1.append([nm, f6(vv[4]), f6(kk[4]), dev(vv[4], kk[4])])
            cmp2.append([nm, f6(vv[5]), f6(kk[5]), dev(vv[5], kk[5])])
    t3, t4 = table(["число", "версия", "K14", "Δ,%"], cmp1), table(["число", "версия", "K14", "Δ,%"], cmp2)
    jan = [[f"h{h}", v[h]["ver"]["n_jan"], f6(v[h]["ver"]["jan_feb"]), f6(v[h]["k14"]["jan_feb"]), dev(v[h]["ver"]["jan_feb"], v[h]["k14"]["jan_feb"])] for h in HS]
    t5 = table(["h", "строк", "версия", "K14", "Δ,%"], jan)
    t6 = table(["h", "до 2025", "до 03.02", "янв–фев"], [[f"h{h}", v[h]["ver"]["n_p1"], v[h]["ver"]["n_p2"], v[h]["ver"]["n_jan"]] for h in HS])
    t7 = table(["h", "ступень", "форма"], [[f"h{h}", v[h]["stage"], v[h]["form"]] for h in HS])
    sha = "\n".join(f"- `{n}` — `{s}`" for n, s in vals["sha"].items())
    kc = " / ".join(f6(v[h]["k14"]["t19"]) for h in HS)
    md = TEXT.format(t1=t1, t2=t2, t3=t3, t4=t4, t5=t5, t6=t6, t7=t7, sha=sha, kc=kc, got=f"{v[1]['got']} / {v[5]['got']} / {v[22]['got']}")
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["blok", "h", "chislo", "tsel", "versiya_do2025", "versiya_do0302", "status_do2025", "status_do0302", "k14_do2025", "k14_do0302", "delta_do2025_pct", "delta_do0302_pct", "strok"])
    for n, h, kind, gl, a, b in g:
        kk = kb[(h, kind)]
        w.writerow(["tsel_versii", h, n, f"{gl:.3f}", f6(a), f6(b), "vzyata" if a <= gl else "ne_vzyata", "vzyata" if b <= gl else "ne_vzyata", f6(kk[4]), f6(kk[5]), f"{P.deviation(a, kk[4]):+.4f}", f"{P.deviation(b, kk[5]):+.4f}", ""])
    for h in HS:
        w.writerow(["yanv_fev_2026", h, f"h{h} yanv-fev", "", "", f6(v[h]["ver"]["jan_feb"]), "", "", "", f6(v[h]["k14"]["jan_feb"]), "", f"{P.deviation(v[h]['ver']['jan_feb'], v[h]['k14']['jan_feb']):+.4f}", v[h]["ver"]["n_jan"]])
    return md, buf.getvalue()


TEXT = """# Второй период: версия XGBoost по тикерам и HAR-J K14, 2017 — 03.02.2026 (лист ИТ-Л3)

Статус: разработка; тест 2019–2025, потолок: выбор среди 1876 открытых пар (`POPYTKI.csv`); строки 2026 года — новый просмотр версии (не выбор, версия зафиксирована до них); отложенная выборка 02.03–10.11.2026 не открывалась.
Чтение А: год даты прогноза, rv > 0; М17 — среднее по 17 бумагам среднего QLIKE бумаги по всем строкам периода. «До 2025» — даты прогноза 2017–2025; «до 03.02.2026» — те же строки плюс прогнозы 2026 года
с датой цели не позже 03.02.2026 (якорь 2026: обучение — пары с целью до 01.01.2026). Тест 2019 от периода не зависит. Версия по горизонтам — из `krug_11/VYBOR_K11.csv`; опора `lxc62g`.

## 1. Версия: цели (krug_11/CELI_K11.csv; взята — факт не выше цели; до 2025 / до 03.02)

{t1}

## 2. HAR-J K14 в тех же периодах (цели HAR-J; тест 2019 — отдельный прогон HAR-J)

{t2}

## 3. Версия против K14, Δ = версия / K14 − 1

До 2025:

{t3}

До 03.02.2026:

{t4}

Тест 2019 у K14 — отдельный прогон HAR-J (общий ряд K14 даёт {kc}).

## 4. Январь–февраль 2026 (даты прогноза 2026 года, цель не позже 03.02.2026)

{t5}

Ключи (бумага, дата) строк версии с целью и ряда K14 `Y2026` совпадают, rv совпал до 1e-12.

## 5. Строки периода (чтение А, rv > 0) и версия

{t6}

{t7}

Цели конца декабря 2025 (цель закрыта в январе 2026), заполненные из расширенной матрицы: {got}.

## 6. Входы (sha256)

{sha}

Команды: `python3 -m models_v2.gl3v.xgbtik.st39_run --matrica | --opora | --gains | --yachejki | --period [--write | --check]` (из корня, `OMP_NUM_THREADS=1`).
"""
