"""HARJ-CENTR: соседи клетки (определение записано до счёта, `CENTR/K12/KARTOCHKA.md`, п. 6): клетки, отличающиеся ровно одной осью на один шаг — степень ± 0,0125; окно ± 3 месяца; `k_up` — соседнее значение ряда
0,8; 0,9; 1,0; 1,05; 1,1; 1,25; 1,5; добавление одного лага из {1, 2, 3, 5, 10, 22} (`LAGS_SOSEDI`) или удаление одного своего лага, любого (J_t остаётся всегда: после удаления набор может быть пустым). У K11.Jl15 — 12 соседей.
Таблица — по уже посчитанным клеткам кругов ≥ 12 (`STUPENI.csv` каждого круга) и базовой (`POD/K11/STUPENI.csv`): шесть отклонений (чтение А), флаги «все шесть в ±2 %» и «в ±3 %», доли по посчитанным."""
from __future__ import annotations

import re

import pandas as pd

from . import ct_metr as M, ct_spec as S

STEP_F, STEP_W = 0.0125, 3
LAGS_SOSEDI = (1, 2, 3, 5, 10, 22)  # пул добавляемого лага; допустимые лаги клетки — `ct_spec.LAGS` (1…22); удалять можно любой свой лаг (в том числе вне пула)
DEV_COLS = [f"otkl_{k}_h{h}_%" for k in ("full", "test2019") for h in S.HORIZONS]  # F1 F5 F22 T1 T5 T22
LABELS = ("F1", "F5", "F22", "T1", "T5", "T22")


def rk(key: tuple) -> tuple:
    return (round(key[0], 6), tuple(key[1]), int(key[2]), round(key[3], 6))


def neighbors(key: tuple) -> list:
    """[(ось-шаг, ключ соседа)] — все соседи ключа (forma, lagi, okno, k_up)."""
    f, lagi, w, k = key
    out = []
    for s, sign in ((STEP_F, "+"), (-STEP_F, "−")):
        if 0 < round(f + s, 6) <= 1:
            out.append((f"λ{sign}", (round(f + s, 6), lagi, w, k)))
    for s, sign in ((STEP_W, "+"), (-STEP_W, "−")):
        if w + s >= 1:
            out.append((f"окно{sign}", (f, lagi, w + s, k)))
    i = next((j for j, x in enumerate(S.KUP_ROW) if abs(x - k) < 1e-9), None)
    if i is not None:
        out += [(f"k{sign}", (f, lagi, w, S.KUP_ROW[j])) for sign, j in (("−", i - 1), ("+", i + 1)) if 0 <= j < len(S.KUP_ROW)]
    out += [(f"+л{x}", (f, tuple(sorted(lagi + (x,))), w, k)) for x in LAGS_SOSEDI if x not in lagi]
    out += [(f"−л{x}", (f, tuple(y for y in lagi if y != x), w, k)) for x in lagi]
    return out


def circles() -> list:
    """Номера кругов центрирования (≥ 12), у которых есть `STUPENI.csv`."""
    ns = [int(m[1]) for p in S.DOCS.glob("K*") if (m := re.fullmatch(r"K(\d+)", p.name)) and (p / "STUPENI.csv").exists()]
    return sorted(n for n in ns if n >= 12)


def read_stupeni(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"lagi": str})


def load_circles(max_krug: int | None = None, replace: dict | None = None) -> pd.DataFrame:
    """Строки `STUPENI.csv` кругов ≥ 12 (до `max_krug`) одной таблицей со столбцом `krug`; `replace` {круг: таблица} подменяет файл круга (ещё не записанный на диск)."""
    replace = replace or {}
    ns = sorted(n for n in set(circles()) | set(replace) if max_krug is None or n <= max_krug)
    fr = [(replace[n] if n in replace else read_stupeni(S.DOCS / f"K{n}" / "STUPENI.csv")).assign(krug=n) for n in ns]
    return pd.concat(fr, ignore_index=True) if fr else pd.DataFrame()


def key_of_row(r) -> tuple:
    lagi = str(r["lagi"])
    return (float(r["forma"]), tuple(int(x) for x in lagi.split("-")) if lagi not in ("", "nan") else (), int(r["okno_mes"]), float(r["k_up"]))


def computed(df: pd.DataFrame | None = None) -> dict:
    """{ключ: {id, krug, dev: [шесть отклонений, %]}} по посчитанным клеткам таблицы кругов (`load_circles`) и базовой K11.Jl15; при повторе ключа — меньший круг."""
    comp = {}
    for r in ([] if df is None or df.empty else df.sort_values("krug", kind="stable").to_dict("records")):
        comp.setdefault(rk(key_of_row(r)), {"id": r["id"], "krug": int(r["krug"]), "dev": [float(r[c]) for c in DEV_COLS]})
    if S.POD_STUPENI.exists():
        b = pd.read_csv(S.POD_STUPENI)
        b = b[b["id"] == S.BASE_ID]
        if len(b):
            comp.setdefault(rk(S.BASE_KEY), {"id": S.BASE_ID, "krug": 11, "dev": [float(b.iloc[0][c]) for c in DEV_COLS]})
    return comp


def rows_of(key: tuple, comp: dict) -> list:
    out = []
    for axis, nk in neighbors(key):
        r = comp.get(rk(nk))
        out.append({"os": axis, "key": nk, "id": r["id"] if r else None, "krug": r["krug"] if r else None, "dev": r["dev"] if r else None,
                    "ok2": bool(r) and M.within(r["dev"], 2.0), "ok3": bool(r) and M.within(r["dev"], 3.0)})
    return out


def summary(rows: list) -> dict:
    got = [r for r in rows if r["dev"] is not None]
    n2, n3 = sum(r["ok2"] for r in got), sum(r["ok3"] for r in got)
    return {"vsego": len(rows), "poschitano": len(got), "v2": n2, "v3": n3, "dolya2": n2 / len(got) if got else 0.0, "dolya3": n3 / len(got) if got else 0.0,
            "ne_poschitano": [r for r in rows if r["dev"] is None]}


def spec_of(key: tuple) -> str:
    return S.spec_str(key[0], key[1], key[2], key[3])


def table_text(cid: str, rows: list) -> str:
    sm = summary(rows)
    L = [f"соседи {cid}: всего {sm['vsego']}, посчитано {sm['poschitano']}", "ось | сосед | круг | " + " ".join(f"{x:>6}" for x in LABELS) + " | ±2 | ±3"]
    for r in rows:
        if r["dev"] is not None:
            L.append(f"{r['os']} | {r['id']} | K{r['krug']} | " + " ".join(f"{v:6.2f}" for v in r["dev"]) + f" | {'да' if r['ok2'] else 'нет'} | {'да' if r['ok3'] else 'нет'}")
    L += [f"доля в ±2 %: {sm['v2']} из {sm['poschitano']} ({100 * sm['dolya2']:.1f} %); в ±3 %: {sm['v3']} из {sm['poschitano']} ({100 * sm['dolya3']:.1f} %)"]
    L += ["не посчитаны (считает следующий круг по своей карточке): " + (", ".join(f"{r['os']} {spec_of(r['key'])}" for r in sm["ne_poschitano"]) or "нет")]
    return "\n".join(L) + "\n"


def cmd_sosedi(cid: str) -> str:
    return table_text(cid, rows_of(S.key_of_id(cid), computed(load_circles())))
