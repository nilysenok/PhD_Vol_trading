"""HARJ-CENTR, К6: таблица соседей клетки в `.md` (таблицы не шире 60 знаков; имена клеток — номерами со списком под таблицами) и `.csv` — `--sosedi ID --out ПРЕФИКС` пишет `ПРЕФИКС.md` и `ПРЕФИКС.csv`.
Числа — те же, что у `--sosedi ID` (`ct_sosedi.rows_of`, `summary`): по уже посчитанным клеткам кругов ≥ 12 и базовой; ничего не считается заново. Строка 0 — сама клетка (в доли соседей не входит)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import ct_metr as M, ct_sosedi as N, ct_spec as S, ct_vyhody as VY

F, DEV = VY.f, N.DEV_COLS
FLAG = lambda ok: "да" if ok else "нет"  # noqa: E731


def centre_row(key: tuple, comp: dict) -> dict:
    r = comp.get(N.rk(key))
    return {"os": "центр", "key": key, "id": r["id"] if r else S.spec_str(*key), "krug": r["krug"] if r else None, "dev": r["dev"] if r else None,
            "ok2": bool(r) and M.within(r["dev"], 2.0), "ok3": bool(r) and M.within(r["dev"], 3.0)}


def csv_text(rows: list) -> str:
    out = [{"nomer": i, "os": r["os"], "id": r["id"], "krug": r["krug"]} | {c: (None if r["dev"] is None else r["dev"][j]) for j, c in enumerate(DEV)} | {"v_2": r["ok2"], "v_3": r["ok3"], "poschitano": r["dev"] is not None} for i, r in enumerate(rows)]
    return pd.DataFrame(out).to_csv(index=False)


def md_text(cid: str, title: str, rows: list) -> str:
    """`rows[0]` — центр, дальше соседи в порядке `ct_sosedi.neighbors`."""
    nb = rows[1:]
    sm = N.summary(nb)
    got = [(i, r) for i, r in enumerate(rows) if r["dev"] is not None]
    t1 = VY.table(["№", "ось", "F1", "F5", "F22", "±2", "±3"], [[str(i), r["os"]] + [F(v) for v in r["dev"][:3]] + [FLAG(r["ok2"]), FLAG(r["ok3"])] for i, r in got])
    t2 = VY.table(["№", "ось", "T1", "T5", "T22"], [[str(i), r["os"]] + [F(v) for v in r["dev"][3:]] for i, r in got])
    L = [f"# {title}", "", f"Клетка {cid} (строка 0) и её соседи по определению карточки круга 12, п. 6: степень ± 0,0125; окно ± 3 мес.; порог фильтра — соседнее значение ряда; один добавленный лаг из {{1, 2, 3, 5, 10, 22}} или один удалённый свой. "
         "Числа — по уже посчитанным клеткам (`STUPENI.csv` кругов 12+ и базовая); отклонения от целей, %, чтение А; F — full, T — тест 2019, цифра — горизонт; ±2 и ±3 — все шесть чисел в пределах 2 и 3 %.", "",
         f"Соседей {sm['vsego']}, посчитано {sm['poschitano']}. В ±2 %: {sm['v2']} из {sm['poschitano']} ({F(100 * sm['dolya2'], 1)} %); в ±3 %: {sm['v3']} из {sm['poschitano']} ({F(100 * sm['dolya3'], 1)} %).", "",
         "## Full и флаги", ""] + t1 + ["", "## Тест 2019", ""] + t2 + ["", "## Номер — клетка", ""]
    L += [f"{i} — {r['os']}: {r['id']}" + ("" if r["dev"] is not None else " (не посчитана)") for i, r in enumerate(rows)]
    return "\n".join(L) + "\n"


def cmd_out(cid: str, prefix: str, title: str | None = None) -> list:
    key = S.key_of_id(cid)
    comp = N.computed(N.load_circles())
    rows = [centre_row(key, comp)] + N.rows_of(key, comp)
    md, cs = Path(prefix + ".md"), Path(prefix + ".csv")
    md.write_text(md_text(cid, title or f"Соседи {cid}", rows), encoding="utf-8")
    cs.write_text(csv_text(rows), encoding="utf-8")
    sm = N.summary(rows[1:])
    return [f"соседи {cid}: всего {sm['vsego']}, посчитано {sm['poschitano']}; в ±2 %: {sm['v2']}; в ±3 %: {sm['v3']}; записано {md} и {cs}"]
