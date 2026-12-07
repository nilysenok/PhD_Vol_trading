"""python3 -m models_v2.gl3v.lgbm_nht7 — выбор вида h5 по 2017–2018 общего ряда: `VYBOR.csv`, `VYBOR.md` («по правилу: X») и сверка членов с VIDY.md. Тест 2019 не читается."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.lgbm_nht7 import sel, spec


def fmt(x: float) -> str:
    return f"{x:.4f}".replace(".", ",")


def md(rows: list, pick: str, known: list) -> str:
    L = ["# VYBOR t19g: М17 2017–2018 (цель ≤ 31.12.2018)", "", "Плюс — лучше: меньше М17 = лучше. Строки 2019+ не читаются.", "",
         "| кандидат | чл | 17–18 | 2017 | 2018 | строк |", "|---|---|---|---|---|---|"]
    L += [f"| {r['cand']} | {r['n']} | {fmt(r['m17'])} | {fmt(r['y2017'])} | {fmt(r['y2018'])} | {r['rows']} |" for r in rows]
    L += ["", f"по правилу: {pick}", "", "## Члены по году даты (как VIDY.md)", "",
          "| член | VIDY 17 | здесь | VIDY 18 | здесь |", "|---|---|---|---|---|"]
    L += [f"| {m} | {fmt(v[0])} | {fmt(a[0])} | {fmt(v[1])} | {fmt(a[1])} |" for m, v, a in known]
    return "\n".join(L) + "\n"


def main() -> int:
    rows = sel.eval_candidates(sel.load_members(True))
    pick = sel.select({r["cand"]: r["m17"] for r in rows})
    yrs = sel.member_years(sel.load_members(False))
    known = [(m, spec.VIDY[m], yrs[m]) for m in spec.PATHS]
    spec.DOC.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(spec.DOC / "VYBOR.csv", index=False)
    text = md(rows, pick, known)
    assert max(len(s) for s in text.splitlines()) <= spec.WIDTH
    (spec.DOC / "VYBOR.md").write_text(text, encoding="utf-8")
    print(text)
    for m, v, a in known:
        ok = (round(a[0], 4) == v[0]) and (round(a[1], 4) == v[1])
        print(f"{m}: VIDY {v} здесь {tuple(round(x, 6) for x in a)} {'совпало' if ok else 'РАСХОЖДЕНИЕ'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
