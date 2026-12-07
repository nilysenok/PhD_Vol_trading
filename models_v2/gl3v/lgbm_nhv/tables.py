"""Таблица VAL18.csv / VAL18.md (≤ 60 знаков) и строки «по правилу: X» по результатам `VAL18_h{h}_{вид}.json`. Выбор делает `spec.select`; открытие теста не делается."""
from __future__ import annotations

import json

import pandas as pd

from models_v2.gl3v.lgbm_nhv import spec


def comma(x: float, nd: int = 6) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def rows() -> list:
    out = []
    for h in spec.HORIZONS:
        for v in spec.ALL_VIEWS:
            p = spec.part_path(h, v)
            if p.exists():
                d = json.loads(p.read_text())
                by = d["by_seed"]
                out.append({"h": h, "view": v, "m17_val18": d["m17"], "rows": d["rows"], **{f"s{s}": by[str(s)] if str(s) in by else by[s] for s in spec.SEEDS}})
    return out


def rule_lines(rs: list) -> list:
    lines = []
    for h in spec.HORIZONS:
        sc = {r["view"]: r["m17_val18"] for r in rs if r["h"] == h and r["view"] in spec.VIEWS}
        if set(sc) == set(spec.VIEWS):
            best, pick = min(sc.values()), spec.select(sc)
            near = [v for v in spec.VIEWS if sc[v] <= best * (1 + spec.TIE_REL)]
            lines.append(f"h{h} по правилу: {pick}" + (f" (в пределах 0,1 %: {','.join(near)})" if len(near) > 1 else ""))
    return lines


def md(rs: list) -> str:
    head = ["| h | вид | М17 вал.18 | строк | по зёрнам 42/43/44 |", "|--:|:--|--:|--:|:--|"]
    body = [f"| {r['h']} | {r['view']} | {comma(r['m17_val18'])} | {r['rows']} | " + "/".join(comma(r[f"s{s}"], 3) for s in spec.SEEDS) + " |" for r in rs]
    note = ["", "N — действующая версия без опоры, тот же код.", "h22 — версия без сигнала; с сигналом не считалась."]
    return "\n".join(["# VAL18: валидация 2018 прогона теста 2019", ""] + head + body + note + [""] + rule_lines(rs)) + "\n"


def main() -> int:
    rs = rows()
    if not rs:
        print("нет результатов")
        return 1
    pd.DataFrame(rs).to_csv(spec.DOC / "VAL18.csv", index=False)
    text = md(rs)
    (spec.DOC / "VAL18.md").write_text(text, encoding="utf-8")
    print(text)
    lines = rule_lines(rs)
    return 0 if len(lines) == 3 and max(len(x) for x in text.splitlines()) <= 60 else 1
