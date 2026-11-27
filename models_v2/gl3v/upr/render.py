"""Р2-U: текст U_REPORT.md и таблица U_TABLE.csv из чисел `nums.cell_stats` (ничего не вписано руками: числа — из рядов, N — из мета при записи)."""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.upr import spec as S

F = lambda x, nd=4: "—" if x is None or x != x else f"{x:.{nd}f}"  # noqa: E731
PCT = lambda a, b: (1 - a / b) * 100  # noqa: E731  «+» — первый ряд лучше (QLIKE меньше)


def variants(r: dict) -> list:
    """Три строки ячейки: точная, простая (кандидат), рекомендованная: (подпись, id, окно-ключ 'a'|'b')."""
    c, d = r["cell"], r["decision"]
    simple = "наиболее простая, достигающая цели" if d["simple"] else "кандидат (правило (10) не выполнено)"
    rec_id, rec = (c.uid, "b") if d["recommended"] == "простая" else (c.precise_full, "a")
    return [("точная", c.precise_full, "a"), (simple, c.uid, "b"), ("рекомендованная — " + d["recommended"], rec_id, rec)]


def row(r: dict, name: str, id_: str, k: str) -> list:
    f, d = r["full"], r["dev"]
    p = r["params"]["precise" if k == "a" else "simple"]
    dm = ("—", "—") if k == "a" else (F(r["p1_dev"]), F(r["p1_full"]))
    return [name, f"`{id_}`", str(p), F(f[k]["m17"]), f"{PCT(f[k]['m17'], f['a']['m17']):+.2f}", F(f["d1"][k]), F(d[k]["m17"]), *dm]


def table(r: dict) -> list:
    c = r["cell"]
    out = [f"### {c.label} — цель М17 full ≤ {r['goal']:.3f} (Ж-312)", "",
           "| вариант | ряд | параметры / входы | М17 full | к точной, % (+ лучше) | D1 full | М17 dev | DM NW p1 dev (точная лучше) | DM NW p1 full |",
           "|---|---|---|---|---|---|---|---|---|"]
    out += ["| " + " | ".join(row(r, *v)) + " |" for v in variants(r)]
    return out + [""]


def rule_table(res: list) -> list:
    out = ["| ячейка | М17 full простой ≤ цели | DM dev p1 ≥ 0.05 | простая по (10) | М17 простой / точной | рекомендованная |", "|---|---|---|---|---|---|"]
    yn = lambda b: "да" if b else "нет"  # noqa: E731
    for r in res:
        d = r["decision"]
        out.append(f"| {r['cell'].label} | {yn(d['ok_goal'])} ({F(r['full']['b']['m17'])} против {r['goal']:.3f}) | {yn(d['ok_dev'])} ({F(r['p1_dev'])}) | "
                   f"{yn(d['simple'])} | {d['ratio']:.4f} (граница {S.MAX_WORSE}) | **{d['recommended']}** |")
    return out + [""]


def robust_table(res: list) -> list:
    out = ["| ячейка | вариант | М17 full | медиана бумаг | худшая бумага | LOTO, размах | без 2020 | без 2022 | только 2020 | только 2022 | бумаг: лучше / хуже / равно точной |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        for k, nm in (("a", "точная"), ("b", "простая")):
            x, cr = r["full"][k], r["full"][k]["crisis"]
            cnt = "—" if k == "a" else f"{x['n_impr']} / {x['n_worse']} / {x['n_eq']}"
            out.append(f"| {r['cell'].label} | {nm} | {F(x['m17'])} | {F(x['median'])} | {F(x['max'])} ({x['max_ticker']}) | {F(x['loto']['range'])} | "
                       f"{F(cr['без 2020'])} | {F(cr['без 2022'])} | {F(cr['только 2020'])} | {F(cr['только 2022'])} | {cnt} |")
    ys = list(S.FULL_YEARS)
    out += ["", "М17 по годам:", "", "| ячейка | вариант | " + " | ".join(map(str, ys)) + " |", "|---|---|" + "---|" * len(ys)]
    for r in res:
        for k, nm in (("a", "точная"), ("b", "простая")):
            out.append(f"| {r['cell'].label} | {nm} | " + " | ".join(F(float(r["full"][k]["by_year"].get(y, float("nan"))), 3) for y in ys) + " |")
    return out + [""]


def why(r: dict, secs: dict) -> list:
    c, f, d, p = r["cell"], r["full"], r["decision"], r["params"]
    a, b = f["a"], f["b"]
    wy = lambda x: x["by_year"].idxmax()  # noqa: E731  худший год — наибольший М17
    sp = {k: "не измерена" if v is None else f"{v:.1f} с" for k, v in secs.items()}
    yb = int((b["by_year"] < a["by_year"]).sum())  # лет, где простая лучше (М17 меньше)
    g_all, g_x22 = PCT(b["m17"], a["m17"]), PCT(b["crisis"]["без 2022"], a["crisis"]["без 2022"])
    flip = (f" **Знак разности меняется без 2022 ({g_x22:+.2f} % против {g_all:+.2f} %): преимущество или отставание простой держится на 2022.**"
            if g_all * g_x22 < 0 else "")
    return [f"**{c.label}.** Решение: **{d['recommended']}**.",
            f"- Точность: М17 full простой {F(b['m17'])} против {F(a['m17'])} точной ({PCT(b['m17'], a['m17']):+.2f} %, + — простая лучше); цель {r['goal']:.3f} "
            f"{'достигается обеими' if a['m17'] <= r['goal'] else 'достигается только простой'}; D1 full {F(f['d1']['b'])} против {F(f['d1']['a'])}.",
            f"- Устойчивость: простая лучше точной у {b['n_impr']} бумаг из 17, хуже у {b['n_worse']}; по годам лучше в {yb} из {len(a['by_year'])}; "
            f"худший год простой {wy(b)} ({F(float(b['by_year'][wy(b)]), 3)}), точной {wy(a)} ({F(float(a['by_year'][wy(a)]), 3)}); "
            f"без 2022 — {F(b['crisis']['без 2022'])} против {F(a['crisis']['без 2022'])} ({g_x22:+.2f} %).{flip}",
            f"- Интерпретируемость: {p['simple']} против {p['precise']} {'параметров' if c.team == 'T1' else 'входов'}.",
            f"- Вычисления: простая {sp['simple']}, точная {sp['precise']} (секунды на ряд, T2 — среднее на зерно).",
            f"- Оговорка: p1 dev = {F(r['p1_dev'])} ≥ 0.05 означает «не обнаружено, что точная лучше», а не доказанное равенство.", ""]


def csv(res: list) -> str:
    rows = []
    for r in res:
        for nm, id_, k in variants(r):
            rows.append({"cell": r["cell"].key, "h": r["cell"].h, "variant": nm, "id": id_, "params": r["params"]["precise" if k == "a" else "simple"],
                         "m17_full": r["full"][k]["m17"], "d1_full": r["full"]["d1"][k], "m17_dev": r["dev"][k]["m17"],
                         "p1_dev": "" if k == "a" else r["p1_dev"], "p1_full": "" if k == "a" else r["p1_full"], "goal": r["goal"]})
    return pd.DataFrame(rows).to_csv(index=False, float_format="%.10g")
