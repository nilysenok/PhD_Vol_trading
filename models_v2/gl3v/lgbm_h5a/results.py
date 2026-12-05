"""Результат ворот h5: М17 full версии и базы GF175 на тех же строках, по годам 2017–2025, по зёрнам, число изменённых строк, правило.

Правило ворот (записано дирижёром в журнале до счёта): ПРОЙДЕНЫ, если М17 full версии ≤ М17 full GF175 на тех же строках. Эффект — в процентах, плюс — версия лучше.
Все числа пересчитываются из записанного ряда (`recompute`); `--check` сверяет их с VOROTA_REZULTAT.csv / .md.
"""
from __future__ import annotations

import json
import time

import pandas as pd

from models_v2.gl3v.lgbm_h5a import dev, score, spec

YEARS = tuple(range(2017, 2026))
RULE = "М17 full версии ≤ М17 full GF175 на тех же строках"
COLUMNS = ("candidate", "status", "code_sha256", "m17_full", "base_m17_full", "effect_pct", "rule", "n_rows", "by_year", "by_seed", "changed", "base_known", "series_sha256",
           "seconds", "written")
TOL = 1e-9
CHECKED_NUM = ("m17_full", "base_m17_full", "effect_pct")
CHECKED_STR = ("status", "n_rows", "by_year", "by_seed", "changed", "rule")


def effect(cand: float, base: float) -> float:
    return 100.0 * (1.0 - cand / base)


def _js(d: dict) -> str:
    return json.dumps(d, sort_keys=True, ensure_ascii=False)


def summarize(S: pd.DataFrame) -> dict:
    """Числа результата из ряда по зёрнам (годы даты 2017–2025, строки RV > 0)."""
    fr = dev.frames_of(S)
    Lc, Lb = score.table(fr, "G", spec.FIRST, spec.LAST), score.table(fr, "F", spec.FIRST, spec.LAST)
    mc, mb = score.m17_of(Lc, YEARS), score.m17_of(Lb, YEARS)
    by_year = {str(y): {"cand": score.m17_of(Lc, [y]), "base": score.m17_of(Lb, [y]), "rows": int((Lc["year"] == y).sum())} for y in YEARS}
    for v in by_year.values():
        v["effect_pct"] = effect(v["cand"], v["base"])
    by_seed, changed = {}, {}
    for s, f in zip(spec.SEEDS, fr):
        c, b = score.m17_frames([f], "G", spec.FIRST, spec.LAST, YEARS), score.m17_frames([f], "F", spec.FIRST, spec.LAST, YEARS)
        by_seed[str(s)] = {"cand": c, "base": b, "effect_pct": effect(c, b)}
        m = ((f["date"] >= spec.FIRST) & (f["date"] <= spec.LAST) & (f["rv"] > 0)).to_numpy()
        n, k = int(m.sum()), int(((f["G"].to_numpy() != f["F"].to_numpy()) & m).sum())
        changed[str(s)] = {"rows": n, "changed": k, "share": k / n}
    return {"m17_full": mc, "base_m17_full": mb, "effect_pct": effect(mc, mb), "n_rows": int(len(Lc)), "by_year": _js(by_year), "by_seed": _js(by_seed), "changed": _js(changed),
            "status": "пройдены" if mc <= mb else "не пройдены", "rule": RULE}


def collect(S: pd.DataFrame, sha: str, series_sha: str, seconds: float) -> dict:
    return summarize(S) | {"candidate": spec.NAME, "code_sha256": sha, "base_known": spec.BASE_M17_FULL, "series_sha256": series_sha, "seconds": round(seconds, 1),
                           "written": time.strftime("%Y-%m-%d %H:%M:%S")}


def to_csv(res: dict) -> str:
    return pd.DataFrame([{k: res[k] for k in COLUMNS}]).to_csv(index=False, lineterminator="\n", float_format="%.12g")


def render(res: dict) -> str:
    """VOROTA_REZULTAT.md — детерминированно из числовых полей результата."""
    by_year, by_seed, ch = json.loads(res["by_year"]), json.loads(res["by_seed"]), json.loads(res["changed"])
    yr = "".join(f"| {y} | {v['rows']} | {v['base']:.6f} | {v['cand']:.6f} | {v['effect_pct']:+.3f} |\n" for y, v in by_year.items())
    sd = "".join(f"| {s} | {v['base']:.6f} | {v['cand']:.6f} | {v['effect_pct']:+.3f} | {ch[s]['changed']} из {ch[s]['rows']} ({100 * ch[s]['share']:.2f} %) |\n" for s, v in by_seed.items())
    return (f"# Ворота {res['candidate']} (h5): {res['status'].upper()}\n\nПравило (записано до счёта): {res['rule']}.\n\n"
            f"| | М17 full |\n|---|---|\n| {res['candidate']} | {float(res['m17_full']):.6f} |\n| GF175 (база, те же строки) | {float(res['base_m17_full']):.6f} |\n\n"
            f"Эффект (плюс — версия лучше): {float(res['effect_pct']):+.3f} %. Строк в М17 (RV > 0, 2017–2025): {res['n_rows']}. Известный ответ базы: {float(res['base_known']):.6f} (itog/ITOG.md: 0,6257).\n\n"
            f"## По годам даты (М17 года)\n\n| год | строк | GF175 | версия | эффект, % |\n|---|---|---|---|---|\n{yr}\n"
            f"## По зёрнам (М17 full зерна) и число изменённых строк\n\n| зерно | GF175 | версия | эффект, % | изменено |\n|---|---|---|---|---|\n{sd}\n"
            f"Код: {res['code_sha256']}; ряд full: {res['series_sha256']}. Одно открытие; версии между собой по full не отбираются.\n")


def line(res: dict) -> str:
    return (f"ворота {res['candidate']}: {res['status'].upper()}; М17 full версии {float(res['m17_full']):.6f}, GF175 {float(res['base_m17_full']):.6f} (известный ответ {res['base_known']}), "
            f"эффект {float(res['effect_pct']):+.3f} %; по годам {[(y, round(v['effect_pct'], 3)) for y, v in json.loads(res['by_year']).items()]}; "
            f"по зёрнам {[(s, round(v['effect_pct'], 3)) for s, v in json.loads(res['by_seed']).items()]}; изменено строк {[(s, v['changed']) for s, v in json.loads(res['changed']).items()]}")
