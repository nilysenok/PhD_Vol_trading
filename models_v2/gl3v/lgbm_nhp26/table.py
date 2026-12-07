"""Таблица двух периодов `DVA_PERIODA.md` / `.csv` (≤ 60 знаков) и `--check`. Версия без результата получает «строка 2026 не определена: <причина>» — числа не подставляются."""
from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pandas as pd

from models_v2.gl3v.lgbm_nhp26 import guard, score, spec

WIDTH = 60
NAMES = {"h1": "h1 LGBM", "h5": "h5 LGBM", "h22": "h22 б/с LGBM", "h22k": "h22 с/с LGBM"}


def results() -> dict:
    """{ключ версии: результат} из JSON запусков (нет файла — версия не определена, причина в отказе)."""
    out = {}
    for hz, keys in spec.RUNS.items():
        p = spec.paths(hz)
        if Path(p["res_json"]).is_file():
            d = json.loads(Path(p["res_json"]).read_text(encoding="utf-8"))
            out |= {k: d[k] for k in keys}
        else:
            why = Path(p["abort"]).read_text(encoding="utf-8").splitlines()[0] if Path(p["abort"]).is_file() else "запуск не выполнен"
            out |= {k: {"undefined": why} for k in keys}
    return out


def build() -> tuple:
    """(markdown, csv-кадр): LGBM и новая HAR-J рядом в тех же двух периодах плюс строка «январь–февраль 2026»."""
    res, rows, md = results(), [], ["| версия | 2017–2025 | 2017 — 03.02.26 | янв–фев 26 |", "|---|---|---|---|"]
    und, cnt = [], ["| версия | строк | бумаг |", "|---|---|---|"]
    for k in ("h1", "h5", "h22", "h22k"):
        r, h = res[k], spec.VERSIONS[k][1]
        if "undefined" in r:
            und.append(f"{NAMES[k]}: строка 2026 не определена: {r['undefined']}")
            rows.append({"версия": NAMES[k], "М17_2017_2025": "", "М17_2017_03.02.2026": "", "М17_янв_фев_2026": "", "строк_2026": "", "бумаг_2026": "", "примечание": r["undefined"]})
            continue
        rows.append({"версия": NAMES[k], "М17_2017_2025": r["full"], "М17_2017_03.02.2026": r["period"], "М17_янв_фев_2026": r["jf"], "строк_2026": r["n_jf"], "бумаг_2026": r["t_jf"], "примечание": ""})
        md.append(f"| {NAMES[k]} | {r['full']:.6f} | {r['period']:.6f} | {r['jf']:.6f} |")
        cnt.append(f"| {NAMES[k]} | {r['n_jf']} | {r['t_jf']} |")
        if k != "h22k":
            hj = score.harj_periods(h)
            md.append(f"| h{h} HAR-J K14 | {hj['full']:.6f} | {hj['period']:.6f} | {hj['jf']:.6f} |")
            rows.append({"версия": f"h{h} HAR-J K14", "М17_2017_2025": hj["full"], "М17_2017_03.02.2026": hj["period"], "М17_янв_фев_2026": hj["jf"], "строк_2026": hj["n_jf"], "бумаг_2026": hj["t_jf"], "примечание": ""})
            cnt.append(f"| h{h} HAR-J K14 | {hj['n_jf']} | {hj['t_jf']} |")
    head = ["# М17 в двух периодах (QLIKE, меньше — лучше)", ""]
    note = _wrap("Строка «январь–февраль 2026 (05.01–03.02.2026)»: число строк и бумаг в ней.")
    tail = _wrap("Чтение А: год по дате прогноза; 2026 — отдельный столбец, пул строк (не среднее по годам). По строкам 2026 ничего не отбиралось.")
    text = [*head, *md, "", *note, "", *cnt, "", *[ln for u in und for ln in _wrap(u)], *tail, ""]
    return "\n".join(text), pd.DataFrame(rows)


def _wrap(s: str) -> list:
    return textwrap.wrap(s, WIDTH - 2)


def write() -> None:
    md, df = build()
    Path(spec.DOC).mkdir(parents=True, exist_ok=True)
    (Path(spec.DOC) / "DVA_PERIODA.md").write_text(md, encoding="utf-8")
    df.to_csv(Path(spec.DOC) / "DVA_PERIODA.csv", index=False)


def check() -> list:
    """Список проблем (пусто — всё сошлось): HAR-J = запискам, М17 2017–2025 = воротам, ряды ≤ 2026-02-03 и часть 2017–2025 = ряду ворот, ширина таблицы ≤ 60."""
    bad, res = [], results()
    for h, (a, b) in spec.HARJ_NOTE.items():
        hj = score.harj_periods(h)
        for got, want, nm in ((hj["full"], a, "2017–2025"), (hj["period"], b, "2017 — 03.02.2026"), (hj["jf"], spec.HARJ_JF[h], "янв–фев 2026")):
            if abs(got - want) > 5.1e-7:
                bad.append(f"HAR-J h{h} {nm}: пересчёт {got:.6f} ≠ записке {want:.6f}")
    for k, r in res.items():
        if "undefined" in r:
            bad.append(f"{k}: {r['undefined']}")
        elif abs(r["full"] - spec.VERSIONS[k][3]) > spec.TOL_M17:
            bad.append(f"{k}: М17 2017–2025 {r['full']:.6f} ≠ воротам {spec.VERSIONS[k][3]}")
    for hz in spec.RUNS:
        sp = spec.paths(hz)["series"]
        if Path(sp).is_file():
            s = pd.read_parquet(sp)
            try:
                guard.check_dates(s, f"ряд h{hz}")
            except spec.Refusal as e:
                bad.append(str(e))
    md = Path(spec.DOC) / "DVA_PERIODA.md"
    if not md.is_file():
        bad.append("нет DVA_PERIODA.md")
    else:
        bad += [f"строка шире {WIDTH}: {ln}" for ln in md.read_text(encoding="utf-8").splitlines() if len(ln) > WIDTH]
    return bad
