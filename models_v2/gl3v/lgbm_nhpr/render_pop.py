"""Текст `POPYTKI.md` и числа открытий full. Числа open-full: записи `VERSII.csv` (восемь версий), ряды `bylo.LGBM` (BAG, BAGK1), ряд S0, ряды этого пакета (новые)."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from ..lgbm_h5a import score
from ..lgbm_nhc import bylo, chtenie
from ..lgbm_nhsr import series
from . import calc, spec
from .render import HEAD, fmt, md

S0_FILE = spec.NH / "tik/s0full/S0-1.CLEAN.h22.full.parquet"
RULES = {
    "выбор по валидации 2018 P19": "вид P по валидации 2018; первое открытие теста h5",
    "действующие параметры, исправленное окно P14": "действующая модель с исправленным окном (в журнале — просмотр члена N)",
    "H5-NH5.P.t19": "вид P по валидации 2018 (Т79)",
    "H5-T3.P.A.t19": "вид P с дообучением на 2018 (Т83; правило Л-038 до счёта)",
    "H5-T2.N+O.t19": "смесь N+O по 2017–2018 общего ряда (Л-039 до счёта); правило записано после просмотра годовых чисел 2019",
    "H1-N.OBA.PO.T19": "вид PO по валидации 2018 (Т79); оговорка — выигрыш в апреле 2018",
    "H1-N.OBA.P.T19": "строка сравнения по Т75 (вид P, как у full)",
    "H22-NH.P.t19": "вид P по валидации 2018 (Т79); одной командой версии без сигнала и с сигналом K1",
}


ALIAS = {"выбор по валидации 2018 P19": "P19 (вал. 2018)", "действующие параметры, исправленное окно P14": "P14 (действующие)"}


def full_numbers(M: dict) -> dict:
    """версия (ключ VOROTA) -> М17 full, чтение А (строка таблицы); у новых — из рядов пакета (`M`)."""
    out = {}
    for r in pd.read_csv(spec.REPO / "docs/plany/lgbm/itog/VERSII.csv").itertuples():
        m = re.search(r"М17 full (\d,\d+)", str(r.role))
        if r.src in ("session", "session_seeds") and m:
            out[r.id] = fmt(float(m.group(1).replace(",", ".")))
    for vid, _, rel, tcol, fcols, _ in bylo.LGBM:
        if vid.startswith("H22-60"):
            d, _, _ = bylo.lgbm_series(vid, rel)
            out[vid] = fmt(chtenie.m17(d, "A", "full", tcol, fcols)["m17"])
    a = {c: calc.period(M[("full", c, "new")], "2017–2025", "A") for c in ("h1", "h5", "h22", "h22k")}
    out |= {"H1-N.OBA.P": fmt(a["h1"]), "H5-NHS.DS.full": fmt(a["h5"]), "H22-NHS.DS.full": f"{fmt(a['h22'])} *"}
    out["_k1"] = fmt(a["h22k"])
    d, _ = series.read(S0_FILE, ["date", "ticker", "rv", "f", "seed"])
    d["lf"] = np.log(d["f"])  # S0 — ансамбль зёрен: прогноз — геометрическое среднее (0,903371), а не среднее потерь зёрен (0,906736)
    g = d.groupby(["date", "ticker"], as_index=False).agg(rv=("rv", "first"), lf=("lf", "mean"))
    out["S0-1.CLEAN.h22"] = fmt(score.m17_of(score.table([g.assign(f=np.exp(g["lf"]))[["date", "ticker", "rv", "f"]]], "f"), spec.Y_FULL))
    return out


def _hm(t: str) -> str:
    return f"{t[8:10]}.{t[5:7]} {t[11:]}"


def popytki_md(V, L, O, R, F, T, S, C, numbers: dict, exp: dict) -> str:
    rows = [["открытий full всего", exp["full_total"], C["full_total"]], ["открытий full в блоке 07.12", exp["full_block"], C["full_block"]], ["из них справочных", exp["full_block_ref"], C["full_block_ref"]],
            ["открытий теста 2019 в блоке", exp["test_block"], C["test_block"]], ["просмотров членов (журнал)", exp["views"], C["views"]], ["ступеней dev и валидаций", exp["steps"], C["steps"]]]
    ok = all(int(a) == int(b) for _, a, b in rows) and C["journal_steps"] == C["steps"]
    out = ["# Счёт попыток и открытий (из первичных файлов)\n", HEAD, f"Сверка с ожиданием дирижёра: {'сходится' if ok else 'НЕ СХОДИТСЯ — см. таблицу'}.\n",
           md(["что", "ждали", "по файлам"], rows)]
    out += ["## Открытия full: вся линия (14)\n", md(["№", "версия", "время", "М17 А"], [[r.n, r.version, _hm(r.time), numbers.get(r.version, "–")] for r in F.itertuples()]),
            "## Открытия full: блок 07.12 (4)\n", md(["№", "версия", "время", "М17 А"], [[r.n, r.version + (" (справ.)" if r.reference else ""), _hm(r.time), numbers.get(r.version, "–")] for r in F[F["block"]].itertuples()]),
            f"\\* без сигнала; с сигналом K1 — {numbers['_k1']} (то же открытие № 13).\n",
            "Источники: `docs/plany/lgbm/VOROTA.csv` (строка «разрешено»), замок `GATE_STARTED*` / `*.GATE_LOCK` (время), числа — `VERSII.csv` и ряды. Оборванная попытка S0 (21:32:52, числа нет) — замок в `arhiv_obryv_2142`, не открытие.\n",
            "## Открытия теста 2019 (8)\n", md(["№", "время", "h", "версия", "М17"], [[r.n, _hm(r.time), r.h, ALIAS.get(r.version, r.version), fmt(r.m17, 4) if r.m17 == r.m17 else "0,4153*"] for r in T.itertuples()]),
            "\\* h22: записи числа в `OPENINGS*` нет, есть замок 18:55:54; число 0,415257 (с сигналом 0,396870) — из ряда теста, не из записи.\n",
            "Правило выбора каждого шага:\n"] + [f"- {r.n}. `{r.version}`: {RULES.get(r.version, '')}" for r in T.itertuples()]
    out += ["\nЦепочка h5: 0,4189 → 0,3863 → 0,3778 → 0,3773 → 0,3711 (пятое открытие теста для h5; правило выбора записано после просмотра годовых чисел 2019).\n",
            "Просмотры членов (журнал Л-041): `N` 0,386252 — в первичных файлах это запись №2 цепочки h5 (OPENINGS.jsonl 16:34:15, 0,386251682); `O` 0,365813 — записи в первичных файлах нет, только журнал. Считать N отдельно от записи №2 нельзя: это одно событие.\n",
            "## Повторы без открытия\n", md(["время", "что", "Δ"], [[_hm(r.time), r.what[:30], f"{r.delta:.1e}"] for r in R.itertuples()]),
            "Пересчёты проверяющих (В29-PROV3, В30-PROV4, В31-PROV5, В32-PROV6, В33-PROV7, В34-PROV8): первичных файлов нет, только журнал Л-037…Л-041; открытиями не считаются (Т86).\n",
            "## Ступени на dev и валидациях (журнал)\n", md(["запись", "что", "n"], [[r.record, r.what, r.n] for r in S.itertuples()]),
            f"Сумма {C['steps']}; в журнале (Л-040, «Счётчики блока»): {C['journal_steps']}. Ступень — один кандидат или вид, оценённый на dev или валидации; тест 2019 не входит.\n",
            "## Все строки VOROTA.csv (22)\n", md(["версия", "вид", "дата"], [[r.candidate[:22], r.kind, r.date] for r in V.itertuples()]),
            f"Строк с тестом 2019: {C['vorota_test_rows']}; из них две — сбой 19:00 (замок оборван, числа нет) и повтор 19:12. Двух открытий 16:34 в VOROTA нет (прогон до механизма ворот; запись — `nh/t19/OPENINGS.jsonl`).\n",
            f"## Замки (все {C['locks']}; оборванных {C['locks_aborted']})\n", md(["версия", "вид", "время", "статус"], [[r.candidate[:16], r.kind.replace("строки ", "стр. "), _hm(r.time), "обрыв" if r.aborted else "ок"] for r in L.itertuples()])]
    return "\n".join(out)
