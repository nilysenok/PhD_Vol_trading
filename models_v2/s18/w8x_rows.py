"""W8_X: строки W8_MAIN — главные строки вне `w1_eval`, строки семейства и справочные из `EVAL_STATS.csv`, рекорд, диагностики дня 24.02.2022 и 2023–2025 (план разд. 3–4).
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD. Одно определение статистик — `a_eval_tab._row` (Δ % QLIKE базы, минус — лучше; бутстрап B = 10 000, блок 20, seed 0; DM NW лаг 8, односторонний «ряд лучше базы»).
Главная строка: h = новый ряд, b = сохранённый канал (без обращения знака); p Холма = `holm_n([p_DM], N)`, N из ключа регистрации своей команды (№ 103, № 178); SPA — блок из одной строки."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.s16 import x1_w1_stat as SS
from models_v2.s16 import x1_w5_eval_t as T5
from models_v2.s18 import a_eval_stat as S
from models_v2.s18 import a_eval_tab as AT
from models_v2.s18 import ac_eval_tab as AC
from models_v2.s18 import w1_eval_tab as ET
from models_v2.s18 import w6dx_out as IO
from models_v2.s18 import w8x_cfg as G

DAY = np.datetime64("2022-02-24")
STAT = ("qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "p_boot")
COLS = ["team", "kind", "hypothesis", "series", "base", "n", "qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "p_dm_lag5", "p_boot", "p_spa_c", "p_holm_N", "n_holm", "nominal", "ident", "verdict",
        "c_day_20220224", "delta_minus_c", "delta_wo_day", "p_dm_wo_day", "c_2023_2025", "c_rest", "delta_2023_2025", "p_dm_2023_2025", "delta_rest", "p_dm_rest"]


def _pack(team: str, kind: str, hid: str, r: dict, **kw) -> dict:
    row = dict(team=team, kind=kind, hypothesis=hid, series=r["series"], base=r["base"], p_spa_c=np.nan, p_holm_N=np.nan, n_holm=np.nan, ident="", verdict="")
    row.update({k: r[k] for k in ("n", "p_dm_lag5") + STAT})
    row.update(kw)
    row["nominal"] = "да" if row["delta_pct"] < 0 and row["p_dm"] < S.ALPHA else "нет"
    return row


def main_row(team: str, hid: str, h: str, b: str, ls: dict, tp, N: int) -> dict:
    r = AT._row("main", "M", hid, h, b, ls, tp, np.ones(len(tp), bool))
    spa = float(ET.spa_blocks(ls, [(hid, h, b)])[b][1]["p_c"])
    ph = float(S.holm_n([r["p_dm"]], N)[0])
    return _pack(team, "main", hid, r, p_spa_c=spa, p_holm_N=ph, n_holm=N, verdict=AC.verdict(r["delta_pct"], ph, spa, b))


def record_row(team: str, h: str, b: str, ls: dict, tp) -> dict:
    r = AT._row("record", "M", "rec|%s|%s" % (h, b), h, b, ls, tp, np.ones(len(tp), bool))
    return _pack(team, "record", "rec|%s|%s" % (h, b), r, verdict="справочно, вне семейства и без поправки")


def ident(row: dict, st: pd.DataFrame) -> str:
    """Тождество со справочной строкой `ref|h|b` оценщика: «да» / «нет строки» / «нет» (отказ записи)."""
    f = st[(st["kind"] == "reference") & (st["hypothesis"] == "ref|%s|%s" % (row["series"], row["base"]))]
    if not len(f):
        return "нет строки"
    return "да" if all(IO.same(row[k], f.iloc[0][k]) for k in STAT) else "нет"


def stat_rows(team: str, N: int, st: pd.DataFrame) -> list:
    """Строки семейства (Холм N оценщика) и справочные (Бонферрони min(1, N·p), N из ключа своей команды) — из EVAL_STATS.csv, который проверен `w1_eval --check`."""
    rows = []
    for r in st[(st["kind"] == "main") & (st["window"] == "M")].to_dict("records"):
        rows.append(_pack(team, "family", r["hypothesis"], r, p_spa_c=r["p_spa_c"], p_holm_N=float(r["p_holm_N"]), n_holm=int(r["n_holm"]), verdict=str(r["verdict"])))
    for r in st[st["kind"] == "reference"].to_dict("records"):
        pb = min(1.0, N * float(r["p_dm"]))
        v = ("численно не лучше базы; не подтверждено" if not r["delta_pct"] < 0 else "справочно: лучше базы; подтверждено по Бонферрони N (сравнение, не механизм)" if pb < S.ALPHA
             else "численно лучше базы; не подтверждено (Бонферрони N ≥ 0,05)")
        rows.append(_pack(team, "reference", r["hypothesis"], r, p_holm_N=pb, n_holm=N, verdict=v))
    return rows


def _sub(lh, lb, m) -> tuple:
    b = float(lb[m].mean())
    return 100.0 * (float(lh[m].mean()) - b) / b, float(S.dm_nw(lb[m], lh[m], S.nw_lag(int(m.sum())))["p_one"])


def diag(h: str, b: str, ls: dict, tp, years: bool) -> dict:
    """Вклад 24.02.2022 c = 100·(l_h − l_b)(день)/(n·Q_b), Δ − c, Δ и p DM на 2197 датах; при `years` — вклад 2023–2025 и остальных участков (тождество 1e-10)."""
    lh, lb, n = ls[h], ls[b], len(tp)
    i = np.flatnonzero(tp.to_numpy("datetime64[D]") == DAY)
    if len(i) != 1:
        raise SystemExit("дата t⁺ 2022-02-24 не найдена однозначно — отказ")
    qb = float(lb.mean())
    dl, c = 100.0 * (float(lh.mean()) - qb) / qb, 100.0 * float(lh[i[0]] - lb[i[0]]) / n / qb
    m = np.ones(n, bool)
    m[i[0]] = False
    out = dict(c_day_20220224=c, delta_minus_c=dl - c)
    out["delta_wo_day"], out["p_dm_wo_day"] = _sub(lh, lb, m)
    if years:
        mk = T5.masks(tp)
        ym = mk["2023"] | mk["2024"] | mk["2025"]
        c3 = SS.contrib(lh, lb, {k: mk[k] for k in ("2023", "2024", "2025")})
        c325, direct = sum(c3.values()), 100.0 * float((lh[ym] - lb[ym]).sum()) / (n * qb)
        if abs(c325 - direct) > 1e-10:
            raise SystemExit("вклад 2023–2025: сумма лет ≠ прямой сумме (%s против %s) — отказ" % (c325, direct))
        out.update(c_2023_2025=c325, c_rest=dl - c325)
        out["delta_2023_2025"], out["p_dm_2023_2025"] = _sub(lh, lb, ym)
        out["delta_rest"], out["p_dm_rest"] = _sub(lh, lb, ~ym)
    return out


def finish(rows: list, ls: dict, tp) -> pd.DataFrame:
    for r in rows:
        r.update(diag(r["series"], r["base"], ls, tp, (r["series"], r["base"]) in G.YEAR_ROWS and r["kind"] in ("main", "family")))
    return pd.DataFrame(rows).reindex(columns=COLS)
