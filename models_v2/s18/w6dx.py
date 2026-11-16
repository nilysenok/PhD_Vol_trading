"""W6_DX: диагностика Q1 и Q2 по сохранённым прогнозам, без переобучения (Ж-283 п. 2–3; поручение координатора 16.11). Пишет только `docs/otchety/harj_struct/W6_DX/`.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, диагностика, не независимое подтверждение. Ряды W1–W6 только читаются; Q1/Q2 не переобучаются; дата 24.02.2022 из основной оценки не удаляется.
Одно определение статистик — функции `wq_full` / `a_eval_tab` / `a_eval_stat` (Δ в % QLIKE базы, минус — ряд лучше; интервал 90 % B = 10 000, блок 20, seed 0; DM NW односторонний).
Таблицы: DX_TABLE (сверка с FULL_TABLE и EVAL_STATS), DX_YEARS (периоды EVAL_YEARS, вклады, p DM «диагностика, без поправки»), DX_DAY (24.02.2022), DX_DIST (дневные выигрыши и проигрыши);
REPORT.md — `w6dx_doc`, только из таблиц. Строки Q2 против Q2L — только при `W7-Q2L.parquet` и ключе `S.W7.R.registered` (план W7: H-R1 = Q2 против Q2L, Холм N из ключа, SPA; иначе `--write` отказывает).
Запуск: python3 -W ignore -m models_v2.s18.w6dx --preview | --write | --check (только чтение: пересчёт и сверка с файлами)"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import json  # noqa: E402
import sys  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from models_v2.s16 import x1_w5_eval_t as T5  # noqa: E402
from models_v2.s18 import a_eval_stat as S  # noqa: E402
from models_v2.s18 import a_eval_tab as AT  # noqa: E402
from models_v2.s18 import a_eval_yr as AY  # noqa: E402
from models_v2.s18 import ac_eval_tab as AC  # noqa: E402
from models_v2.s18 import w1_eval_cfg as C  # noqa: E402
from models_v2.s18 import w1_eval_tab as ET  # noqa: E402
from models_v2.s18 import w1_reg as REG  # noqa: E402
from models_v2.s18 import w6dx_dist as DI  # noqa: E402
from models_v2.s18 import w6dx_doc as DOC  # noqa: E402
from models_v2.s18 import w6dx_out as IO  # noqa: E402
from models_v2.s18 import wf_data as WFD  # noqa: E402
from models_v2.s18 import wq_full as WQ  # noqa: E402

ROOT = WQ.ROOT
OUT = ROOT / "docs/otchety/harj_struct/W6_DX"
TABS = ("DX_TABLE", "DX_YEARS", "DX_DAY", "DX_DIST")
REPORT = OUT / "REPORT.md"
Q2L = WQ.H / "W7/R/W7-Q2L.parquet"
ADMIT = ROOT / "docs/otchety/harj_struct/W6/Q/ADMIT.json"
K_REG, H_R1 = "S.W7.R.registered", ("W6-Q2", "W7-Q2L")
MAINS, BASES = ("W6-Q1", "W6-Q2"), ("S-RCK", "W1-A", "W4-O1a", "K2", "K3")
NAMES = {**WQ.NAMES, "W6-Q1L": "Q1L (без квадратов)", "W7-Q2L": "Q2L (без квадратов)", "W5-P1": "P1"}
CODE = WQ.CODE + ("models_v2/s18/w6dx.py", "models_v2/s18/w6dx_dist.py", "models_v2/s18/w6dx_doc.py", "models_v2/s18/w6dx_out.py")
TCOLS = ["series", "base", "base_name", "n", "qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "p_boot", "p_adj", "adj", "family_hyp", "p_spa_c", "verdict"]


def q2l_ready() -> bool:
    """Строки Q2L строятся, только если есть ряд И ключ `S.W7.R.registered` (решение координатора: `S.W7.R.eval` не будет)."""
    return Q2L.exists() and isinstance(C.read_cp(REG.CKPT).get(K_REG), dict)


def pairs(ready: bool) -> list:
    p = [(h, b) for h in MAINS for b in BASES] + [("W6-Q1", "W6-Q1L"), ("W6-Q1", "W5-P1")]
    return p + ([H_R1] + [("W7-Q2L", b) for b in BASES] + [("W6-Q1L", "W7-Q2L")] if ready else [])


def load(ready: bool) -> tuple:
    rv, tp, F, ls = WQ.load()
    rk = pd.read_parquet(WFD.RCK)
    if ready:
        ls["W7-Q2L"] = AT.losses(rv, {"W7-Q2L": C.frame("W7-Q2L", Q2L, rk)["F"].to_numpy(float)})["W7-Q2L"]
        bad = [n for n, _, q in C.wave_of("W7").saved if n in ls and round(float(ls[n].mean()), 6) != q]
        if bad:
            raise SystemExit("W7-SAVED: QLIKE 6 знаков ≠ плану по %s — отказ" % bad)
    return tp, ls, pd.DatetimeIndex(rk["d"])


def _fam_check(r: dict, f, tag: str) -> None:
    bad = [k for k in ("qlike_h", "qlike_b", "delta_pct", "lo90", "hi90", "p_dm", "p_boot") if not IO.same(r[k], f[k])]
    if bad:
        raise SystemExit("%s: пересчёт ≠ %s по %s — отказ" % (f["hypothesis"], tag, bad))


def _n_key(key: str) -> int:
    k = C.read_cp(REG.CKPT).get(key)
    if not isinstance(k, dict) or not isinstance(k.get("n"), int):
        raise SystemExit("нет ключа %s с n — отказ" % key)
    return k["n"]


def _adjust(h: str, b: str, r: dict, fam6) -> tuple:
    """Скорректированное p. W6: строка семейства (Холм N из EVAL_STATS) либо Бонферрони. W7 (план W7 разд. 4): H-R1 = Холм N из S.W7.R.registered, прочие строки с W7-Q2L — Бонферрони с тем же N."""
    if "W7-Q2L" in (h, b):
        N = _n_key(K_REG)
        if (h, b) == H_R1:
            return float(S.holm_n([float(r["p_dm"])], N)[0]), "Холм N %d (%s, план W7)" % (N, K_REG), "H-R1"
        return min(1.0, N * float(r["p_dm"])), "Бонферрони min(1, %d·p), N из %s — верхняя граница, справочно" % (N, K_REG), ""
    f = fam6[(fam6["series"] == h) & (fam6["base"] == b)]
    if len(f):
        f = f.iloc[0]
        _fam_check(r, f, "EVAL_STATS W6")
        return float(f["p_holm_N"]), "Холм N %d (строка семейства EVAL_STATS W6)" % int(f["n_holm"]), f["hypothesis"]
    N = _n_key(WQ.KEY)
    return min(1.0, N * float(r["p_dm"])), "Бонферрони min(1, %d·p), N из %s — верхняя граница, справочно" % (N, WQ.KEY), ""


def table(tp, ls, ready: bool) -> pd.DataFrame:
    fam6 = pd.read_csv(WQ.STATS, comment="#")
    fam6 = fam6[(fam6["kind"] == "main") & (fam6["window"] == "M")]
    rows, allm = [], np.ones(len(tp), bool)
    spa = ET.spa_blocks(ls, [("H-R1",) + H_R1])["W7-Q2L"][1]["p_c"] if ready else np.nan
    for h, b in pairs(ready):
        r = AT._row("full", "M", "", h, b, ls, tp, allm)
        padj, adj, hyp = _adjust(h, b, r, fam6)
        main = (h, b) == H_R1
        rows.append(dict(series=h, base=b, base_name=NAMES.get(b, b), n=r["n"], qlike_h=r["qlike_h"], qlike_b=r["qlike_b"], delta_pct=r["delta_pct"], lo90=r["lo90"], hi90=r["hi90"],
                         p_dm=r["p_dm"], p_boot=r["p_boot"], p_adj=padj, adj=adj, family_hyp=hyp, p_spa_c=spa if main else np.nan, verdict="Q2 " + AC.verdict(r["delta_pct"], padj, spa, "Q2L") if main else ""))
    return pd.DataFrame(rows, columns=TCOLS)


def _cmp(df: pd.DataFrame, path, keys: tuple, exact: tuple, tol: tuple, what: str) -> None:
    """Сверка строк df с файлом wq_full / оценщика по ключам: `tol` — |Δ| ≤ 1e-9, `exact` — 12 значащих цифр (те же функции, точно)."""
    IO.cmp(df, path, keys, exact, tol, what)


def years(tp, ls, ready: bool) -> pd.DataFrame:
    prs, mk = pairs(ready), T5.masks(tp)
    y = AY.years(tp, ls, comps=prs)
    y = y[y["base"] != "-"].copy()
    pd_ = []
    for r in y.itertuples():
        m = mk[r.period]
        pd_.append(S.dm_nw(ls[r.base][m], ls[r.series][m], S.nw_lag(int(m.sum())))["p_one"])
    y["p_dm_period"] = pd_
    gap = max(abs(g["contrib_pct"].sum() - g["delta_total_pct"].iloc[0]) for _, g in y.groupby(["series", "base", "kind"]))
    if gap > 1e-10:
        raise SystemExit("тождество вкладов периодов ≠ Δ (%.3g) — отказ" % gap)
    _cmp(y, WQ.DOCS / "EVAL_YEARS.csv", ("series", "base", "kind", "period"), (), ("delta_pct", "q_series", "q_base", "contrib_pct", "delta_total_pct"), "EVAL_YEARS")
    return y.rename(columns={"contrib_pct": "contrib_pp"}).reset_index(drop=True)


def day(tp, ls, ready: bool) -> pd.DataFrame:
    i = np.where(tp.to_numpy("datetime64[D]") == WQ.DAY)[0]
    if len(i) != 1:
        raise SystemExit("дата t⁺ 2022-02-24 не найдена однозначно — отказ")
    m = np.ones(len(tp), bool)
    m[i[0]] = False
    rows = []
    for h, b in pairs(ready):
        r = AT._row("day", "M-0224", "", h, b, ls, tp, m)
        qb, n = float(ls[b].mean()), len(tp)
        c = 100.0 * (float(ls[h][i[0]]) - float(ls[b][i[0]])) / n / qb
        dfull = 100.0 * (float(ls[h].mean()) - qb) / qb
        rows.append(dict(series=h, base=b, delta_full_pct=dfull, day_contrib_pp=c, day_share=c / dfull if dfull else np.nan, delta_minus_c_pct=dfull - c, n_wo=r["n"], delta_wo_pct=r["delta_pct"],
                         lo90_wo=r["lo90"], hi90_wo=r["hi90"], p_dm_wo=r["p_dm"], p_boot_wo=r["p_boot"]))
    return pd.DataFrame(rows)


def dist(tp, ls, d, ready: bool) -> pd.DataFrame:
    return pd.DataFrame([r for h, b in pairs(ready) for r in DI.dist_rows(h, b, ls, tp, d)])


def build(ready: bool) -> dict:
    tp, ls, d = load(ready)
    t, dy = table(tp, ls, ready), day(tp, ls, ready)
    _cmp(t, WQ.OUTS["FULL_TABLE"], ("series", "base"), ("p_dm", "p_boot", "p_adj", "lo90", "hi90"), ("qlike_h", "qlike_b", "delta_pct"), "FULL_TABLE")
    _cmp(dy, WQ.OUTS["DAY_0224"], ("series", "base"), ("p_dm_wo", "p_boot_wo", "lo90_wo", "hi90_wo"), ("delta_full_pct", "day_contrib_pp", "delta_wo_pct"), "DAY_0224")
    print("сверка: ok (FULL_TABLE, EVAL_STATS, EVAL_YEARS, DAY_0224); тождества лет и выигрышей ok; Q2L: %s" % ("в таблицах" if ready else "не готов — строки не строятся"))
    return {"DX_TABLE": t, "DX_YEARS": years(tp, ls, ready), "DX_DAY": dy, "DX_DIST": dist(tp, ls, d, ready)}


def _header(kind: str) -> str:
    ins = list(WQ.SERIES.values()) + list(WQ.SAVED.values()) + [WFD.RCK, WQ.STATS] + ([Q2L] if Q2L.exists() else [])
    return IO.header(kind, ROOT, CODE, ins)


def emit(out: dict, rep: str, d) -> None:
    """Запись четырёх таблиц и REPORT.md в каталог d; чужие файлы каталога (GATES.md, VERIFY.md, _arhiv_v1/) не читаются и не считаются выходами. Шапка отчёта — все строки `_header` (в т. ч. sha входов) комментариями."""
    d.mkdir(parents=True, exist_ok=True)
    for t, df in out.items():
        IO.write(d / (t + ".csv"), _header(t) + IO.body(df))
    IO.write(d / "REPORT.md", "".join("<!-- %s -->\n" % ln[2:] for ln in _header("REPORT").splitlines()) + rep)


def main(argv) -> int:
    if not set(argv) & {"--preview", "--write", "--check"}:
        print(__doc__)
        return 2
    ready = q2l_ready()
    if "--write" in argv and not ready:
        raise SystemExit("нет %s и/или ключа %s — запись отказана (строки Q2L строятся только после регистрации W7 и появления ряда)" % (Q2L.relative_to(ROOT), K_REG))
    if "--write" in argv and any(p.exists() for p in [OUT / (t + ".csv") for t in TABS] + [REPORT]):
        raise SystemExit("выходы уже есть — повторная запись отказана")
    out = build(ready)
    adm = json.loads(ADMIT.read_text(encoding="utf-8")).get("admitted") is True
    rep = DOC.render(out, ready, adm)
    if "--preview" in argv:
        print(rep)
        return 0
    if "--check" in argv:
        bad = [t for t, df in out.items() if not (OUT / (t + ".csv")).exists() or IO.file_body(OUT / (t + ".csv")) != IO.body(df)]
        bad += [] if REPORT.exists() and IO.file_body(REPORT) == rep else ["REPORT"]
        print("check: %s" % ("ok — файлы совпадают с пересчётом" if not bad else "FAIL: " + ", ".join(bad)))
        return 1 if bad else 0
    emit(out, rep, OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
