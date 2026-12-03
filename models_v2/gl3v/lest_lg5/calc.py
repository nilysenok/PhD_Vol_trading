"""Лестница LG5: оценка ступеней из сохранённых рядов (обучения нет): КЛ на собственном ряде по dev (24), потеря против базы K2 и точной R2, устойчивость, ворота full, контроли воспроизведения.

Метрика одна — М17 (`common.m17`), окна и таблица потерь — `stat.core.pair_losses`, устойчивость и кризис — `upr8.evalr.stability` / `crisis`, калибровка — `t2s4.sel` (как у UPR8).
База — ряды K2 (`T3S4.h5.K2`, КЛ1) и точная (`T3S2.R2`, КЛ1) из `upr8.evalr.REFS`. Выбор КЛ — только на строках dev (t⁺ ≤ 31.12.2021); full — ворота.
Запуск: `OMP_NUM_THREADS=2 python3 -m models_v2.gl3v.lest_lg5.calc --run` (обучение не запускается; xgboost и lightgbm только импортируются).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.stat import core, series as sser
from models_v2.gl3v.t2s4 import sel
from models_v2.gl3v.upr8 import evalr as E, spec as U

from . import decide, spec as LS

TOL_M17, TOL_SERIES = 1e-6, 1e-9
DEC = LS.ROOT / "docs/otchety/gl3v/UPR8/decisions_LG5.json"


def raws_of(st: LS.Struct) -> list:
    """Кадры сырого ряда ступени по зёрнам со столбцами date, ticker, rv, f, tp (строки позже 2025 не читаются)."""
    return sel.raw_frames([[LS.raw_path(st.sid, s)] for s in LS.SEEDS], LS.H)


def variants(st: LS.Struct) -> dict:
    """{'0': кадры без калибровки, 'K': кадры с КЛ} + выбранная КЛ и строки правила (24). КЛ выбирается на кадрах dev (годы ≤ 2021, окно t⁺ ≤ 31.12.2021 задаёт `rows_dev`)."""
    raws = raws_of(st)
    dev = [d[d["date"].dt.year <= 2021].reset_index(drop=True) for d in raws]
    rows, pick = sel.rows_dev(dev, st.k_id, LS.H)
    return {"0": sel.final_frames(raws, "KL0", st.zero_id(), LS.H), "K": sel.final_frames(raws, pick, st.k_id, LS.H), "kl": pick, "cal_rows": rows}


def _pct(a: float, b: float) -> float:
    return 100.0 * (a / b - 1.0)


def stat_row(st: LS.Struct, v: str, vr: dict, base: list, exact: list, gate: float, goal: float) -> dict:
    """Все величины ступени: М17 dev / full, запас, устойчивость против K2 (В2) и против точной (В3, справочно)."""
    fin, h = vr[v], LS.H
    Ld = core.pair_losses(fin, base, h, "dev")
    core.require_years(Ld, "dev")
    Lf = core.pair_losses(fin, base, h, "full")
    core.require_years(Lf, "full")
    qd, qf = m17.m17(m17.per_ticker(Ld, ["a", "b"], WINDOWS["dev"])), m17.m17(m17.per_ticker(Lf, ["a", "b"], WINDOWS["full"]))
    stab, cr = E.stability(Ld), E.crisis(Ld)[U.GATE_WINDOW]
    Le = core.pair_losses(fin, exact, h, "dev")
    core.require_years(Le, "dev")
    se, qe = E.stability(Le), m17.m17(m17.per_ticker(Le, ["a", "b"], WINDOWS["dev"]))
    row = {"sid": st.sid, "variant": v, "id": st.zero_id() if v == "0" else st.k_id, "p": st.p, "n": st.n, "leaves": st.n_leaves, "lam": st.lam, "kl": "KL0" if v == "0" else vr["kl"],
           "m17_dev": float(qd["a"]), "m17_full": float(qf["a"]), "m17_base_dev": float(qd["b"]), "m17_base_full": float(qf["b"]), "reserve_pct": 100.0 * (1.0 - float(qf["a"]) / goal),
           "loss_dev_pct": _pct(float(qd["a"]), float(qd["b"])), "loss_exact_dev_pct": _pct(float(qe["a"]), float(qe["b"])), "tickers_ok": stab["tickers_ok"], "years_ok": stab["years_ok"],
           "n_tickers": stab["n_tickers"], "n_years": stab["n_years"], "crisis_pct": cr, "years": stab["years"], "tickers": stab["tickers"],
           "exact_years": se["years"], "exact_tickers": se["tickers"], "exact_crisis_pct": E.crisis(Le)[U.GATE_WINDOW], "admitted": True}
    return row | {"b2": decide.b2(row, gate), "b1": decide.b1(row, gate), "b3": decide.b3(row, gate)}


def run() -> tuple:
    """(строки ступеней в порядке обхода, решение, контроли, данные КЛ). Стоп (SystemExit) при расхождении контролей."""
    gate, goal = LS.gate(), LS.goal()
    base, exact = E.ref_frames("LG5", "base", "full"), E.ref_frames("LG5", "exact", "full")
    vrs = {st.sid: variants(st) for st in LS.STRUCTS}
    rows = [stat_row(LS.BY_SID[sid], v, vrs[sid], base, exact, gate, goal) for sid, v, _ in LS.stages()]
    ctl = controls(rows, vrs)
    if not ctl["ok"]:
        raise SystemExit(f"контроль воспроизведения не пройден: {ctl['bad']}")
    return rows, decide.decision(rows, gate), ctl, {sid: {"kl": v["kl"], "cal_rows": v["cal_rows"]} for sid, v in vrs.items()}


def _same_series(mine: pd.DataFrame, rec_files: list) -> float:
    """Макс. |разность| прогноза моего ряда и записанных файлов на общих строках (число строк обязано совпасть)."""
    rec = pd.concat([sser.read_frame(p) for p in rec_files], ignore_index=True)
    m = mine[["date", "ticker", "f"]].merge(rec[["date", "ticker", "f"]], on=["date", "ticker"], suffixes=("", "_r"))
    if len(m) != len(rec):
        raise SystemExit(f"контроль воспроизведения: строк {len(m)} вместо {len(rec)}")
    return float(np.abs(m["f"].to_numpy() - m["f_r"].to_numpy()).max())


def controls(rows: list, vrs: dict) -> dict:
    """(1) М17 и устойчивость готовых ступеней воспроизводят записанные числа до 1e-6; (2) мой ряд A5b, A6, A7 равен записанным рядам UPR8 до 1e-9."""
    d = json.loads(DEC.read_text())
    by = {s["id"]: s for s in d["steps"]}
    out, bad = {"m17": {}, "series": {}}, []
    for st in LS.STRUCTS:
        if not st.rec:
            continue
        r = next(x for x in rows if x["id"] == st.k_id)
        rec = by[st.k_id]
        diff = {"m17_dev": abs(r["m17_dev"] - rec["m17_dev"]), "m17_base_dev": abs(r["m17_base_dev"] - rec["vs_base"]["m17_ref"]), "crisis": abs(r["crisis_pct"] - rec["vs_base"]["crisis"][U.GATE_WINDOW])}
        if st.sid == "A7":
            diff |= {"m17_full": abs(r["m17_full"] - d["full"]["m17_cand"]), "m17_base_full": abs(r["m17_base_full"] - d["full"]["m17_ref"])}
        out["m17"][st.k_id] = diff | {"tickers_ok": (r["tickers_ok"], rec["vs_base"]["stab"]["tickers_ok"]), "years_ok": (r["years_ok"], rec["vs_base"]["stab"]["years_ok"])}
        bad += [f"{st.k_id} {k} {v:.2e}" for k, v in diff.items() if v > TOL_M17]
        bad += [f"{st.k_id} {k} {out['m17'][st.k_id][k]}" for k in ("tickers_ok", "years_ok") if out["m17"][st.k_id][k][0] != out["m17"][st.k_id][k][1]]
        devy = lambda df: df[df["date"].dt.year <= 2021]  # noqa: E731
        for seed, raw in zip(LS.SEEDS, raws_of(st)):
            files = [LS.REC / f"{st.rec}_dev_s{seed}.parquet"] + ([LS.REC / f"{st.rec}_add_s{seed}.parquet"] if st.sid == "A7" else [])
            e = _same_series(raw if st.sid == "A7" else devy(raw), files)
            out["series"][f"{st.k_id}.s{seed}"] = e
            if e > TOL_SERIES:
                bad.append(f"{st.k_id} ряд s{seed} расхождение {e:.2e}")
    return out | {"ok": not bad, "bad": bad}


COLS = [("sid", "ступень"), ("id", "id"), ("lam", "параметров Λ=деревья×листья"), ("p", "признаков"), ("n", "деревьев"), ("leaves", "листьев"), ("dwmJ", "компоненты d/w/m/J"),
        ("kl", "КЛ"), ("m17_dev", "М17 dev"), ("m17_full", "М17 full"), ("reserve_pct", "запас к цели, %"), ("loss_dev_pct", "потеря dev против K2, %"),
        ("tickers_ok", "бумаг ≤ порога из 17"), ("years_ok", "лет ≤ порога из 5"), ("crisis_pct", "кризис 2020-02…04, %"), ("p_gate", "В2 ворота full ≤ 0,776"),
        ("p_tickers", "В2 бумаги ≥ 14"), ("p_years", "В2 годы ≥ 4"), ("p_crisis", "В2 кризис ≤ 1,0 %"), ("p_b2", "В2 прошла"), ("admitted", "допущена к выбору"),
        ("b1", "В1 справочно"), ("b3", "В3 справочно"), ("loss_exact_dev_pct", "справочно: потеря dev против точной, %")]
YN = lambda b: "да" if b else "нет"  # noqa: E731


def table(rows: list) -> pd.DataFrame:
    out = []
    for r in rows:
        x = r | {"dwmJ": "не относится (бустинг)", "p_gate": YN(r["b2"]["gate"]), "p_tickers": YN(r["b2"]["tickers"]), "p_years": YN(r["b2"]["years"]), "p_crisis": YN(r["b2"]["crisis"]),
                 "p_b2": YN(r["b2"]["pass"]), "admitted": YN(r["admitted"]), "b1": YN(r["b1"]), "b3": YN(r["b3"]["pass"])}
        out.append({lab: x[k] for k, lab in COLS})
    return pd.DataFrame(out)


def years_tickers(rows: list) -> pd.DataFrame:
    """Потери против K2 (В2) и против точной (справочно) по годам dev и по бумагам: длинная таблица."""
    out = []
    for r in rows:
        for ref, ys, ts in (("K2", r["years"], r["tickers"]), ("точная", r["exact_years"], r["exact_tickers"])):
            out += [{"ступень": r["sid"], "id": r["id"], "база": ref, "срез": "год", "ключ": k, "потеря, %": v} for k, v in ys.items()]
            out += [{"ступень": r["sid"], "id": r["id"], "база": ref, "срез": "бумага", "ключ": k, "потеря, %": v} for k, v in ts.items()]
    return pd.DataFrame(out)


def decision_table(dec: dict) -> pd.DataFrame:
    notes = {"B2": "выбор (действует)", "B1": "справочно, на выбор не влияет", "B3": "справочно, на выбор не влияет"}
    out = []
    for k in ("B2", "B1", "B3"):
        s = dec[k]
        out.append({"критерий": k, "пометка": notes[k], "ступень": s["sid"] + "." + s["variant"] if s else "нет", "id": s["id"] if s else "", "М17 dev": s["m17_dev"] if s else "",
                    "М17 full": s["m17_full"] if s else "", "запас к цели, %": s["reserve_pct"] if s else ""})
    return pd.DataFrame(out)


def write_tables(rows: list, dec: dict, ctl: dict, cal: dict) -> list:
    LS.REZ.mkdir(parents=True, exist_ok=True)
    ps = {"STUPENI.csv": table(rows), "GODA_BUMAGI.csv": years_tickers(rows), "RESHENIE.csv": decision_table(dec)}
    for n, df in ps.items():
        df.to_csv(LS.REZ / n, index=False)
    (LS.REZ / "KONTROLI.json").write_text(json.dumps({"controls": ctl, "kl": {k: v["kl"] for k, v in cal.items()}, "gate": LS.gate(), "goal": LS.goal(), "code_sha": LS.code_sha(),
                                                      "card_sha": LS.card_sha()}, indent=1, sort_keys=True, default=str, ensure_ascii=False))
    return sorted(ps) + ["KONTROLI.json"]


def main(argv: list) -> int:
    if argv == ["--run"]:
        rows, dec, ctl, cal = run()
        print("записано:", write_tables(rows, dec, ctl, cal))
        print("В2:", dec["B2"] and dec["B2"]["id"], "| В1:", dec["B1"] and dec["B1"]["id"], "| В3:", dec["B3"] and dec["B3"]["id"])
        return 0
    if argv == ["--record"]:  # строки res (М17 dev) 15 новых id из записанной таблицы; повтор запрещён реестром
        from . import regis
        t = pd.read_csv(LS.REZ / "STUPENI.csv")
        print("res:", regis.record_results(dict(zip(t["id"], t["М17 dev"]))))
        return 0
    print("использование: --run | --record", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
