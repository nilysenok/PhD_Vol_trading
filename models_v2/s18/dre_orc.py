"""DRe (Ж-306; `docs/zadaniya/2026-11-22_granicy_blok.md`, раздел OR): две границы достижимого качества на 2198 датах по сохранённым рядам W9-U1n, W15-DRe, RG-e и фактической RV.
Статус: расчёт задним числом (по фактической RV), не правило; исследовательское, на изученной истории (2018-01-04…2026-11-10, 2198 дат t⁺, 24.02.2022 входит), не независимое подтверждение. Ничего не обучает.
- OR-c: l_t = min(l_W9, l_DRe) — лучший выбор одного из двух прогнозов; OR-i: F*_t = clip(RV_t; min(W9, DRe), max(W9, DRe)), l_t = l(F*_t) — лучший промежуточный прогноз. l(F) = RV/F − ln(RV/F) − 1.
- Читает ряды как `dre_hist`/`dre_dx` (`w15_eval.load`: rv = rck побитно, sha входов), RG-e — `data/regen/harj_struct/DRE/RG/RG-e.parquet` (сверка с `drg_rule.build` побитно и с `RG_MAIN.csv` до 12 знаков). Признаки a–h — `dre_dx_feat.features` (только импорт).
Публичное API: `bounds(rv, F0, Fe) -> dict`, `compute(ps=None) -> dict`, `texts(res) -> {имя: текст}`, `write(ps=None)` (отказ до записи; иное содержимое — отказ), `check(ps=None) -> list` (только читает).
CLI: `python3 -W ignore -m models_v2.s18.dre_orc --write | --check`."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2.s18 import drg_rule as G
from models_v2.s18 import dre_dx_feat as FE
from models_v2.s18 import dre_orc_md as MD
from models_v2.s18 import w1_eval_cfg as C
from models_v2.s18 import w1_eval_tab as T
from models_v2.s18 import w15_bound as B
from models_v2.s18 import w15_eval as E

OWN = ("dre_orc.py", "dre_orc_md.py")
OUT = "docs/otchety/harj_struct/DRE/OR"
MAIN = "docs/otchety/harj_struct/DRE/RG/RG_MAIN.csv"
V, N_D, TOPK, TOL = "dre-orc-1", 2198, 22, 1e-12
DRE, W9, RG, ORC, ORI = "W15-DRe", B.W9, "RG-e", "OR-c", "OR-i"
SIGN = "расчёт задним числом (по фактической RV), не правило"
STATUS = "расчёт задним числом (по фактической RV), не правило; исследовательское, на изученной истории (2018-01-04…2026-11-10, 2198 дат t⁺, 24.02.2022 входит), не независимое подтверждение"
NAMES = (W9, DRE, RG, ORC, ORI)
CSV = {"OR_TABLE.csv": "table", "OR_ZAPAS.csv": "zapas", "OR_DAYS.csv": "days"}
FEATS = ("a", "b", "c1", "c2", "d", "e", "f", "g", "h")


def ql(rv, F) -> np.ndarray:
    r = np.asarray(rv, float) / np.asarray(F, float)
    return r - np.log(r) - 1.0


def bounds(rv, F0, Fe) -> dict:
    """OR-c и OR-i: потери по датам; Fstar — промежуточный прогноз, choice — выбранный ряд OR-c."""
    rv, F0, Fe = (np.asarray(x, np.float64) for x in (rv, F0, Fe))
    if not (rv.shape == F0.shape == Fe.shape and rv.ndim == 1 and np.isfinite(rv).all() and (rv > 0).all()):
        raise SystemExit("bounds: ряды не одной длины, RV не конечна или ≤ 0 — отказ (подстановок нет)")
    for F in (F0, Fe):
        if not (np.isfinite(F).all() and (F > 0).all()):
            raise SystemExit("bounds: прогноз не конечен или ≤ 0 — отказ")
    l0, le = ql(rv, F0), ql(rv, Fe)
    fs = np.clip(rv, np.minimum(F0, Fe), np.maximum(F0, Fe))
    return dict(l0=l0, le=le, lc=np.minimum(l0, le), li=ql(rv, fs), Fstar=fs, choice=np.where(le < l0, DRE, W9).astype(object))


def _bits(a) -> np.ndarray:
    return np.ascontiguousarray(a, np.float64).view(np.int64)


def _main_ref(root: Path) -> dict:
    m = pd.read_csv(root / MAIN, comment="#")
    r = m[m["series"] == RG].set_index("base")
    return {RG: float(r.loc[DRE, "qlike_h"]), DRE: float(r.loc[DRE, "qlike_b"]), W9: float(r.loc[W9, "qlike_b"]), "K2": float(r.loc["K2", "qlike_b"]), "K3": float(r.loc["K3", "qlike_b"])}


def _rg(ps: C.Paths, d, tp, rv, F0, Fe, Fr) -> tuple:
    """RG-e с диска: d, t⁺, rv, F побитно = `drg_rule.build`; sha = шапке RG_MAIN.csv."""
    p = G.Paths(ps.root).series[RG]
    fr = pd.read_parquet(p)
    ref = G.build(d, tp, rv, F0, Fe, Fr)[RG]
    for c, v in (("d", d), ("t_plus", tp), ("rv", rv), ("F", ref["F"].to_numpy())):
        a = fr[c].to_numpy()
        if not G._beq(a if a.dtype.kind != "M" else a.astype("datetime64[ns]"), v):
            raise SystemExit("RG-e.parquet: %s ≠ drg_rule.build / входу побитно — стоп" % c)
    if list(fr["src"]) != list(ref["src"]) or list(fr["label"]) != list(ref["label"]):
        raise SystemExit("RG-e.parquet: src или метка ≠ drg_rule.build — стоп")
    head = "".join(l for l in (ps.root / MAIN).read_text(encoding="utf-8").splitlines(True) if l.startswith("#"))
    want = re.search(r"RG-e=([0-9a-f]{64})", head)
    if not want or want.group(1) != G.sha(p):
        raise SystemExit("RG-e.parquet: sha256 ≠ шапке RG_MAIN.csv — стоп")
    return fr, G.sha(p)


def thresholds(ls: dict) -> dict:
    qw, qb = float(ls[W9].mean()), max(float(ls[b].mean()) for b in B.BENCH)
    out = {c: qw - c / 100.0 * qb for c in B.C_LIST}
    bad = {c: v for c, v in out.items() if abs(v - B.THR_REF[c]) > TOL}
    if bad:
        raise SystemExit("пороги %s расходятся с OSNOVA разд. 2 более чем на %g — стоп" % (bad, TOL))
    return out


def _table(ls: dict, thr: dict) -> pd.DataFrame:
    rows = []
    for nm in NAMES:
        a, q = B.adds(ls, nm), float(ls[nm].mean())
        o = dict(series=nm, q=q, A_K2=a["A_K2"], A_K3=a["A_K3"], A_min=a["A_min"], binding=a["binding"], d_w9_pct=a["d_w9_pct"])
        for k in (3, 5):
            o["dist_q_%d" % k], o["dist_pp_%d" % k] = q - thr[k], k - a["A_min"]
        o["note"] = SIGN if nm in (ORC, ORI) else ""
        rows.append(o)
    return pd.DataFrame(rows)


def _part(lab: str, part: str, z, N: int, need: float, total: float, **kw) -> dict:
    s = float(z.sum()) / N
    return dict(part=part, label=lab, n=int(len(z)), n_z_pos=int((z > 0).sum()), zapas_q=s, share_of_zapas=s / total if total > 0 else np.nan, need_q=np.nan, share_need=np.nan, cover_need3=s / need if need > 0 else np.nan, **kw)


def _zapas(lrg, lx, tp, nm: str, thr: dict) -> tuple:
    z, N = lrg - lx, len(lrg)
    q_rg, q_x = float(lrg.mean()), float(lx.mean())
    total = q_rg - q_x
    rows = [dict(part="need", label="+%d п.п." % k, n=N, n_z_pos=int((z > 0).sum()), zapas_q=total, share_of_zapas=np.nan, need_q=q_rg - thr[k], share_need=(q_rg - thr[k]) / total if total > 0 else np.inf, cover_need3=np.nan) for k in (3, 5)]
    need3 = q_rg - thr[3]
    rows.append(_part("все даты", "all", z, N, need3, total))
    yr = pd.DatetimeIndex(tp).year.to_numpy()
    rows += [_part(str(y), "year", z[yr == y], N, need3, total) for y in sorted(set(yr))]
    rows.append(_part("2022", "y2022", z[yr == 2022], N, need3, total))
    top = np.argsort(-z, kind="stable")[:TOPK]
    rows.append(_part("%d дат с наибольшим z" % TOPK, "top%d" % TOPK, z[top], N, need3, total))
    return pd.DataFrame([dict(border=nm, **r) for r in rows]), top, z


def _days(nm: str, top, z, A: dict, bd: dict, lrg, fr, ft: dict) -> pd.DataFrame:
    fx = bd["Fstar"] if nm == ORI else np.where(bd["choice"] == DRE, A["Fe"], A["F0"])
    lx = bd["li"] if nm == ORI else bd["lc"]
    rows = []
    for k, i in enumerate(top, 1):
        o = dict(border=nm, rank=k, d=str(np.datetime64(A["d"][i], "D")), t_plus=str(np.datetime64(A["tp"][i], "D")), rv=A["rv"][i], W9=A["F0"][i], DRe=A["Fe"][i], RG=fr["F"].iloc[i], F_X=fx[i],
                 regime_src=fr["src"].iloc[i], regime_label=fr["label"].iloc[i], l_RG=lrg[i], l_X=lx[i], z=z[i])
        o.update({"ft_" + f: ft["lab"][f][i] for f in FEATS})       # префикс: признак d ≠ колонка d (дата)
        rows.append(o)
    return pd.DataFrame(rows)


def compute(ps: C.Paths | None = None) -> dict:  # xtask: длинная — чтение рядов, сверки, границы, таблицы и разложение в одном месте до записи
    ps = ps or C.Paths(wave=E.WAVE)
    if not E.avail("DR", ps, C.read_cp(ps.ckpt)):
        raise SystemExit("нет ключа S.W15.DR.eval или каталога рядов DR — границы не строятся")
    inp = E.load("DR", ps)
    ls = dict(T.losses(inp["rv"], inp["F"]), **inp.get("L", {}))
    tp, d, rv = pd.DatetimeIndex(inp["tp"]), pd.DatetimeIndex(inp["d"]), np.asarray(inp["rv"], float)
    if len(tp) != N_D or str(tp[0].date()) != "2018-01-04" or str(tp[-1].date()) != "2026-11-10":
        raise SystemExit("D_M не та: нужны 2198 дат 2018-01-04…2026-11-10")
    F0, Fe, Fr = (np.asarray(inp["F"][k], float) for k in (W9, DRE, "W15-DRr"))
    A = dict(d=d.to_numpy("datetime64[ns]"), tp=tp.to_numpy("datetime64[ns]"), rv=rv, F0=F0, Fe=Fe, Fr=Fr)
    fr, sha_rg = _rg(ps, A["d"], A["tp"], rv, F0, Fe, Fr)
    sv = pd.read_parquet(ps.team_dir("DR") / "W15-DRe.parquet", columns=["d", "t_plus", "rv", "F", "W9", "x"])
    if not (np.array_equal(sv["F"].to_numpy(), Fe) and np.array_equal(sv["W9"].to_numpy(), F0) and np.array_equal(sv["rv"].to_numpy(), rv)):
        raise SystemExit("W15-DRe.parquet: F, W9, rv ≠ рядам оценщика побитно — стоп")
    A["x"] = sv["x"].to_numpy(float)
    ft, bd = FE.features(A), bounds(rv, F0, Fe)
    lrg = ql(rv, fr["F"].to_numpy())
    ls.update({RG: lrg, ORC: bd["lc"], ORI: bd["li"]})
    ties = _ties(ps, ls)
    thr = thresholds(ls)
    eq = F0 == Fe
    if not (np.array_equal(_bits(bd["lc"][eq]), _bits(bd["l0"][eq])) and np.array_equal(_bits(bd["li"][eq]), _bits(bd["l0"][eq]))):
        raise SystemExit("на датах W9 = DRe границы ≠ l_W9 побитно — стоп")
    if not (bd["li"] <= bd["lc"]).all() or not (bd["lc"] <= np.minimum(bd["l0"], bd["le"])).all():
        raise SystemExit("порядок l_i ≤ l_c ≤ min(l_W9, l_DRe) нарушен — стоп")
    zs, days = [], []
    for nm, lx in ((ORC, bd["lc"]), (ORI, bd["li"])):
        if (lrg - lx).min() < 0:
            raise SystemExit("z_t < 0 у %s — стоп" % nm)
        zt, top, z = _zapas(lrg, lx, tp, nm, thr)
        zs.append(zt)
        days.append(_days(nm, top, z, A, bd, lrg, fr, ft))
    ties.append("на %d датах W9 = DRe обе границы побитно равны l_W9; z_t ≥ 0 на всех %d датах у обеих границ; l_i ≤ l_c ≤ min(l_W9, l_DRe)" % (int(eq.sum()), N_D))
    base = {f: pd.Series(ft["lab"][f]).value_counts().to_dict() for f in FEATS}
    return dict(table=_table(ls, thr), zapas=pd.concat(zs, ignore_index=True), days=pd.concat(days, ignore_index=True), thr=thr, ties=ties, base=base, inputs=dict(inp["inputs"], **{"RG-e.parquet": sha_rg}), N=inp["N"], root=ps.root)


def _ties(ps: C.Paths, ls: dict) -> list:
    ref, out = _main_ref(ps.root), []
    for k, nm in ((RG, RG), (DRE, DRE), (W9, W9), ("K2", "K2"), ("K3", "K3")):
        q = float(ls[nm].mean())
        if float("%.12g" % q) != ref[k]:
            raise SystemExit("сверка с RG_MAIN.csv: Q %s = %.15g ≠ %.15g — стоп" % (k, q, ref[k]))
        out.append("Q %s = %.12g совпало с RG_MAIN.csv до 12 знач. цифр" % (k, q))
    return out


def _shas(res: dict) -> tuple:
    ins = "; ".join("%s=%s" % kv for kv in sorted(res["inputs"].items()))
    code = "%s; dre_dx_feat=%s; drg_rule=%s; w15_bound=%s" % (E.sha_text(*OWN), E.sha_text("dre_dx_feat.py"), E.sha_text("drg_rule.py"), E.sha_text("w15_bound.py"))
    return code, ins


def texts(res: dict) -> dict:
    code, ins = _shas(res)
    base = "# %s · %%s · статус: %s\n# код sha256: %s\n# входы sha256: %s\n" % (V, STATUS, code, ins)
    out = {n: base % n + res[k].to_csv(index=False, lineterminator="\n", float_format="%.12g") for n, k in CSV.items()}
    head = ["Статус: %s." % STATUS, "", "Версия: %s · код sha256: %s" % (V, code), "", "Входы sha256: %s" % ins]
    out["OR_REPORT.md"] = MD.report(head, res)
    return out


def _hashes(ps: C.Paths) -> dict:
    return {p.name: C.sha(p) for p in (ps.ckpt, ps.trials)}


def write(ps: C.Paths | None = None) -> dict:
    ps = ps or C.Paths(wave=E.WAVE)
    before, res = _hashes(ps), compute(ps)
    tx, d = texts(res), ps.root / OUT
    stale = [n for n, s in tx.items() if (d / n).exists() and (d / n).read_text(encoding="utf-8") != s]
    if stale or _hashes(ps) != before:
        raise SystemExit("файл уже есть с иным содержимым: %s — отказ до записи" % ", ".join(stale) if stale else "CHECKPOINT/ALL_TRIALS изменились — отказ до записи")
    for n, s in tx.items():
        p = d / n
        if not p.exists():
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_text(s, encoding="utf-8")
            tmp.replace(p)
    if _hashes(ps) != before:
        raise SystemExit("CHECKPOINT/ALL_TRIALS изменились во время записи — отказ")
    return res


def check(ps: C.Paths | None = None) -> list:
    ps = ps or C.Paths(wave=E.WAVE)
    before, res = _hashes(ps), compute(ps)
    bad = []
    for n, s in texts(res).items():
        p = ps.root / OUT / n
        if not p.exists() or p.read_text(encoding="utf-8") != s:
            bad.append("%s: файл ≠ пересчёту из сохранённых рядов" % n)
    return bad + ([] if _hashes(ps) == before else ["CHECKPOINT/ALL_TRIALS изменились — проверка не только читает"])


def main(a: list) -> int:
    if a == ["--write"]:
        res = write()
        print("записано: %s; сверки: %s" % (", ".join(sorted(texts(res))), "; ".join(res["ties"])))
        return 0
    if a == ["--check"]:
        bad = check()
        print("\n".join(bad) or "OK: OR_TABLE/OR_ZAPAS/OR_DAYS.csv и OR_REPORT.md = пересчёту; CHECKPOINT/ALL_TRIALS не тронуты")
        return 1 if bad else 0
    print("использование: --write | --check")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
