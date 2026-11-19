"""IT_RAZBOR (Ж-298), разбор по сохранённым траекториям — только после полной сверки (`MANIFEST.json → sverka_ok`).
F* — оракульная диагностика (E[Y | 𝓘] при известных параметрах генератора); «вес π* доступен алгоритму» не утверждается.
Запуск: OMP_NUM_THREADS=1 python3 -W ignore scripts/it_razbor/analyze.py. Пишет TABLE.csv, TABLE.md (перезапись собственных выходов)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import match as M  # noqa: E402
from models_v2.s18 import wgt_core as K  # noqa: E402
from models_v2.s18 import wgt_syn as GS  # noqa: E402

OUT = ROOT / "data/regen/harj_struct/IT_RAZBOR"
REP = ROOT / "docs/otchety/harj_struct/IT_RAZBOR"
SW = GS.SWITCH
ISSUE = lambda B, C, w, kap, on: K.issue(B, C, w, kap, on)[1]


def seed_rec(dt: pd.DataFrame, pp: pd.DataFrame) -> dict:
    n = len(dt)
    rec = {c: dt[c].to_numpy() for c in ("d", "s", "pi", "Bt", "Ct", "kappa", "on", "Fstar", "F_it")}
    rec["avail"] = dt["tp"].to_numpy()
    rec["n_it"] = np.full(n, -1, int)
    for c in ("u_q", "p_star", "pi_next"):
        rec[c] = np.full(n, np.nan)
        rec[c][pp["j"].to_numpy()] = pp[c].to_numpy()
    rec["n_it"][pp["j"].to_numpy()] = pp["n_it"].to_numpy()
    return rec


def world_frames(w: str) -> tuple:
    """-> (переходы, веса выпусков по датам, контроль)."""
    D, P = pd.read_parquet(OUT / ("%s_dates.parquet" % w)), pd.read_parquet(OUT / ("%s_pairs.parquet" % w))
    tr, wt, ctl = [], [], dict(n_match=0, n_unmatched=0, n_cross=0, n_pin_ne=0, n_F_ne=0, maxdiff=0.0, n=0)
    for sd, dt in D.groupby("seed"):
        dt, pp = dt.sort_values("pos"), P[P["seed"] == sd]
        rec = seed_rec(dt, pp)
        t = M.transitions(rec, ISSUE)
        ps = GS.pi_star("c" if w == "c" else "a", rec["s"]) if w != "b" else np.full(len(dt), np.nan)
        ii = t["i_iss"]
        ctl["n_match"] += len(ii)
        ctl["n_unmatched"] += t["n_unmatched"]
        ctl["n_cross"] += int(((t["i_proc"] < SW) & (ii >= SW)).sum()) if w == "c" else 0
        ctl["n_pin_ne"] += int((t["pn"] != t["pi_iss"]).sum())
        ctl["n_F_ne"] += int((t["Fn"] != rec["F_it"][ii]).sum())
        for key, a, b, c in (("dR1", t["Fq"], t["Fp"], None), ("dR2", t["Fp"], t["Fn"], None)):
            ctl["maxdiff"] = max(ctl["maxdiff"], float(np.abs(t[key] - M.formula_dr(t["mu"], b, a)).max()))
        ctl["n"] += 1
        per = np.where(ii >= SW, "после", "до") if w == "c" else np.full(len(ii), "const")
        tr.append(pd.DataFrame(dict(seed=sd, k=t["k"], period=per, dR1=t["dR1"], dR2=t["dR2"], shift=t["p"] - t["q"], shift2=t["pn"] - t["p"], pistar=ps[ii], q=t["q"], p=t["p"], pn=t["pn"], cross=(t["i_proc"] < SW) & (ii >= SW))))
        pos = np.arange(len(dt))
        pe = np.where(pos >= SW, "после", "до") if w == "c" else np.full(len(dt), "const")
        wt.append(pd.DataFrame(dict(seed=sd, k=rec["s"], period=pe, err=rec["pi"] - ps, aerr=np.abs(rec["pi"] - ps))))
    return pd.concat(tr, ignore_index=True), pd.concat(wt, ignore_index=True), ctl


def agg(tr: pd.DataFrame, wt: pd.DataFrame, has_star: bool) -> dict:
    se = lambda x: float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")
    g = tr.groupby("seed")
    m1, m2 = g["dR1"].mean(), g["dR2"].mean()
    out = dict(n_trans=len(tr), n_seeds=int(tr["seed"].nunique()), dR1_e4=1e4 * float(m1.mean()), dR1_se_e4=1e4 * se(m1), dR2_e4=1e4 * float(m2.mean()), dR2_se_e4=1e4 * se(m2),
               share_dR1_neg=float((tr["dR1"] < 0).mean()), shift_mean=float(tr["shift"].mean()), shift2_mean=float(tr["shift2"].mean()))
    if has_star:
        dirn = np.sign(tr["pistar"] - tr["q"]) * tr["shift"]
        mv = tr["shift"] != 0
        out.update(toward_mean=float(dirn.mean()), share_toward=float((dirn[mv] > 0).mean()) if mv.any() else float("nan"))
        ws = wt.groupby("seed")["err"]
        out.update(err_mean=float(ws.mean().mean()), err_se=se(ws.mean()), err_sd=float(ws.std(ddof=1).mean()), aerr_mean=float(wt["aerr"].mean()))
    return out


def table() -> tuple:
    rows, ctls = [], {}
    spec = [("a", "const", "(а) постоянное качество"), ("c", "до", "(в) до смены"), ("c", "после", "(в) после смены"), ("b", "const", "(б) нулевой мир")]
    cache = {}
    for w, per, label in spec:
        if w not in cache:
            cache[w] = world_frames(w)
            ctls[w] = cache[w][2]
        tr, wt, _ = cache[w]
        for kk in ("все", 0, 1):
            f = lambda x: x[(x["period"] == per) & ((x["k"] == kk) if kk != "все" else True)]
            r = agg(f(tr), f(wt), w != "b")
            if kk == "все" and w != "b":
                r["err_mean"] = r["err_sd"] = r["err_se"] = float("nan")
            rows.append(dict(row=label, chain=kk, **r))
    return pd.DataFrame(rows), ctls, cache


def md(df: pd.DataFrame, ctls: dict, cross: int) -> str:
    h = ["строка", "цепочка", "n переходов", "ΔR₁ ×10⁻⁴", "SE", "ΔR₂ ×10⁻⁴", "SE", "доля ΔR₁<0", "сдвиг p*−q", "к π* (сдвиг)", "доля к π*", "ошибка веса π−π* (знак.)", "SE по seeds", "sd по датам", "|π−π*|"]
    f = lambda v, p=3: "—" if v is None or (isinstance(v, float) and np.isnan(v)) else ("%.*f" % (p, v))
    L = ["# TABLE — разбор IT по сопоставленным переходам (Ж-298)", "", "F* — **оракульная диагностика** (условное среднее RV при известных π*, β*, k, σ₀); это не утверждение, что вес π* доступен алгоритму.",
         "Переход: обновление пары j цепочки k (день обработки i) → первый выпуск i′ ≥ i той же цепочки; q = вес до, p* = после неявного шага, π_next = после α. Ожидаемая QLIKE e(F) = r − ln r − 1, r = F*/F на каналах выпуска i′.",
         "SE — по seeds (среднее по seed → sd/√n_seeds). Знаковая ошибка веса — только по цепочкам (в строке «все» знаки гасятся). (б): π* не определён.", "",
         "| " + " | ".join(h) + " |", "|" + "---|" * len(h)]
    for r in df.to_dict("records"):
        L.append("| " + " | ".join([r["row"], str(r["chain"]), str(r["n_trans"]), f(r["dR1_e4"]), f(r["dR1_se_e4"]), f(r["dR2_e4"]), f(r["dR2_se_e4"]), f(r["share_dR1_neg"]), f(r["shift_mean"], 4), f(r.get("toward_mean"), 4),
                                    f(r.get("share_toward")), f(r.get("err_mean"), 4), f(r.get("err_se"), 4), f(r.get("err_sd"), 4), f(r.get("aerr_mean"), 4)]) + " |")
    L += ["", "Контроль:"] + ["- мир %s: сопоставлено %d, не сопоставлено (нет выпуска той же цепочки после) %d, π_next ≠ π(i′) побитно: %d, F(π_next) ≠ F выпуска прохода побитно: %d, max |ΔR − формула Ж-297| = %.3e" % (w, c["n_match"], c["n_unmatched"], c["n_pin_ne"], c["n_F_ne"], c["maxdiff"]) for w, c in ctls.items()]
    L += ["- переходов через смену (i < 1099 ≤ i′), мир c: %d (период по дате выпуска i′)" % cross]
    return "\n".join(L) + "\n"


def main() -> int:
    man = json.loads((OUT / "MANIFEST.json").read_text(encoding="utf-8"))
    if not man.get("sverka_ok"):
        print("отказ: сверка не сошлась — разбор не выполняется")
        return 3
    df, ctls, cache = table()
    cross = int(cache["c"][0]["cross"].sum())
    REP.mkdir(parents=True, exist_ok=True)
    df.to_csv(REP / "TABLE.csv", index=False)
    (REP / "TABLE.md").write_text(md(df, ctls, cross), encoding="utf-8")
    print((REP / "TABLE.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
