"""S-B10-EVAL-2 (Ж-260; `S_B10_SPEC.md`, разд. 6, 10.6): компенсация, устойчивость, правило COMP → `S_B10_{DECOMP,COMP,STAB}.csv`.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD; гипотеза выбрана после просмотра S-R, S-L, S-Z, S-RCD; история раскрыта, не независимая проверка. Читает сохранённые ряды `B10/*.parquet`, `R/rck.parquet`, `W5/w5g.parquet`, `E1/x1.parquet`; ряды не меняет.
Запуск (`python3 -W ignore -m models_v2.s18.b10_comp`): `--write` — пишет три таблицы; `--check` — пересчёт в памяти, сверка с файлами, тождество разд. 6.1 ≤ 1e-12, COMP из таблицы с порогами `TH` (только чтение; sha256 выходов до и после).
Таблицы (длинные): DECOMP — series, ref, section, item, key, value, first, last, n (тождество, меры на активных датах, вклад в QLIKE, годовые суммы в п. п. ln F); COMP — условия правила и справочные строки; STAB — по месяцам, сводки, повтор 5…9."""
from __future__ import annotations

import torch  # noqa: F401  (первым: потоки torch до lightgbm / xgboost, класс № 152)

import hashlib
import sys

import numpy as np
import pandas as pd

from models_v2.s11.v4_ntp_state import qlike
from models_v2.s18 import b10_comp_m as M
from models_v2.s18 import b10_comp_stab as ST
from models_v2.s18 import b10_layers as BL
from models_v2.s18 import b10_walk as BW

REP, TOL = BW.ROOT / "docs/otchety/harj_struct", 1e-12
R = BW.ROOT / "data/regen"
OUT = {k: REP / ("S_B10_%s.csv" % k) for k in ("DECOMP", "COMP", "STAB")}
IDS = {"b10": "S-B10", "b10p": "S-B10P", "b10f": "S-B10F", "b10c": "S-B10C", "b10s": "S-B10S"}
REFS = {"W5-G": tuple(IDS), "S-RCK": ("b10", "b10s")}
MARKS = ("исследовательский результат на раскрытой истории, не OOS; гипотеза выбрана после просмотра S-R, S-L, S-Z, S-RCD; история раскрыта, не независимая проверка",
         "пороги COMP (разд. 6.3 S_B10_SPEC.md) объявлены до счёта: " + ", ".join("%s = %g" % kv for kv in M.TH.items()) + "; DEVELOPMENT / HISTORICAL WALK-FORWARD; меры — на активных датах ряда")


def _ser(d: pd.DataFrame, gap, lnB, pi=None) -> dict:
    on = (np.asarray(gap) == 1) & d["refit_date"].notna().to_numpy()
    pi = d["pi"].to_numpy(float)
    return dict(pi=pi, pib=d["pi_base"].to_numpy(float) if "pi_base" in d else pi, lnC=np.log(d["C"].to_numpy(float)), bg=np.where(on, d["beta_gap"].to_numpy(float), 0.0), F=d["F"].to_numpy(float))


def load() -> dict:
    """Ряды Б10, референсы W5-G (слои над cfg8 при b ≡ 0 — побитно w5g) и S-RCK, данные окна M."""
    cx = BW.ctx()
    x, gap = cx.x, np.asarray(cx.gap)
    lay = BL.layers(x, x["C"].to_numpy(float), gap, np.zeros(2))
    refs = {"W5-G": _ser(lay.assign(C=x["C"].to_numpy(float)), gap, None), "S-RCK": _ser(pd.read_parquet(R / "harj_struct/R/rck.parquet"), gap, None)}
    sers = {v: pd.read_parquet(BW.B10_DIR / (v + ".parquet")) for v in IDS}
    return dict(cx=cx, x=x, gap=gap, lnB=np.log(x["M"].to_numpy(float)), refs=refs, sers=sers, S={v: _ser(d, gap, None) for v, d in sers.items()},
                rs=pd.read_parquet(BW.B10_DIR / "restarts.parquet"), re=pd.read_parquet(BW.B10_DIR / "_part/rerun_dlnF.parquet"))


def _win(tp, mask) -> tuple:
    t = pd.DatetimeIndex(tp)[np.asarray(mask, bool)]
    return t.min().date().isoformat(), t.max().date().isoformat(), int(len(t))


def decomp(L: dict) -> pd.DataFrame:
    rows, tp, x = [], L["x"]["t_plus"].to_numpy(), L["x"]
    for ref, vs in REFS.items():
        for v in vs:
            S, Rf, d = L["S"][v], L["refs"][ref], L["sers"][v]
            act, mon, p = d["active"].to_numpy(bool), pd.factorize(d["refit_B"])[0], M.parts(L["lnB"], S, Rf)
            add = lambda sec, it, key, val, w: rows.append(dict(series=IDS[v], ref=ref, section=sec, item=it, key=key, value=float(val), first=w[0], last=w[1], n=w[2]))
            wa, wm = _win(tp, act), _win(tp, np.ones(len(act), bool))
            add("identity", "max_abs_resid", "", np.abs(p["resid"]).max(), wm)
            add("identity", "max_abs_parts_inactive", "", max(np.abs(p[k][~act]).max() for k in ("P", "K", "Bt")) if (~act).any() else 0.0, wm)
            a, b = M.rho_pk(p["P"], p["K"], act, mon)
            add("measure", "rho_PK_dates", "", a, wa), add("measure", "rho_PK_months", "", b, wa), add("measure", "R_c", "", M.r_c(p["P"], p["K"], act), wa)
            for k in ("P", "K", "Bt", "Pr", "Pb"):
                add("sum", "sum_" + k, "", p[k][act].sum(), wa)
            for k in ("P", "K"):
                add("sum", "sumabs_" + k, "", np.abs(p[k][act]).sum(), wa)
            for k, val in M.q_parts(x["rv"].to_numpy(float), L["lnB"], S, Rf, act).items():
                add("qlike", k, "", val, wa)
            for y in sorted(set(pd.DatetimeIndex(x["d"])[act].year)):
                m = act & (pd.DatetimeIndex(x["d"]).year == y)
                for k in ("P", "K", "Bt", "Pr", "Pb"):
                    add("annual_pp", k, str(y), 100.0 * p[k][m].sum(), _win(tp, m))
    return pd.DataFrame(rows)


def stab_tables(L: dict, hess: bool = True) -> tuple:
    """(STAB, mt по рядам): месяцы, сводки, повтор 5…9 (b10), справочно Гессе (b10)."""
    mts = {v: ST.month_table(d, L["rs"], v) for v, d in L["sers"].items()}
    rows = []
    for v, mt in mts.items():
        for _, r in mt.iterrows():
            rows += [dict(series=IDS[v], section="month", key=r["refit_B"], item=k, value=float(r[k])) for k in mt.columns if k != "refit_B"]
        rows += [dict(series=IDS[v], section="summary", key="", item=k, value=val) for k, val in ST.summary(mt).items()]
    d = L["sers"]["b10"]
    if hess:
        pos = {pd.Timestamp(k).date().isoformat(): i for k, i in zip(*np.unique(d["refit_B"].to_numpy(), return_index=True))}
        hc = {k: ST.hess_corr(L["cx"], d, pos[k]) for k in mts["b10"]["refit_B"]}
        for k, h in hc.items():
            rows += [dict(series="S-B10", section="hessian", key=k, item=i, value=float(val)) for i, val in zip(("corr_b0", "corr_b1", "max_abs_grad"), h)]
        mx = np.array([np.nanmax(np.abs([h[0], h[1]])) if np.isfinite([h[0], h[1]]).any() else np.nan for h in hc.values()])
        rows += [dict(series="S-B10", section="summary", key="", item="hess_share_abs_corr_gt_09", value=float(np.mean(mx[np.isfinite(mx)] > 0.9)) if np.isfinite(mx).any() else float("nan")),
                 dict(series="S-B10", section="summary", key="", item="hess_n_months_defined", value=float(np.isfinite(mx).sum()))]
    dl, F = L["re"]["dlnF"].to_numpy(float), d["F"].to_numpy(float)
    q = lambda f: float(qlike(L["x"]["rv"].to_numpy(float), f).mean())
    rows += [dict(series="S-B10", section="rerun", key="", item="max_abs_dlnF", value=float(np.abs(dl).max())), dict(series="S-B10", section="rerun", key="", item="share_abs_dlnF_gt_001", value=float((np.abs(dl) > M.TH["dlnf"]).mean())),
             dict(series="S-B10", section="rerun", key="", item="dQLIKE", value=q(F * np.exp(dl)) - q(F)), dict(series="S-B10", section="rerun", key="", item="dQLIKE_pct", value=100.0 * (q(F * np.exp(dl)) - q(F)) / q(F)),
             dict(series="S-B10", section="rerun", key="", item="n_dates", value=float(len(dl)))]
    return pd.DataFrame(rows), mts


def comp(L: dict, stab: pd.DataFrame, dec: pd.DataFrame) -> pd.DataFrame:
    g = lambda sec, it, ser="S-B10", ref="W5-G", sec2="summary": float(stab[(stab["series"] == ser) & (stab["section"] == sec) & (stab["item"] == it)]["value"].iloc[0]) if sec != "decomp" else float(
        dec[(dec["series"] == ser) & (dec["ref"] == ref) & (dec["item"] == it)]["value"].iloc[0])
    v = dict(share_b=g("summary", "share_b_nonzero"), share_theta=g("summary", "share_theta_nonzero"), rho_pk=g("decomp", "rho_PK_dates"), r_c=g("decomp", "R_c"), rerun_share=g("rerun", "share_abs_dlnF_gt_001"),
             div_share=g("summary", "div_share"), sign_hold_0=g("summary", "sign_hold_0"), sign_hold_1=g("summary", "sign_hold_1"))
    th = dict(share_b=M.TH["share_min"], share_theta=M.TH["share_min"], rho_pk=M.TH["rho"], r_c=M.TH["rc"], rerun_share=M.TH["rerun_share"], div_share=M.TH["div_months"], sign_hold_0=M.TH["sign"], sign_hold_1=M.TH["sign"])
    rule = dict(share_b="< порога ⇒ «π не обучается» (ε_b = %g)" % M.TH["eps_b"], share_theta="< порога ⇒ «C не обучается» (ε_θ = %g)" % M.TH["eps_theta"], rho_pk="≤ порога (и R_c ≥ 0,5) ⇒ компенсация",
                r_c="≥ порога (и ρ_PK ≤ −0,5) ⇒ компенсация", rerun_share="> порога ⇒ неустойчиво (а); модуль Δ ln F > %g" % M.TH["dlnf"], div_share="≥ порога ⇒ неустойчиво (б); расхождение b > %g" % M.TH["b_div"],
                sign_hold_0="< порога у обоих s ⇒ неустойчиво (в)", sign_hold_1="< порога у обоих s ⇒ неустойчиво (в)")
    wa = dec[(dec["series"] == "S-B10") & (dec["ref"] == "W5-G") & (dec["item"] == "R_c")].iloc[0]
    rows = [dict(series="S-B10", ref="W5-G", kind="condition", item=k, value=val, threshold=th[k], rule=rule[k], text="", first=wa["first"], last=wa["last"], n=wa["n"]) for k, val in v.items()]
    code, text = M.verdict(v)
    rows.append(dict(series="S-B10", ref="W5-G", kind="verdict", item="COMP", value=float(code), threshold=float("nan"), rule="правило разд. 6.3, по порядку", text=text, first=wa["first"], last=wa["last"], n=wa["n"]))
    for var in ("b10p", "b10f", "b10c", "b10s"):
        for it in ("share_b_nonzero", "share_theta_nonzero"):
            rows.append(dict(series=IDS[var], ref="W5-G", kind="reference", item=it, value=g("summary", it, IDS[var]), threshold=M.TH["share_min"], rule="справочно", text="", first=wa["first"], last=wa["last"], n=wa["n"]))
    for it in ("hess_share_abs_corr_gt_09", "hess_n_months_defined"):
        rows.append(dict(series="S-B10", ref="W5-G", kind="reference", item=it, value=g("summary", it), threshold=0.9 if it.endswith("09") else float("nan"), rule="справочно, не условие (Гессе L_R, свободные параметры)", text="", first=wa["first"], last=wa["last"], n=wa["n"]))
    return pd.DataFrame(rows)


def verdict_of(c: pd.DataFrame) -> tuple:
    """COMP из таблицы COMP.csv (значения условий) с порогами `TH` — не из столбца текста."""
    k = c[c["kind"] == "condition"].set_index("item")["value"].to_dict()
    return M.verdict(k)


def build() -> dict:
    L = load()
    dec = decomp(L)
    stab, _ = stab_tables(L)
    return dict(DECOMP=dec, COMP=comp(L, stab, dec), STAB=stab)


def _csv(df: pd.DataFrame) -> str:
    return "\n".join("# " + m for m in MARKS) + "\n" + df.to_csv(index=False, float_format="%.10g")


def sha(paths=None) -> dict:
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in (paths or OUT.values()) if p.exists()}


def rd(p) -> pd.DataFrame:
    return pd.read_csv(p, comment="#", dtype={"key": str, "text": str, "first": str, "last": str})


def check() -> list:
    bad, t = [], build()
    for k, p in OUT.items():
        if not p.exists():
            bad.append("нет " + p.name)
            continue
        old = rd(p)
        if list(old.columns) != list(t[k].columns) or len(old) != len(t[k]):
            bad.append("%s ≠ пересчёту (форма)" % k)
        else:
            ok = all((np.allclose(old[c].astype(float), t[k][c].astype(float), rtol=1e-8, atol=1e-10, equal_nan=True) if t[k][c].dtype.kind in "fi" else (old[c].fillna("").astype(str) == t[k][c].fillna("").astype(str)).all()) for c in old.columns)
            bad += [] if ok else ["%s ≠ пересчёту" % k]
        bad += ["%s: нет пометки разд. 8 первой строкой" % k] * (not p.read_text(encoding="utf-8").startswith("# " + MARKS[0]))
    if bad:
        return bad
    dec, c = rd(OUT["DECOMP"]), rd(OUT["COMP"])
    for (s, r), g in dec[dec["item"] == "max_abs_resid"].groupby(["series", "ref"]):
        bad += ["тождество 6.1 %s/%s: %.3g > %g" % (s, r, g["value"].iloc[0], TOL)] * bool(g["value"].iloc[0] > TOL)
    inact = dec[dec["item"] == "max_abs_parts_inactive"]
    bad += ["части не нулевые вне активных дат: %s" % inact[inact["value"] > TOL]["series"].tolist()] * bool((inact["value"] > TOL).any())
    bad += ["число проверенных пар рядов ≠ 7"] * (len(dec[dec["item"] == "max_abs_resid"]) != 7)
    code, text = verdict_of(c)
    row = c[c["item"] == "COMP"].iloc[0]
    bad += ["COMP в таблице ≠ выведенному из условий и порогов"] * (int(row["value"]) != code or row["text"] != text)
    th = c[c["kind"] == "condition"].set_index("item")["threshold"].to_dict()
    bad += ["порог в таблице ≠ TH"] * (not np.allclose([th[k] for k in ("share_b", "share_theta", "rho_pk", "r_c", "rerun_share", "div_share", "sign_hold_0")], [M.TH[k] for k in ("share_min", "share_min", "rho", "rc", "rerun_share", "div_months", "sign")]))
    return bad


if __name__ == "__main__":
    if "--write" in sys.argv:
        t = build()
        for k, p in OUT.items():
            p.write_text(_csv(t[k]), encoding="utf-8")
        print("записано:", ", ".join(p.name for p in OUT.values()))
        v = rd(OUT["COMP"])
        print("COMP:", verdict_of(v))
    elif "--check" in sys.argv:
        h0 = sha()
        b = check()
        b += ["--check изменил выходы"] * (sha() != h0)
        print("b10_comp --check: %s" % ("ok" if not b else "FAIL " + "; ".join(b)))
        sys.exit(1 if b else 0)
    else:
        sys.exit("укажите --write или --check")
