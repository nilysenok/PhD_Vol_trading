"""S-T-DATA: запись выходов (--write) и проверки D.G1–D.G4 (--check, --check-pit, --check-ctl, --check-c0). Проверки только читают (sha256 выходов до и после)."""
from __future__ import annotations

import dataclasses
import hashlib
import json

import numpy as np
import pandas as pd

from models_v2.s16.x1_reg import now_text
from models_v2.s18 import c_data
from models_v2.s18 import cm_feat as CMF
from models_v2.s18 import t_data as T

REP = T.ROOT / "docs/otchety/harj_struct"
C0_CSV, DATA_MD, SPEC = REP / "S_T_C0.csv", REP / "S_T_DATA.md", REP / "S_T_SPEC.md"
CKPT, KEY = T.ROOT / "docs/otchety/harj_x1/CHECKPOINT.json", "S.T.C0"
OUT = [T.LABELS, T.FEAT, C0_CSV, DATA_MD]
CMP = ("n_S0", "a_bar", "a_lo90", "a_hi90", "corr_q_qp", "corr_q_cshare")


def sha(p) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def out_hash() -> str:
    return hashlib.sha256("".join(sha(p) if p.exists() else "-" for p in OUT).encode()).hexdigest()


def read_c0() -> pd.DataFrame:
    return pd.read_csv(C0_CSV, float_precision="round_trip")


def merge_key(val: dict) -> None:
    """Слияние ключа в CHECKPOINT: прочие ключи побайтно не меняются; формат indent 1 / sort_keys / без перевода строки проверяется до записи."""
    txt = CKPT.read_text(encoding="utf-8")
    cp, dump = json.loads(txt), lambda c: json.dumps(c, indent=1, sort_keys=True, ensure_ascii=False)
    if dump(cp) != txt:
        raise SystemExit("CHECKPOINT.json: формат не совпадает с indent 1 / sorted keys")
    if KEY in cp:
        if {k: v for k, v in cp[KEY].items() if k != "written_at"} != {k: v for k, v in val.items() if k != "written_at"}:
            raise SystemExit("ключ %s уже есть и отличается — не перезаписывается" % KEY)
        return
    cp[KEY] = val
    tmp = CKPT.with_suffix(".tmp")
    tmp.write_text(dump(cp), encoding="utf-8")
    tmp.replace(CKPT)


def report_md(lab, feat, t) -> str:
    v, (a, b, c) = dict(zip(t["item"], t["value"])), T.verdict(t)
    yr = "\n".join("| %d | %.4f | %.4f | %.4f |" % (y, *(v["year_%d_%s" % (y, k)] for k in ("ell_over_rv", "ellp_over_rv", "rev_over_f2"))) for y in range(2015, 2027))
    return "\n".join([
        "# S-T-DATA — метки ℓ и условие C0 (сгенерировано `t_data --write`; DEVELOPMENT; метки, не прогнозы)", "",
        "- Сессий %d; тождество c + ℓ + p′ + u = RV: max отн. %.2e; лаговых нулей (ячеек) %d; z_L-границ %d; ℓ < 0 обрезано в признаках: %d." % (
            len(lab), lab["ident_err"].abs().max(), lab["n_lag0"].sum(), feat["n_floor"].sum(), (lab[["ell", "ell_p", "ell_s"]] < 0).sum().sum()),
        "- **C0 = %s**: C0-a %s (ā = %.6f, 90%% [%.6f; %.6f], |S0| = %d); C0-b %s (corr ln q, ln q^p = %.4f; corr ln q, ln(c_m/RV_m) = %.4f; порог 0,8)." % (
            c, a, v["a_bar"], v["a_lo90"], v["a_hi90"], v["n_S0"], b, v["corr_q_qp"], v["corr_q_cshare"]),
        "- Диагностика А1b: ā = %.6f [%.6f; %.6f], n = %d, corr(q, q^s) = %.4f. А4: доля ℓ^rev/Σf² = %.5f против ℓ/(c + p) = %.5f." % (
            v["diag_a1b_bar"], v["diag_a1b_lo90"], v["diag_a1b_hi90"], v["diag_a1b_n"], v["diag_corr_q_qs"], v["diag_a4_share_rev_f2"], v["diag_ell_share_of_cp"]),
        "- Колонка `f2` (Σ f² по покрытым барам) добавлена в `labels.parquet`: ℓ^rev в f²-единицах, доля — к f², а не к RV (f безразмерен).", "",
        "| год | Σℓ/ΣRV | Σℓ^p/ΣRV | Σℓ^rev/Σf² |", "|---|---|---|---|", yr, ""])


def write_all() -> int:
    lab = T.build_labels(c_data.build_inputs())
    cm = CMF.load_feat()
    feat = T.build_feat(lab, cm)
    T.save(lab, T.LABELS)
    T.save(feat, T.FEAT)
    t = pd.concat([T.c0_rows(lab, feat, cm), T.year_rows(lab)], ignore_index=True)
    t.to_csv(C0_CSV, index=False, lineterminator="\n")
    DATA_MD.write_text(report_md(lab, feat, t), encoding="utf-8")
    v, (a, b, c) = dict(zip(t["item"], t["value"])), T.verdict(t)
    merge_key(dict(spec_sha256=sha(SPEC), written_at=now_text(), **{k: (int(v[k]) if k == "n_S0" else v[k]) for k in CMP}, c0a=a, c0b=b, c0=c,
                   labels_sha256=sha(T.LABELS), csv_sha256=sha(C0_CSV)))
    print("labels %d, feat %d; C0 = %s (ā = %.5f, lo90 = %.5f, corr %.3f / %.3f)" % (len(lab), len(feat), c, v["a_bar"], v["a_lo90"], v["corr_q_qp"], v["corr_q_cshare"]))
    return 0


def check() -> list:
    h0, bad = out_hash(), []
    lab, feat, tab, cm = pd.read_parquet(T.LABELS), pd.read_parquet(T.FEAT), CMF.load_c(), CMF.load_feat()
    n, rv, ell = len(lab), lab["rv"].to_numpy(), lab["ell"].to_numpy()
    if not (n == 3124 and (lab.index == tab.index).all()):
        bad.append("сетка не 3124 сессии C_sessions")
    bad += ["%s ≠ C_sessions побитно" % k for k, kc in (("c", "rv_common"), ("p", "rv_specific"), ("u", "rv_uncovered")) if not np.array_equal(lab[k].to_numpy(), tab[kc].to_numpy())]
    idm = np.abs(lab["c"] + lab["ell"] + lab["pprime"] + lab["u"] - lab["rv"]).to_numpy() / rv
    dp = np.abs(lab["p"] - lab["ell"] - lab["pprime"]).to_numpy() / rv
    print("сессий %d; тождество c + ℓ + p′ + u = RV: max отн. %.2e; |p − ℓ − p′|/RV max %.2e; min ℓ/RV %.2e" % (n, idm.max(), dp.max(), (ell / rv).min()))
    if not (idm.max() <= 1e-13 and dp.max() <= 1e-13 and (ell >= -1e-12 * rv).all()):
        bad.append("тождество / вложенность проекций")
    for sfx in ("", "_p", "_s"):
        d = np.nanmax(feat["sL" + sfx].to_numpy() - cm["sp"].to_numpy())
        bad += [] if d <= 1e-12 else ["ŝ_L%s > ŝ_p (превышение %.2e)" % (sfx, d)]
    print("лаговых нулей (ячеек) %d, на сессию %.2f; z_L-границ %d" % (lab["n_lag0"].sum(), lab["n_lag0"].mean(), feat["n_floor"].sum()))
    if not np.array_equal(feat.to_numpy(float), T.build_feat(lab, cm).to_numpy(float), equal_nan=True):
        bad.append("feat_t не воспроизводится из labels")
    return bad + ([] if out_hash() == h0 else ["выходы изменены --check"])


def _inputs():
    inp, lab = c_data.build_inputs(), pd.read_parquet(T.LABELS)
    return inp, lab, int(np.argmax(lab["n_cov"].to_numpy() > 0))


def _synth(noise: bool, g) -> np.ndarray:
    q = []
    for _ in range(200):
        f = g.normal(0, 1, 53)
        x = T.lag_gain((np.r_[0.0, f[:-1]] if noise else 0.0) + g.normal(0, 1, 53), f, f)
        q.append(x["ell"] / x["p"])
    return np.array(q)


def check_pit() -> list:
    h0, bad = out_hash(), []
    inp, lab, first = _inputs()
    rng = np.random.default_rng(0)
    for s in sorted(rng.choice(np.arange(600, len(lab)), 3, replace=False)):
        e = int(inp.off[s + 1])
        r2, R2, rv2 = inp.r.copy(), inp.R.copy(), inp.rv.copy()
        r2[e:], R2[e:], rv2[s + 1:] = rng.normal(0, 1, len(r2) - e), rng.normal(0, 1, R2[e:].shape), rng.uniform(1, 1e3, len(rv2) - s - 1)
        i2 = dataclasses.replace(inp, r=r2, R=R2, rv=rv2)
        row = T.label_row(i2, int(s), T.factor(i2, int(s)), T.factor(i2, int(s) - T.SHIFT), first)
        same = all(np.array_equal(np.float64(row[k]), np.float64(lab.iloc[s][k]), equal_nan=True) for k in lab.columns)
        print("порча баров сессий > %s: строка %s" % (lab.index[s].date(), "не изменилась" if same else "ИЗМЕНИЛАСЬ"))
        bad += [] if same else ["порча будущего меняет строку %s" % lab.index[s].date()]
    bad += [] if "SBER" not in c_data.POOL else ["SBER в факторе"]
    g = np.random.default_rng(1)
    q1, q0 = _synth(True, g), _synth(False, g)
    e0, se = 2 / 52, q0.std(ddof=1) / np.sqrt(len(q0))
    print("синтетика r_k = f_{k−1} + шум: среднее ℓ/p = %.3f (ожидание 0,5; порог 0,4)" % q1.mean())
    print("синтетика r независим от f: среднее ℓ/p = %.4f, 2/(n−1) = %.4f, 3 ст. ош. = %.4f" % (q0.mean(), e0, 3 * se))
    bad += [] if q1.mean() >= 0.4 else ["синтетика с лагом: ℓ/p < 0,4"]
    bad += [] if abs(q0.mean() - e0) <= 3 * se else ["синтетика без лага вне ожидания"]
    return bad + ([] if out_hash() == h0 else ["выходы изменены --check-pit"])


def check_ctl() -> list:
    h0, bad = out_hash(), []
    inp, lab, first = _inputs()
    nan = np.isnan(lab["ell_s"].to_numpy())
    print("А1b: NaN у %d первых сессий (s − 252 < первой покрытой %s)" % (nan.sum(), lab.index[first].date()))
    bad += [] if (nan == (np.arange(len(lab)) < first + T.SHIFT)).all() else ["ell_s NaN не ровно у s − 252 < первой покрытой"]
    for s in sorted(np.random.default_rng(0).choice(np.arange(first + T.SHIFT, len(lab)), 4, replace=False)):
        a, e = int(inp.off[s]), int(inp.off[s + 1])
        f, fr, r = T.factor(inp, s), T.factor(inp, s - T.SHIFT), inp.r[a:e]
        g, gs, cv, m = T.perm_source(f, s), T.shift_source(fr, e - a), np.isfinite(f), min(e - a, len(fr))
        a1, row = T.lag_gain(r, f, g), lab.iloc[s]
        good = (np.array_equal(g, T.perm_source(f, s), equal_nan=True) and (np.isfinite(g) == cv).all() and a1["c"] == T.lag_gain(r, f, f)["c"]
                and np.isclose(np.square(g[cv]).sum(), np.square(f[cv]).sum(), rtol=1e-12, atol=0)
                and np.array_equal(gs[:m], fr[:m], equal_nan=True) and np.isnan(gs[m:]).all()
                and T.SC * a1["ell"] == row["ell_p"] and T.SC * T.lag_gain(r, f, gs)["ell"] == row["ell_s"])
        print("сессия %s: перестановка и сдвиг %s" % (lab.index[s].date(), "ок" if good else "НЕ ок"))
        bad += [] if good else ["контроли А1/А1b сессии %s" % lab.index[s].date()]
    return bad + ([] if out_hash() == h0 else ["выходы изменены --check-ctl"])


def check_c0() -> list:
    h0, bad = out_hash(), []
    lab, feat, cm, t = pd.read_parquet(T.LABELS), pd.read_parquet(T.FEAT), CMF.load_feat(), read_c0()
    v, s0 = dict(zip(t["item"], t["value"])), (lab.index >= T.LO) & (lab.index <= T.HI) & (lab["n_cov"] >= 10)
    print("|S0| = %d (%s … %s); в таблице %d" % (s0.sum(), lab.index[s0][0].date(), lab.index[s0][-1].date(), v["n_S0"]))
    bad += [] if s0.sum() == v["n_S0"] and lab.index[s0][-1] < pd.Timestamp("2018-01-01") else ["S0"]
    bad += [] if all(v[k] == x for k, x in T.CONST.items()) else ["константы C0 в таблице ≠ 0; 0,8; 20; 10 000; 0"]
    late = lambda d: d.index >= "2018-01-01"
    l2, f2, c2 = lab.copy(), feat.copy(), cm.copy()
    l2.loc[late(l2), ["ell", "ell_p", "ell_s", "rv", "c", "p", "f2", "ell_rev"]], f2.loc[late(f2)], c2.loc[late(c2), ["p_m", "c_m", "rv"]] = 7.0, 7.0, 7.0
    base = T.c0_rows(lab, feat, cm)
    spoiled = base.equals(T.c0_rows(l2, f2, c2))
    print("C0 при испорченных данных ≥ 2018: %s" % ("не изменился" if spoiled else "ИЗМЕНИЛСЯ"))
    bad += [] if spoiled else ["C0 читает даты ≥ 2018"]
    bad += [] if np.array_equal(t.set_index("item").loc[base["item"], "value"].to_numpy(), base["value"].to_numpy()) else ["S_T_C0.csv ≠ пересчёту из labels"]
    a, b, c = T.verdict(t)
    print("из таблицы: C0-a %s, C0-b %s, C0 %s (ā = %.6f, lo90 = %.6f, corr %.4f / %.4f)" % (a, b, c, v["a_bar"], v["a_lo90"], v["corr_q_qp"], v["corr_q_cshare"]))
    bad += [] if (v["C0a"], v["C0b"], v["C0"]) == (float(a), float(b), float(c)) else ["итоговые строки таблицы ≠ выводу"]
    k = json.loads(CKPT.read_text(encoding="utf-8")).get(KEY, {})
    same = all(k.get(x) == (int(v[x]) if x == "n_S0" else v[x]) for x in CMP) and (k.get("c0a"), k.get("c0b"), k.get("c0")) == (a, b, c)
    bad += [] if same and k.get("csv_sha256") == sha(C0_CSV) and k.get("labels_sha256") == sha(T.LABELS) else ["ключ S.T.C0 ≠ таблице"]
    return bad + ([] if out_hash() == h0 else ["выходы изменены --check-c0"])


def main(argv) -> int:
    if "--write" in argv:
        return write_all()
    fn = {"--check": check, "--check-pit": check_pit, "--check-ctl": check_ctl, "--check-c0": check_c0}
    key = next((k for k in fn if k in argv), None)
    if key is None:
        raise SystemExit("укажите --check, --check-pit, --check-ctl, --check-c0 или --write")
    bad = fn[key]()
    print("%s: %s" % (key, "ok" if not bad else "FAIL " + "; ".join(bad)))
    return 1 if bad else 0
