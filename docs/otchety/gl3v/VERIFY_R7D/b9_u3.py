"""VERIFY_R7D: блок В9 (режимы — терцили RV рынка) и У3 H1.8 (режимы — состояние выше/не выше медианы). Свой код, модули авторов не импортируются.
Определения — по тексту FIX/DEF7_V9.md. Запуск: python3 -W ignore b9_u3.py [--mutants]
Мутанты (на копии своего кода, флаг MUT): whole — порог по всей выборке; shift — режим со сдвигом на день; swap — перепутаны низкий и высокий."""
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H.parent / "VERIFY_R6"))
import w1_core as C  # noqa: E402

out, _, frames = pickle.load(open(H.parent / "VERIFY_R7/y2_result.pkl", "rb"))
MOD = ["HAR-J", "XGBoost", "LightGBM", "Гибрид", "GJR-GARCH", "LSTM", "GRU"]
TXT = (C.TAB / "TAB_ITOG_BLOCKS.md").read_text(encoding="utf-8")
CNT = {}
BAD = []


def rec(tag, key, ok):
    c = CNT.setdefault(tag, [0, 0])
    c[0] += 1
    if not ok:
        c[1] += 1
        BAD.append((tag, key))


def mutate(lab, mut):
    """лab: массив режимов -1/0/1/2 (В9) либо -1/0/1 (У3)."""
    lab = np.array(lab)
    if mut == "shift":
        lab = np.r_[-1, lab[:-1]]
    elif mut == "swap":
        top = lab.max()
        new = lab.copy()
        new[lab == 0], new[lab == top] = top, 0
        lab = new
    return lab


# ------------------------------------------------------------------ В9
def v9_labels(m, mut=None, min_past=250):
    """m[i] — RV рынка на дату i (NaN вначале). Пороги по m[:i+1] (конечные); whole — по всей выборке."""
    n = len(m)
    lab = np.full(n, -1)
    allq = np.quantile(m[np.isfinite(m)], [1 / 3, 2 / 3])
    for i in range(n):
        past = m[: i + 1]
        past = past[np.isfinite(past)]
        if not np.isfinite(m[i]) or len(past) < min_past:
            continue
        q1, q2 = allq if mut == "whole" else np.quantile(past, [1 / 3, 2 / 3])
        lab[i] = 0 if m[i] <= q1 else (2 if m[i] > q2 else 1)
    return mutate(lab, mut)


def v9_market(f1):
    dts = np.sort(f1.date.unique())
    mk = f1.groupby("date").rv.mean().reindex(dts).to_numpy()
    return dts, np.r_[np.nan, mk[:-1]]


def block_v9(mut=None, quiet=False):
    """Возвращает число расхождений блока В9 (75 проверок) для варианта mut."""
    com1 = C.common_keys(list(frames[1].values()))
    f1 = C.restrict(frames[1]["HAR-J"], com1)
    dts, m = v9_market(f1)
    lab = pd.Series(v9_labels(m, mut), index=dts)
    seg = TXT[TXT.index("**В9**"):TXT.index("**В10**")]
    parts = re.split(r"\nh = (\d+); строк: ", seg)[1:]
    tag = "В9" + (f" мутант {mut}" if mut else "")
    CNT.pop(tag, None)
    for h, body in zip(parts[0::2], parts[1::2]):
        h = int(h)
        cnt = {k: int(v) for k, v in re.findall(r"(низкий|средний|высокий|не определён) (\d+)", body.splitlines()[0])}
        com = C.common_keys(list(frames[h].values()))
        fr = {mm: C.restrict(frames[h][mm], com) for mm in MOD}
        ref = fr["HAR-J"]
        lb = ref.date.map(lab).fillna(-1).astype(int)
        mine = {"низкий": int((lb == 0).sum()), "средний": int((lb == 1).sum()), "высокий": int((lb == 2).sum()), "не определён": int((lb == -1).sum())}
        for k, v in cnt.items():
            rec(tag, ("счётчик", h, k), mine[k] == v)
        for ln in body.splitlines():
            c = [x.strip() for x in ln.strip().strip("|").split("|")]
            if len(c) == 4 and c[0] in MOD:
                f = fr[c[0]]
                lbm = f.date.map(lab).fillna(-1).astype(int)
                for j, rg in enumerate((0, 1, 2)):
                    v = float(c[1 + j].replace(",", "."))
                    mine_v = f[lbm == rg].groupby("ticker").q.mean().mean()
                    rec(tag, (h, c[0], rg), abs(v - round(float(mine_v), 4)) < 1e-9)
    a, b = CNT[tag]
    if not quiet:
        print(f"{tag}: проверено {a}, расхождений {b}")
    return a, b, lab, dts, m


# ------------------------------------------------------------------ У3
def u3_labels(r, h, mut=None):
    n = len(r)
    st = np.full(n, np.nan)
    cs = np.r_[0.0, np.cumsum(r)]
    for i in range(h + 21, n):
        lo, hi = i - h - 21, i - h
        st[i] = (cs[hi + 1] - cs[lo]) / 22.0
    lab = np.full(n, -1)
    fin = np.isfinite(st)
    allmed = np.median(st[fin])
    for i in range(n):
        past = st[: i + 1]
        past = past[np.isfinite(past)]
        if not fin[i] or len(past) < 252:
            continue
        med = allmed if mut == "whole" else np.median(past)
        lab[i] = 1 if st[i] > med else 0
    return mutate(lab, mut), st


def u3_pair(h, base_frame):
    a = frames[h]["Гибрид"]
    k = C.common_keys([a, base_frame])
    a, b = C.restrict(a, k), C.restrict(base_frame, k)
    a = a.sort_values(["date", "ticker"]).reset_index(drop=True)
    b = b.sort_values(["date", "ticker"]).reset_index(drop=True)
    assert (a.date.to_numpy() == b.date.to_numpy()).all() and (a.ticker.to_numpy() == b.ticker.to_numpy()).all()
    L = a[["date", "ticker", "rv"]].copy()
    L["qa"], L["qb"] = a.q.to_numpy(), b.q.to_numpy()
    return L


def u3_row(L, h, mut=None):
    dts = np.sort(L.date.unique())
    r = L.groupby("date").rv.mean().reindex(dts).to_numpy()
    lab, st = u3_labels(r, h, mut)
    s = pd.Series(lab, index=dts)
    lb = L.date.map(s)
    res = {"none": int((lab < 0).sum())}
    for g in (0, 1):
        sub = L[lb == g]
        t = sub.groupby("ticker")[["qa", "qb"]].mean()
        res[g] = 100 * (1 - t.qa.mean() / t.qb.mean()) if sub.ticker.nunique() == 17 else float("nan")
    t = L.groupby("ticker")[["qa", "qb"]].mean()
    res["delta"] = 100 * (1 - t.qa.mean() / t.qb.mean())
    ya = L.groupby([L.date.dt.year, "ticker"]).qa.mean().groupby(level=0).mean()
    yb = L.groupby([L.date.dt.year, "ticker"]).qb.mean().groupby(level=0).mean()
    res["years"] = int((ya < yb).sum())
    res["tick"] = int((t.qa < t.qb).sum())
    res["u3"] = bool(res[0] > 0 and res[1] > 0)
    u0, u1, u2 = res["delta"] > 0, res["years"] >= 6, res["tick"] >= 12
    if u0 and u1 and u2 and res["u3"]:
        res["verdict"] = "подтверждена по принятому критерию"
    elif u0 and (u1 + u2 + res["u3"]) == 2:
        res["verdict"] = "подтверждена частично"
    else:
        res["verdict"] = "не подтверждена"
    return res, dts, lab, st, r


BASES = {  # (h, подпись base в FINAL_H18) -> модель в manifest
    (1, "HAR-J"): "HAR-J", (5, "HAR-J"): "HAR-J", (22, "HAR-J"): "HAR-J",
    (1, "XGBoost"): "XGBoost", (5, "XGBoost"): "XGBoost", (22, "XGBoost"): "XGBoost",
    (1, "LightGBM"): "LightGBM", (5, "LightGBM"): "LightGBM", (22, "LightGBM"): "LightGBM",
}


def base_frame(h, name):
    return C.loss_frame(*C.load_ver(C.exact(h, name)))


def block_u3(mut=None, only_harj=False, quiet=False):
    t18 = pd.read_csv(C.OT / "STAT/FINAL_H18.csv")
    tag = "У3" + (f" мутант {mut}" if mut else "")
    CNT.pop(tag, None)
    cache = {}
    for _, r in t18.iterrows():
        h = int(r.h)
        name = r.base.split(":")[0]
        if only_harj and name != "HAR-J":
            continue
        try:
            bf = base_frame(h, name)
        except Exception as e:  # noqa
            if not quiet:
                print("  нет базы", h, name, type(e).__name__, e)
            continue
        L = u3_pair(h, bf)
        res, *_ = u3_row(L, h, mut)
        key = (h, name)
        rec(tag, key + ("high",), abs(r.delta_high - res[1]) < 5e-6 * max(1, abs(res[1])) + 1e-6)
        rec(tag, key + ("low",), abs(r.delta_low - res[0]) < 5e-6 * max(1, abs(res[0])) + 1e-6)
        rec(tag, key + ("none",), int(r.regime_none_dates) == res["none"])
        rec(tag, key + ("u3",), (r.u3 == "да") == res["u3"])
        rec(tag, key + ("delta",), abs(r.delta_pct - res["delta"]) < 1e-5)
        rec(tag, key + ("years",), int(r.years_win) == res["years"])
        rec(tag, key + ("tick",), int(r.tickers_win) == res["tick"])
        rec(tag, key + ("verdict",), r.verdict == res["verdict"])
    a, b = CNT[tag]
    if not quiet:
        print(f"{tag}: проверено {a}, расхождений {b}")
    return a, b


def pit_tests():
    """PIT: меняем данные после даты c — метки до c (В9) / до c+h (У3) не меняются; мутант «весь период» — меняются."""
    rng = np.random.default_rng(7)
    com1 = C.common_keys(list(frames[1].values()))
    f1 = C.restrict(frames[1]["HAR-J"], com1)
    dts, m = v9_market(f1)
    c = 1500
    m2 = m.copy()
    m2[c + 1:] = m2[c + 1:] * rng.uniform(0.2, 5, len(m2) - c - 1)
    base = v9_labels(m)
    ok = (v9_labels(m2)[: c + 1] == base[: c + 1]).all()
    bad_mut = not (v9_labels(m2, "whole")[: c + 1] == v9_labels(m, "whole")[: c + 1]).all()
    print(f"PIT В9: метки до даты {pd.Timestamp(dts[c]).date()} не меняются при изменении будущего: {ok}; мутант 'whole' нарушает PIT: {bad_mut}")
    rec("PIT В9", "labels", ok)
    rec("PIT В9 мутант whole нарушает", "labels", bad_mut)
    for h in (1, 5, 22):
        dd = np.sort(f1.date.unique())
        r = f1.groupby("date").rv.mean().reindex(dd).to_numpy()
        r2 = r.copy()
        r2[c + 1:] = r2[c + 1:] * rng.uniform(0.2, 5, len(r2) - c - 1)
        l1, _ = u3_labels(r, h)
        l2, _ = u3_labels(r2, h)
        okh = (l1[: c + h + 1] == l2[: c + h + 1]).all()
        w1, _ = u3_labels(r, h, "whole")
        w2, _ = u3_labels(r2, h, "whole")
        badh = not (w1[: c + h + 1] == w2[: c + h + 1]).all()
        print(f"PIT У3 h={h}: метки до сессии c+h не меняются: {okh}; мутант 'whole' нарушает: {badh}")
        rec("PIT У3", h, okh)
        rec("PIT У3 мутант whole нарушает", h, badh)


def labels_vs_def7():
    a, b, lab, dts, m = block_v9(quiet=True)
    d = pd.read_csv(C.OT / "FIX/DEF7_V9_LABELS.csv", parse_dates=["date"])
    # у автора 39236 ключей общего ряда h=1 — те же даты?
    s = pd.Series(lab, index=pd.to_datetime(dts))
    mm = pd.Series(m, index=pd.to_datetime(dts))
    j = d.set_index("date")
    rec("В9 метки = DEF7_V9_LABELS", "n дат", len(j) == len(s))
    rec("В9 метки = DEF7_V9_LABELS", "regime", (j.regime.reindex(s.index).to_numpy() == s.to_numpy()).all())
    both = np.isfinite(j.m.reindex(s.index).to_numpy()) & np.isfinite(mm.to_numpy())
    rec("В9 метки = DEF7_V9_LABELS", "m", np.allclose(j.m.reindex(s.index).to_numpy()[both], mm.to_numpy()[both], rtol=0, atol=1e-11))
    # HARJ_H1
    hj = pd.read_csv(C.OT / "FIX/DEF7_V9_HARJ_H1.csv").set_index("ticker")
    com1 = C.common_keys(list(frames[1].values()))
    f = C.restrict(frames[1]["HAR-J"], com1)
    lb = f.date.map(s).fillna(-1).astype(int)
    for g, col, ncol in ((0, "низкий", "n_низкий"), (1, "средний", "n_средний"), (2, "высокий", "n_высокий")):
        sub = f[lb == g]
        t = sub.groupby("ticker").q.agg(["mean", "size"])
        for tk, row in t.iterrows():
            rec("DEF7_V9_HARJ_H1", (tk, col), abs(row["mean"] - hj.loc[tk, col]) < 1e-9 and row["size"] == hj.loc[tk, ncol])
        rec("DEF7_V9_HARJ_H1", ("М17", col), abs(t["mean"].mean() - hj.loc["М17 (среднее по 17)", col]) < 1e-9)
    # U3 labels
    u = pd.read_csv(C.OT / "FIX/DEF7_U3_LABELS.csv", parse_dates=["date"])
    for h in (1, 5, 22):
        bf = base_frame(h, "HAR-J")
        L = u3_pair(h, bf)
        res, dd, lab3, st, r = u3_row(L, h)
        uu = u[u.h == h].set_index("date")
        rec("DEF7_U3_LABELS", (h, "n"), len(uu) == len(dd))
        rec("DEF7_U3_LABELS", (h, "regime"), (uu.regime.reindex(pd.to_datetime(dd)).to_numpy() == lab3).all())
        fin = np.isfinite(st)
        rec("DEF7_U3_LABELS", (h, "state"), np.allclose(uu.state.reindex(pd.to_datetime(dd)).to_numpy()[fin], st[fin], atol=1e-11, rtol=0))
        rec("DEF7_U3_LABELS", (h, "rv_day"), np.allclose(uu.rv_day.reindex(pd.to_datetime(dd)).to_numpy(), r, atol=1e-11, rtol=0))


def slide13():
    """Слайд 13: строки H1.8 — QLIKE эталона/новой, Δ, вердикт — против моего пересчёта на парных ключах; вердикт из U0–U3."""
    tag = "Слайд 13 H1.8"
    txt = (C.OT / "PRES/SLAJD_13.md").read_text(encoding="utf-8")
    rows = [ln for ln in txt.splitlines() if ln.startswith("| H1.8")]
    rec(tag, "число строк", len(rows) == 3)
    fz = {}
    for ln in rows:
        c = [x.strip() for x in ln.strip("|").split("|")]
        h = int(re.match(r"h(\d+)", c[1]).group(1))
        bf = base_frame(h, "HAR-J")
        L = u3_pair(h, bf)
        res, *_ = u3_row(L, h)
        t = L.groupby("ticker")[["qa", "qb"]].mean()
        ref, new = round(float(t.qb.mean()), 4), round(float(t.qa.mean()), 4)
        num = lambda s: float(s.replace(",", ".").replace("−", "-"))  # noqa: E731
        rec(tag, (h, "QLIKE эталона"), abs(num(c[2]) - ref) < 1e-9)
        rec(tag, (h, "QLIKE новой"), abs(num(c[3]) - new) < 1e-9)
        rec(tag, (h, "Δ"), abs(num(c[4]) - round(res["delta"], 2)) < 1e-9)
        if h in (1, 5):
            rec(tag, (h, "вердикт"), c[7].startswith(res["verdict"]) and "отложенная проверка Ж7" in c[7])
            rec(tag, (h, "гибрид h5 подписан C7 ANC"), (h != 5) or "C7 ANC" in c[1])
        else:
            rec(tag, (h, "вердикт"), c[7].startswith("недостаточно данных") and "резерв = LightGBM" in c[7])
        rec(tag, (h, "У3 в моём расчёте"), res["u3"] == (h != 22))
    # статья FINAL.md: числа У3 в строках H1.8
    fm = (C.OT / "STAT/FINAL.md").read_text(encoding="utf-8")
    for h in (1, 5, 22):
        bf = base_frame(h, "HAR-J")
        L = u3_pair(h, bf)
        res, *_ = u3_row(L, h)
        ln = [x for x in fm.splitlines() if x.startswith("| H1.8") and f"| h{h} |" in x][0]
        g = re.search(r"У3 режимы Δ высокий (-?[\d.]+) %, низкий (-?[\d.]+) %: (да|нет)", ln)
        rec("FINAL.md У3 подписи", (h, "high"), abs(float(g.group(1)) - round(res[1], 2)) < 1e-9)
        rec("FINAL.md У3 подписи", (h, "low"), abs(float(g.group(2)) - round(res[0], 2)) < 1e-9)
        rec("FINAL.md У3 подписи", (h, "флаг"), (g.group(3) == "да") == res["u3"])


if __name__ == "__main__":
    a, b, *_ = block_v9()
    ua, ub = block_u3()
    pit_tests()
    labels_vs_def7()
    slide13()
    print()
    for k, (a_, b_) in CNT.items():
        print(f"{k:40s} проверено {a_:4d} расхождений {b_}")
    print("РАСХОЖДЕНИЯ:", BAD[:40])
    if "--mutants" in sys.argv:
        print("\n== МУТАНТЫ ==")
        for mut in ("whole", "shift", "swap"):
            a, b, *_ = block_v9(mut)
            ua, ub = block_u3(mut, quiet=True)
            print(f"  В9 мутант {mut}: расхождений {b} из {a}  — {'ПОЙМАН' if b > 0 else 'НЕ ПОЙМАН'}")
            print(f"  У3 мутант {mut}: расхождений {ub} из {ua}  — {'ПОЙМАН' if ub > 0 else 'НЕ ПОЙМАН'}")
