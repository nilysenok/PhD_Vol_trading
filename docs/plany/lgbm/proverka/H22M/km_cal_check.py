"""G1: мой календарь «на d» против tcal обоих рядов автора (2017–2025) и против kalendar_pit.csv автора (состояния дней на каждую дату d)."""
import csv
import sys

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

P = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22M"
sys.path.insert(0, P)
import km_cal as K  # noqa: E402

AUT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/"
LIM = K.LIM


def read_series(name):
    t = ds.dataset(AUT + f"h22m/{name}.full.h22.parquet").to_table(filter=ds.field("date") < LIM.to_pydatetime()).to_pandas()
    for c in ("date", "tcal", "tpan"):
        t[c] = pd.to_datetime(t[c])
    return t.sort_values(["date", "ticker"]).reset_index(drop=True)


def read_author_cal():
    rows = []
    with open(AUT + "kalendar/kalendar_pit.csv", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if pd.Timestamp(r["date"]) < LIM:
                rows.append((pd.Timestamp(r["date"]), r["trading"] == "1", pd.Timestamp(r["known_from"]),
                             pd.Timestamp(r["known_to"]) if r["known_to"] else None))
    return rows


def author_state(rows_by_day, d):
    st = {}
    for x, vs in rows_by_day.items():
        best = None
        for tr, kf, kt in vs:
            if kf <= d and (kt is None or kt >= d) and (best is None or kf >= best[1]):
                best = (tr, kf)
        if best is not None:
            st[x] = best[0]
    return st


def main():
    cal, facts, proj, pdts = K.default_cal(True)
    cal0 = K.Cal(K.build_events(facts, proj, None))
    # умолчание «как в панели»: какие дни понадобились (мой расчёт)
    dflt = sorted({e[3] for e in cal.ev if e[1] == 2})
    print("умолчание ❓ (мои дни, где календарь на конец ≠ даты панели, ≤", pdts.max().date(), "):", [str(x.date()) for x in dflt])
    print("версий мой календарь:", len(cal.ev), "| дней:", len({e[3] for e in cal.ev}))
    a1, a2 = read_series("H22-11.ENS.K"), read_series("H22-18.ENSK1.K")
    du = np.sort(a1["date"].unique())
    tg = K.targets(cal, [pd.Timestamp(x) for x in du])
    m = pd.Series(tg, index=pd.DatetimeIndex(du))
    for nm, a in (("ENS.K", a1), ("ENSK1.K", a2)):
        mine = m.reindex(a["date"]).to_numpy()
        ours, auth = pd.to_datetime(pd.Series(mine)), a["tcal"]
        same = (ours.to_numpy() == auth.to_numpy()) | (ours.isna().to_numpy() & auth.isna().to_numpy())
        print(f"{nm}: строк {len(a)}, tcal совпал {int(same.sum())} ({same.mean():.6f}); NaT у меня {int(ours.isna().sum())}, у автора {int(auth.isna().sum())}")
        if (~same).any():
            print(a.loc[~same, ["date", "ticker", "tcal"]].assign(mine=ours[~same].to_numpy()).head(30).to_string())
    # по датам d
    am = a1.groupby("date")["tcal"].agg(lambda s: s.nunique(dropna=False))
    print("дат d:", len(du), "| дат, где tcal автора неоднороден по бумагам:", int((am > 1).sum()))
    ad = a1.groupby("date")["tcal"].first()
    ok = [(pd.isna(ad[d]) and pd.isna(m[d])) or (ad[d] == m[d]) for d in m.index]
    print("по датам d совпало:", int(sum(ok)), "из", len(ok))
    # состояния дней: мой календарь против файла автора на каждую d
    rows = read_author_cal()
    by = {}
    for x, tr, kf, kt in rows:
        by.setdefault(x, []).append((tr, kf, kt))
    # изменения возможны только в известных точках known_from: проверяем на всех d из du
    bad = 0
    bad_ex = []
    prev_n = None
    cache = None
    for d in du:
        d = pd.Timestamp(d)
        n = int(np.searchsorted(cal.kf, np.datetime64(d), side="right"))
        if n == prev_n and cache is not None:
            continue
        prev_n = n
        ms = cal.state_at(d)
        as_ = author_state(by, d)
        mt = {x for x, t in ms.items() if t}
        at = {x for x, t in as_.items() if t}
        if mt != at:
            bad += 1
            if len(bad_ex) < 5:
                bad_ex.append((str(d.date()), sorted(str(x.date()) for x in mt ^ at)[:8]))
        cache = True
    print("состояний (меняющихся точек known_from среди d) проверено, расхождений торговых множеств:", bad, bad_ex)
    # конец периода против панели
    st = cal.state_at(pdts.max())
    endset = {x for x, t in cal.state_at(pd.Timestamp("2026-03-01")).items() if t and x <= pdts.max()}
    ps = set(pdts)
    print("конец периода, мой календарь ↔ панель до", pdts.max().date(), ": только в календаре", len(endset - ps), "только в панели", len(ps - endset - {x for x in ps if x < K.START}), "(панельных дат до начала файла:", len([x for x in ps if x < K.START]), ")")
    # без умолчания: какие дни расходятся
    e0 = {x for x, t in cal0.state_at(pd.Timestamp("2026-03-01")).items() if t and x <= pdts.max()}
    print("до умолчания: только в календаре:", sorted(str(x.date()) for x in e0 - ps), "| только в панели:", sorted(str(x.date()) for x in ps - e0 if x >= K.START))


if __name__ == "__main__":
    main()
