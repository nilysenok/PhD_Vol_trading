"""G5: 15 событий против записанного в своде источника (только чтение файлов сверки и таблицы 2017–2021; в сеть не ходим).
Для всех событий слоя: last_cum_date таблицы dohod → первая сессия после неё = моя дата гэпа?"""
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22K")
import h22k_own as K  # noqa: E402

OUT = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22K/"


def main():
    S, D, days, cal, px = K.setup()
    E = pd.read_csv(OUT + "events_used.csv", parse_dates=["record_date", "gap", "announce_pit"])
    dh = pd.read_csv(K.R + "docs/issledovaniya/2026-10-27_dividendy_2017_2021.csv", parse_dates=["record_date", "last_cum_date", "announce_date"])
    dh = dh[dh["record_date"] <= K.DEVEND]
    sv = K.read_sverka()
    G = pd.read_csv(OUT + "gap_vs_price.csv", parse_dates=["record_date"])
    m = E.merge(dh[["ticker", "record_date", "last_cum_date", "announce_date", "dps_rub", "source_url"]], on=["ticker", "record_date"], how="left")
    # 1) правило даты гэпа по last_cum_date таблицы (независимый столбец источника)
    ok = m["last_cum_date"].notna()
    nxt = [pd.Timestamp(cal[np.searchsorted(cal, lc.to_datetime64(), side="right")]) for lc in m.loc[ok, "last_cum_date"]]
    same = (pd.Series(nxt, index=m.index[ok]) == m.loc[ok, "gap"])
    print("событий слоя (всех годных) с last_cum_date в таблице:", int(ok.sum()), "из", len(m), "| первая сессия после last_cum = моя дата гэпа:", int(same.sum()), "| расхождений:", int((~same).sum()))
    print(m.loc[ok][~same][["ticker", "record_date", "last_cum_date", "gap"]].to_string())
    print("announce_date таблицы dohod vs announce_pit свода: совпало", int((m["announce_date"] == m["announce_pit"]).sum()), "| announce_pit позже на", (m["announce_pit"] - m["announce_date"]).dt.days.describe()[["min", "50%", "max"]].to_dict())
    print("dps свода vs dps таблицы dohod: расхождение > 0,1 %:", int(((m["dps"] - m["dps_rub"]).abs() / m["dps"] > 1e-3).sum()))
    # 2) 15 событий: 6 обязательных страт + 9 случайных из исправленных строк
    u = m[m["in_layer"]].reset_index(drop=True)
    forced = []
    forced.append(u[u.ticker == "VTBR"].index[0])
    forced.append(u[~u["record_date"].isin(pd.DatetimeIndex(cal))].index[0])
    forced += list(u[u.verified == "net_istochnika"].index[[0, 7]])
    forced += list(u[u.verified == "rashozhdenie"].sort_values("dps_rel_diff", ascending=False).index[:1])
    forced += list(u[u.tip.fillna("").str.startswith("pervichnoe")].index[:1])
    rng = np.random.default_rng(7)
    rest = [i for i in u.index if i not in forced]
    pick = forced + list(rng.choice(rest, 15 - len(forced), replace=False))
    P = u.loc[pick].merge(G[["ticker", "record_date", "dps_p", "e", "r0", "r-1", "r1"]], on=["ticker", "record_date"], how="left")
    rows = []
    for r in P.itertuples():
        s = sv[(r.ticker, r.record_date.strftime("%Y-%m-%d"))]
        rows.append(dict(ticker=r.ticker, реестр=r.record_date.date(), день_нед=r.record_date.day_name()[:3], гэп=r.gap.date(), last_cum_dohod=None if pd.isna(r.last_cum_date) else r.last_cum_date.date(),
                         dps_свод=r.dps, dps_dohod=r.dps_rub, dps_2=r.dps2, объявл_pit=r.announce_pit.date(), объявл_dohod=None if pd.isna(r.announce_date) else r.announce_date.date(),
                         объявл_2=s.get("announce_date_2") or "", verified=r.verified, тип=r.tip, хосты2=r.hosts, провал_r0=round(r.r0, 4), ожидание_e=round(r.e, 4),
                         прим=(s.get("primechanie") or "")[:150].replace("\n", " ")))
    Tb = pd.DataFrame(rows)
    pd.set_option("display.width", 300)
    pd.set_option("display.max_colwidth", 80)
    print(Tb.drop(columns=["прим"]).to_string())
    Tb.to_csv(OUT + "events15.csv", index=False)
    # 3) все 111: долю по тем, у кого вторая дата объявления найдена
    both = int(sum(1 for r in u.itertuples() if (sv[(r.ticker, r.record_date.strftime("%Y-%m-%d"))].get("announce_date_2") or "")))
    print("событий слоя (111): со второй датой объявления в сверке:", both, "| без второй даты (announce_pit = дата dohod):", len(u) - both)
    print("в слое по verified:", u["verified"].value_counts().to_dict())


if __name__ == "__main__":
    main()
