"""G2: PIT календаря. (1) ≥ 40 дат: календарь из версий с known_from ≤ d (усечённые входы) = полный на d; (2) переворот всех версий с known_from > d t⁺(d) не меняет;
(3) переворот версии с known_from ≤ d внутри (d, t⁺] t⁺ меняет (чувствительность); (4) умолчания ❓: на d < даты день торговый (план), с даты — нет; годы «с 1 января»;
(5) описательно: базы лет, построенные от дней файла проекта (ex post): внутригодовые отмены без фактов (2020-06-24, 2020-07-01; 2022-05-03, 2022-05-10, 2022-06-13) — число дат d, у которых t⁺ зависит от них (только счёт дат, ряды не считаются)."""
import sys

import numpy as np
import pandas as pd

P = "/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/docs/plany/lgbm/proverka/H22M"
sys.path.insert(0, P)
import km_cal as K  # noqa: E402


def trunc_cal(facts, proj, pdts, d):
    f2 = [f for f in facts if f["kf"] <= d]
    p2 = pdts[pdts <= d]
    return K.Cal(K.build_events(f2, proj, p2, only_stop=K.stop_only_days(facts)))


def pick_dates(du):
    du = pd.DatetimeIndex(du)
    out = set()
    for a, b in (("2022-02-01", "2022-03-31"), ("2022-04-01", "2022-04-08"), ("2025-01-02", "2025-03-31")):
        s = du[(du >= a) & (du <= b)]
        out |= set(s[::2]) | set(s[:2]) | set(s[-2:])
    for y in range(2017, 2026):
        s = du[du.year == y]
        out |= set(s[:2]) | set(s[-2:])
    for x in ("2020-10-05", "2020-10-06", "2021-10-06", "2021-10-07", "2023-09-19", "2023-09-20", "2024-10-01", "2024-10-02", "2025-08-08", "2025-08-11", "2025-11-21", "2025-11-24", "2025-12-30"):
        x = pd.Timestamp(x)
        if x in du:
            out.add(x)
    return sorted(out)


def main():
    cal, facts, proj, pdts = K.default_cal(True)
    ev = cal.ev
    import pyarrow.dataset as ds
    t = ds.dataset("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/h22m/H22-11.ENS.K.full.h22.parquet").to_table(columns=["date"], filter=ds.field("date") < K.LIM.to_pydatetime()).to_pandas()
    du = np.sort(pd.to_datetime(t["date"]).unique())
    dates = pick_dates(du)
    print("дат для PIT:", len(dates), "| 2022:", sum(d.year == 2022 for d in dates), "2025:", sum(d.year == 2025 for d in dates))
    bad1 = bad2 = 0
    sens = []
    rows = []
    for d in dates:
        full = K.target_of(d, cal.vis_at(d))
        tr = K.target_of(d, trunc_cal(facts, proj, pdts, d).vis_at(d))
        same1 = (pd.isna(full) and pd.isna(tr)) or full == tr
        bad1 += int(not same1)
        # (2) переворот будущего
        ev2 = [(e[0], e[1], e[2], e[3], (not e[4]) if e[0] > d else e[4]) for e in ev]
        fl = K.target_of(d, K.Cal(ev2).vis_at(d))
        same2 = (pd.isna(full) and pd.isna(fl)) or full == fl
        bad2 += int(not same2)
        # (3) чувствительность: переворот версии с known_from ≤ d внутри (d, t⁺] (последняя видимая версия торгового дня окна)
        s = None
        if not pd.isna(full):
            st = cal.state_at(d)
            inside = sorted(x for x, v in st.items() if v and pd.Timestamp(d) < x <= pd.Timestamp(full))
            if inside:
                x = inside[len(inside) // 2]
                ev3 = [(e[0], e[1], e[2], e[3], (not e[4]) if (e[3] == x and e[0] <= d) else e[4]) for e in ev]
                t3 = K.target_of(d, K.Cal(ev3).vis_at(d))
                s = bool(pd.isna(t3) or t3 != full)
                sens.append(s)
        rows.append(dict(d=str(d.date()), t_plus=str(pd.Timestamp(full).date()) if not pd.isna(full) else "NaT", trunc_equal=same1, future_flip_equal=same2, sensitive=s))
    pd.DataFrame(rows).to_csv(P + "/km_pit.csv", index=False)
    print(f"(1) усечение входов: расхождений {bad1} из {len(dates)}; (2) переворот будущего: расхождений {bad2}; (3) чувствительность: {sum(sens)} из {len(sens)} дат — t⁺ меняется")
    # (4) умолчания
    for x in ("2025-08-09", "2025-08-10", "2025-11-22", "2025-11-23"):
        x = pd.Timestamp(x)
        before = cal.state_at(x - pd.Timedelta(days=1)).get(x)
        on = cal.state_at(x).get(x)
        kf = [str(e[0].date()) + ("/как в панели" if e[1] == 2 else "/факт") for e in ev if e[3] == x]
        print(f"умолчание {x.date()}: торговый на d=x−1: {before}; на d=x: {on}; версии (known_from): {kf}")
    for y in (2019, 2020, 2023):
        base_kf = {e[0] for e in ev if e[3].year == y and e[1] == 0}
        print(f"год {y}: known_from базы {sorted(str(k.date()) for k in base_kf)}; фактов года {sum(f['date'].year == y for f in facts)}")
    for y in (2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025):
        base_kf = {e[0] for e in ev if e[3].year == y and e[1] == 0}
        print(f"  pub({y}) = {min(base_kf).date()}", end="")
    print()
    # окно остановки 2022: известность дат
    for x in ("2022-02-28", "2022-03-05", "2022-03-07", "2022-03-21", "2022-03-24", "2022-03-25"):
        x = pd.Timestamp(x)
        print(f"день {x.date()}: версии (known_from→торговый):", [(str(e[0].date()), int(e[4])) for e in ev if e[3] == x])
    # (5) ex post база: внутригодовые отмены без фактов
    print("(5) базы лет от файла проекта (ex post):")
    pan_dates = [pd.Timestamp(d) for d in du]
    for nm, x, known in (("2020-06-24", "2020-06-24", "2020-06-03"), ("2020-07-01", "2020-07-01", "2020-06-03"), ("2022-05-03", "2022-05-03", "2022-04-19"), ("2022-05-10", "2022-05-10", "2022-04-19"), ("2022-06-13", "2022-06-13", "2022-06-03")):
        x, known = pd.Timestamp(x), pd.Timestamp(known)
        in_proj, st0 = x in proj, [(str(e[0].date()), e[4]) for e in ev if e[3] == x]
        print(f"  {nm}: в файле проекта {in_proj}; версии календаря {st0}; торговым считался бы (по W5, не перепроверено) до {known.date()}")
        aff = []
        for d in pan_dates:
            if d >= known or d.year != x.year:
                continue
            vis = cal.vis_at(d)
            tp = K.target_of(d, vis)
            # t⁺ зависит от x, если x лежит между d и t⁺ в «плановом» календаре (x добавлен как торговый)
            if not pd.isna(tp):
                v2 = np.sort(np.append(vis, np.datetime64(x, "ns")))
                if K.target_of(d, v2) != tp:
                    aff.append(d)
        print(f"    дат d (до {known.date()}), у которых t⁺ в календаре на d изменился бы: {len(aff)}", [str(a.date()) for a in aff[:2]], "…", [str(a.date()) for a in aff[-1:]])


if __name__ == "__main__":
    main()
