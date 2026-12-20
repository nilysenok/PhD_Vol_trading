"""Saved-book verification for a contrast with no affected months."""
from unittest.mock import patch
import sys
import numpy as np
import mixed
from audit70 import net,rubrics,TOL,require,PP,equal,TICKERS,monthly_calendar,calendar_returns


def verify_contrast(name, dates, candidate, base, published):
    masks = rubrics(dates)
    cas, ref = candidate["main"], base["main"]
    difference = net(cas) - net(ref)
    touched = (
        (np.abs(cas["P"] - ref["P"]) > TOL)
        | (np.abs(difference) > TOL)
        | (np.abs(cas["C"] - ref["C"]) > TOL)
    )
    require(touched.sum() == published["changed_cells"], (name, "changed cells"))
    totals = {}
    for situation in sorted(candidate.keys() & base.keys()):
        delta = net(candidate[situation]) - net(base[situation])
        totals[situation] = {}
        for part, mask in masks.items():
            value = float(PP * delta[mask].sum())
            totals[situation][part] = value
            equal(value, published["trading_delta_pp"][situation][part], f"{name}/{situation}/{part}")

    years = dates.astype("datetime64[Y]").astype(str)
    for year in sorted(set(years)):
        expected = PP * difference[years != year].sum()
        equal(expected, published["omit_year_pp"][year], f"{name}/omit {year}")
    for column, ticker in enumerate(TICKERS):
        delta = PP * np.delete(difference, column, axis=1).sum()
        equal(delta, published["omit_ticker_pp"][ticker], f"{name}/omit {ticker}")

    month_data, cover = [], {}
    for part, years in (("h1", 4), ("h2", 3)):
        mask = masks[part]
        amounts, active = monthly_calendar(dates, difference, touched, mask)
        month_data.append((amounts, active))
        names = [ticker for i, ticker in enumerate(TICKERS) if touched[mask, i].any()]
        reported = published["coverage"][part]
        require(active.sum() == reported["months"] and names == reported["tickers"], (name, part))
        if active.any():
            average = float(amounts[active].mean())
            equal(average, reported["pp"], f"{name}/{part} monthly mean")
        else:
            require(reported["pp"] is None and not reported["stocks"] and not names,"empty contrast")
            require(not np.any(touched[mask]) and not any(reported["affected"]),"empty support")
            equal(amounts,np.zeros_like(amounts),"zero contribution")
            average = None
        equal(amounts, reported["series"], f"{name}/{part} monthly series")

        annual = calendar_returns(cas, mask, years) - calendar_returns(ref, mask, years)
        equal(annual, published["metrics_delta"]["main"][part]["ret"], f"{name}/{part} annual")
        exposure = [float(item["P"][mask].sum() / 17) for item in (cas, ref)]
        normalized = PP * min(exposure) * (
            net(cas)[mask].sum() / exposure[0] - net(ref)[mask].sum() / exposure[1]
        )
        expected_exposure = published["equal_exposure"][part]
        equal(exposure, [expected_exposure["candidate"], expected_exposure["control"]],
              f"{name}/{part} exposure")
        equal(normalized, expected_exposure["delta_pp"], f"{name}/{part} equal exposure")
        cover[part] = {"months": int(active.sum()), "stocks": len(names), "average_pp": average,
                       "annual_pp": annual}

    for part, mask in masks.items():
        new = cas["P"][mask] > 0
        old = ref["P"][mask] > 0
        categories = {"added": new & ~old, "removed": ~new & old,
                      "common": new & old, "flat": ~new & ~old}
        for label, places in categories.items():
            expected = published["decomposition"][part][label]
            require(places.sum() == expected["cells"], (name, part, label))
            equal(PP * difference[mask][places].sum(), expected["delta_net_pp"],
                  f"{name}/{part}/{label} decomposition")
        contribution = (
            PP * net(cas)[mask][categories["added"]].sum()
            - PP * net(ref)[mask][categories["removed"]].sum()
        )
        equal(contribution, published["decomposition"][part]["added_less_removed_pp"],
              f"{name}/{part} added minus removed")
    return totals, cover, month_data


if __name__=='__main__':
    base = mixed.assess
    def assess(i,j):
        verdict,files = base(i,j)
        name = f'VERIFY{i}.md'
        files[name] = files[name].replace('mixed.py','gaps_audit.py')
        files[name] += ("\nПри нулевом покрытии к К1 среднее в исходной книге отсутствует. "
                        "Исходная проверка не различала пустое среднее и число. "
                        "По сохранённым выходам отдельно проверены ноль затронутых ячеек, "
                        "пустой список бумаг, нулевой вклад каждого месяца и отсутствие среднего. "
                        "Расчёт кандидатов не повторялся.\n")
        return verdict,files
    with patch.object(mixed.a,'verify_contrast',verify_contrast),patch.object(mixed,'assess',assess):
        mixed.main(int(sys.argv[1]),sys.argv[2])
