"""Т-008, Л39: разделы `CEL_ITOG3.md` — годы с экспозицией, «тот же вариант на разработке», справочная строка DSR. Чистые функции от контекста; файлов не читают, к барам не ходят.
Все таблицы — в блоках ``` не шире 60 знаков."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_itog3_dev as DV  # noqa: E402
import cel_kal as K  # noqa: E402
import cel_svodk as SVODK  # noqa: E402

PCT = SVODK.PCT
ROWS = [r for r in SVODK.ROWS if r[1] != "sharpe_kal"]


def num(x, f):
    return "-" if x is None or x != x else format(x, f)


def year_lines(years, expo, label_w=12):
    """Шарп, доходность (сумма дневных доходностей периода, %) и экспозиция (%, определение карточки, по сессиям периода) по периодам `years` (`cel_itog_lib.period_rows`); `expo` — {S3|S4: список}.
    Шарп короткого периода (меньше 30 сессий) не печатается («-»)."""
    out = [f"{'':<{label_w}}{'S3':^22}  {'S4':^22}", f"{'период':<{label_w}}" + f"{'Шарп':>7}{'дох %':>8}{'эксп %':>7}  " * 2]
    for i, r3 in enumerate(years["S3"]):
        cells = []
        for s in K.STRATS:
            r = years[s][i]
            assert r["period"] == r3["period"]
            cells.append(f"{num(r['sharpe_c'], '.3f'):>7}{num(r['sum_c'], '.2f'):>8}{num(expo[s][i], '.1f'):>7}")
        out.append(f"{r3['period']:<{label_w}}" + "  ".join(cells))
    return out


def dev_table(dev, gate):
    """Шесть показателей, отставания и мера двух стратегий: разработка (строка реестра точки) рядом с воротами (основной период); `gate` — `cel_itog3_calc.from_k`. Строки ≤ 60 знаков."""
    out = [f"{'':<10}" + "".join(f"{h:>10}" for h in ("S3 разр", "S3 ворота", "S4 разр", "S4 ворота"))]
    for label, key, f in ROWS:
        cells = []
        for s in K.STRATS:
            for x in (dev[s]["vals"][key], gate[s][key]):
                cells.append(f"{num(None if x is None else x * (100 if key in PCT else 1), f):>10}")
        out.append(f"{label:<10}" + "".join(cells))
    return out


def ratio_lines(dev, gate):
    """Строка на стратегию «ворота / разработка» по Шарпу, доходности и экспозиции (основной период ворот к разработке 2015–2021 по строке реестра)."""
    out = []
    for s in K.STRATS:
        d, g = dev[s]["vals"], gate[s]
        r = [DV.ratio(g[k], d[k]) for k in ("sharpe", "ret_k", "expo")]
        out.append(f"{s} ворота/разр: Ш {num(r[0], '.2f')} дох {num(r[1], '.2f')} эксп {num(r[2], '.2f')}")
    return out


def sec_dev(ctx, gate):
    """Раздел «Тот же вариант на разработке (2015–2021)» для выбранной пары: показатели из строки реестра точки, отставания, мера, планка; по годам — из сохранённых рядов разработки."""
    dev = ctx["dev"]
    out = ["## 6. Тот же вариант на разработке (2015–2021)", "",
           "Разработка — потолок: параметры основы выбирались по ней. Показатели — строка `cel/reestr.csv` этой точки (`sharpe`, `ret_k`, `expo`, `tpy_k`, `dd`, `wr_t`); отставания — прежние формулы "
           "(доходность — `ret_k`), мера — `mera_k` строки; планка — `cel_metr.planka` по мере пары и Шарпам разработки (справочно).", ""]
    notes = [f"{s}: {dev[s]['note']} (`{dev[s]['name']}`)" for s in K.STRATS if dev[s]["note"]]
    if notes:
        out += ["Пометка: " + "; ".join(notes) + ".", ""]
    if dev["mera_pair"] is None:
        miss = ", ".join(s for s in K.STRATS if dev[s]["vals"] is None)
        return out + [f"Строки реестра нет у точки: {miss} — раздел не построен.", ""]
    out += ["```", f"мера пары разр: {100 * dev['mera_pair']:.1f} % планка {dev['planka']}", *dev_table(dev, gate), *ratio_lines(dev, gate), "```", ""]
    if all(dev[s]["years"] is not None for s in K.STRATS):
        yrs = {s: dev[s]["years"] for s in K.STRATS}
        out += ["Шарп, доходность (сумма дневных доходностей года, %) и экспозиция по годам разработки (сохранённые ряды `cel/<имя>/daily.parquet`):", "",
                "```", *year_lines(yrs, {s: dev[s]["expo"] for s in K.STRATS}), "```", ""]
    else:
        out += ["Ряды разработки не сохранены (в `cel/<имя>/daily.parquet` точки нет) — по годам не печатается, из баров не пересчитывается.", ""]
    return out


def dsr_both(dsr, ref):
    """Основная таблица DSR (замечание П26): оба счёта дисперсии Шарпов проб рядом — `о` по строкам открытий (повтор точки считается каждый раз), `т` по разным точкам; N — открытия и попытки + открытия.
    Шарп пары, T, g3, g4 от счёта дисперсии не зависят — отдельной строкой на стратегию. Строки ≤ 60 знаков."""
    out, seen = [], set()
    for (s, n, d), (s2, n2, r) in zip(dsr, ref):
        assert (s, n) == (s2, n2)
        if d and s not in seen:
            seen.add(s)
            out.append(f"{s}: Шарп {d['sharpe']:.3f} T {d['T']} g3 {d['skew']:.2f} g4 {d['kurt']:.2f}")
    out.append("стр      N  дисп.о SR0.о  DSR.о  дисп.т SR0.т  DSR.т")
    for (s, n, d), (_, _, r) in zip(dsr, ref):
        cell = lambda x: f"{x['var']:.4f} {x['sr0']:.3f} {x['dsr']:.4f}" if x else "не определён"  # noqa: E731
        out.append(f"{s:>3} {n:>6}  {cell(d)}  {cell(r)}")
    return [part for line in out for part in SVODK.SV.dsr_wrap(line)]


def dsr_ref(ctx):
    """Справочная строка DSR: дисперсия Шарпов проб по РАЗНЫМ точкам (закреплённая S3 — один раз); прежний счёт по строкам открытий не меняется (замечание П22)."""
    rows = ctx["rows"]
    n3, n4 = (len(DV.distinct_trials(rows, s)) for s in K.STRATS)
    return [f"Справочно (замечание П22): дисперсия Шарпов проб — по разным точкам (S3 — {n3} из {len(rows)} строк открытий, S4 — {n4}); прежний счёт выше — по строкам открытий, его числа не менялись:", "",
            "```", *SVODK.dsr_lines(ctx["dsr_ref"]), "```", ""]


if __name__ == "__main__":
    assert num(None, ".1f") == "-" and num(float("nan"), ".1f") == "-" and num(1.234, ".1f") == "1.2"
    print("OK")
