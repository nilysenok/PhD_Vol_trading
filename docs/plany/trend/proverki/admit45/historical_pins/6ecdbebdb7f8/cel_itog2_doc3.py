"""Т-005/Т-006, Л33: `CEL_ITOG2.md`, раздел 2 (д–ж): устойчивость, роль дивидендного правила, DSR; раздел 3: чего не хватает до цели и испробованные элементы списка владельца Т-005."""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cel_itog2_calc as C2  # noqa: E402
import cel_metr as M  # noqa: E402
from cel_itog2_doc import KRUG, MAIN, OPEN_BEFORE_PLANKA, P25, n, pc, table  # noqa: E402
from cel_itog2_doc2 import cell  # noqa: E402


def base_vals(ctx):
    """{S3|S4: {sharpe, mera_k}} основного периода лучшей пары (vorota_k)."""
    k = ctx["kmap"][str(ctx["num"])][MAIN]
    return {s: {"sharpe": float(k[f"{s}_sharpe"]), "mera": float(k[f"{s}_mera_k"])} for s in C2.STRATS}


def pair_of(ctx, strat, sharpe, mera):
    """(мера пары, планка) при замене стратегии `strat` вариантом (Шарп, мера); вторая стратегия — как у лучшей пары."""
    b = base_vals(ctx)
    other = "S4" if strat == "S3" else "S3"
    mp = max(mera, b[other]["mera"])
    sh = {strat: sharpe, other: b[other]["sharpe"]}
    return mp, M.planka(mp, sh["S3"], sh["S4"])


def var_row(ctx, strat, label, cp):
    c, nx = cp[MAIN]["c"], cp[MAIN]["n"]
    mp, pl = pair_of(ctx, strat, c["sharpe"], c["mera_k"])
    return [strat, label, n(c["sharpe"], 3), n(c["ret_k"], 2), n(c["dd"], 1), n(c["wr_t"], 1), pc(c["mera_k"]), pc(mp), OPEN_BEFORE_PLANKA[pl], n(nx["sharpe"], 3)]


HEAD = ["стр.", "вариант", "Шарп", "доходность, %/год", "просадка, %", "дней+, %", "мера стр., %", "мера пары, %", "планка", "Шарп (next)"]


def rng(vals, d=3):
    vals = [v for v in vals if v is not None]
    return f"{n(min(vals), d)} … {n(max(vals), d)}"


def sec2e_stab(ctx):
    gc, b = ctx["gc"], base_vals(ctx)
    k = ctx["kmap"][str(ctx["num"])][MAIN]
    out = ["### 2д. Устойчивость", "",
           "Просмотры на барах ворот (только эта пара и её сдвиги; каждый — строка `cel/ustoj_prosmotry.csv` с меткой «Л33:»; в открытия не входят): «без каждой бумаги», сдвиг параметров на шаг. "
           f"Всего просмотров на барах ворот: {ctx['n_views']} (воспроизведение пары, вариант без выхода, «без бумаги» 34, сдвиги {len(gc['shifts'])}, `dv` при отсутствии открытия). "
           "Остальное (бутстрап, окно, следующий бар, комиссия) — по сохранённым рядам открытия. Мера пары у варианта одной стратегии — вместе со второй стратегией лучшей пары без изменений. "
           f"Лучшая пара: S3 Шарп {n(b['S3']['sharpe'], 3)}, мера {pc(b['S3']['mera'])} %; S4 Шарп {n(b['S4']['sharpe'], 3)}, мера {pc(b['S4']['mera'])} %; мера пары {pc(k['mera_pair_k'])} %.", "",
           "**Без каждой бумаги** (бумага исключена из отбора — отбор из 16 — и из портфеля):", ""]
    for s in C2.STRATS:
        rows = [var_row(ctx, s, t, cp) for t, cp in gc["without"][s].items()]
        out += table(HEAD, rows) + [""]
    w = gc["without"]
    rg = lambda s, key, f: rng([f(cp[MAIN]["c"][key]) for cp in w[s].values()], 3)  # noqa: E731
    pairm = lambda s: [pair_of(ctx, s, cp[MAIN]["c"]["sharpe"], cp[MAIN]["c"]["mera_k"])[0] for cp in w[s].values()]
    out += [f"Диапазоны: Шарп S3 {rg('S3', 'sharpe', float)}, S4 {rg('S4', 'sharpe', float)}; мера пары при исключении бумаги S3-варианта — {rng([100 * x for x in pairm('S3')], 1)} %, "
            f"S4-варианта — {rng([100 * x for x in pairm('S4')], 1)} %.", "", "**Сдвиг параметров на шаг:**", ""]
    out += table(HEAD, [var_row(ctx, x["strat"], f"{x['param']} {x['from']} → {x['to']}", x["cp"]) for x in gc["shifts"]]) + [""]
    sh = {s: [x["cp"][MAIN]["c"]["sharpe"] for x in gc["shifts"] if x["strat"] == s] for s in C2.STRATS}
    spm = [pair_of(ctx, x["strat"], x["cp"][MAIN]["c"]["sharpe"], x["cp"][MAIN]["c"]["mera_k"])[0] for x in gc["shifts"]]
    out += [f"Диапазоны: Шарп S3 {rng(sh['S3'])}, S4 {rng(sh['S4'])}; мера пары {rng([100 * x for x in spm], 1)} %.", ""]
    keep = lambda items: sum(pair_of(ctx, s, cp[MAIN]["c"]["sharpe"], cp[MAIN]["c"]["mera_k"])[1] >= 1 for s, cp in items)  # noqa: E731
    wo = {s: keep((s, cp) for cp in w[s].values()) for s in C2.STRATS}
    shk = keep((x["strat"], x["cp"]) for x in gc["shifts"])
    bad = [f"{x['strat']} {x['param']} {x['from']} → {x['to']}" for x in gc["shifts"] if pair_of(ctx, x["strat"], x["cp"][MAIN]["c"]["sharpe"], x["cp"][MAIN]["c"]["mera_k"])[1] < 1]
    out += [f"Планка 1 (мера пары ≤ 50 %, Шарп обеих > 0) сохраняется: без бумаги — у {wo['S3']} из 17 вариантов S3 и {wo['S4']} из 17 вариантов S4; при сдвиге на шаг — у {shk} из {len(gc['shifts'])}; "
            f"теряется при: {'; '.join(bad) or '—'}.", ""]
    return out


def sec2e_boot(ctx):
    bt, nw, cp, c2 = ctx["boot"], ctx["nowin"], ctx["cp"], ctx["comm2"]
    iv = lambda x, d=3, f=1: f"{n(x['point'] * f, d)} [{n(x['lo_hi'][0] * f, d)}; {n(x['lo_hi'][1] * f, d)}]"  # noqa: E731
    out = [f"**Бутстрап по дням** (блочный, блок {bt['block']} сессий, {bt['repeats']} повторов, seed {bt['seed']}; одни и те же дни у S3 и S4; 90 %-й интервал — 5-й и 95-й процентили; точка — по ряду без перемешивания):", ""]
    out += table(["показатель", "точка [5 %; 95 %]", "повторов выше нуля / с мерой ≤ 50 %"],
                 [["Шарп S3", iv(bt["S3"]["sharpe"]), f"{pc(bt['S3']['share_above_zero'])} %"], ["Шарп S4", iv(bt["S4"]["sharpe"]), f"{pc(bt['S4']['share_above_zero'])} %"],
                  ["мера пары, %", iv(bt["mera_pair"], 1, 100), f"{pc(bt['mera_pair']['share_le_50'])} %"], ["мера S3, %", iv(bt["S3"]["mera"], 1, 100), ""], ["мера S4, %", iv(bt["S4"]["mera"], 1, 100), ""]]) + [""]
    k = ctx["kmap"][str(ctx["num"])][MAIN]
    out += ["**Без окна 21.02–15.04.2022** (после остановки торгов; удалены {} сессий; доходность — на пропорционально сокращённом числе лет):".format(nw["removed"]), ""]
    out += table(["", "Шарп S3", "Шарп S4", "доходность S3, %/год", "доходность S4, %/год", "мера пары, %"],
                 [["с окном", cell(k, "S3", "sharpe", 3), cell(k, "S4", "sharpe", 3), cell(k, "S3", "ret_k", 2), cell(k, "S4", "ret_k", 2), pc(k["mera_pair_k"])],
                  ["без окна", n(nw["S3"]["sharpe"], 3), n(nw["S4"]["sharpe"], 3), n(nw["S3"]["ret"], 2), n(nw["S4"]["ret"], 2), pc(nw["pair"])]]) + [""]
    pm = lambda a, b: max(a, b)  # noqa: E731
    rows = []
    for lab, x in (("по закрытию бара сигнала (основное), комиссия 0,05 %", {s: cp[s][MAIN]["c"] for s in C2.STRATS}), ("по открытию следующего бара, комиссия 0,05 %", {s: cp[s][MAIN]["n"] for s in C2.STRATS}),
                   ("по закрытию, комиссия 0,10 % за сторону", {s: c2[s][MAIN]["c"] for s in C2.STRATS}), ("по открытию следующего бара, комиссия 0,10 %", {s: c2[s][MAIN]["n"] for s in C2.STRATS})):
        mp = pm(x["S3"]["mera_k"], x["S4"]["mera_k"])
        rows.append([lab, n(x["S3"]["sharpe"], 3), n(x["S4"]["sharpe"], 3), n(x["S3"]["ret_k"], 2), n(x["S4"]["ret_k"], 2), pc(x["S3"]["mera_k"]), pc(x["S4"]["mera_k"]), pc(mp),
                     OPEN_BEFORE_PLANKA[M.planka(mp, x["S3"]["sharpe"], x["S4"]["sharpe"])]])
    out += ["**Исполнение и комиссия** (основной период):", ""] + table(["вариант", "Шарп S3", "Шарп S4", "дох. S3, %", "дох. S4, %", "мера S3, %", "мера S4, %", "мера пары, %", "планка"], rows) + [""]
    dv = ctx["dv"]
    rows = [[lab, *(n(dv[s][key]["sharpe"], 3) for s in C2.STRATS), *(n(dv[s][key]["ret_k"], 2) for s in C2.STRATS), *(pc(dv[s][key]["mera_k"]) for s in C2.STRATS),
            pc(max(dv[s][key]["mera_k"] for s in C2.STRATS))] for lab, key in (("основной период", MAIN), ("2022–2025", P25))]
    out += ["**Вариант «дивиденд получен» (`dv`)** той же пары (вместо выхода перед отсечкой позиция держится через отсечку, дивиденд после налога 13 % зачисляется; сигнал и отбор — на сырых ценах); "
            f"S3: {dv['S3']['src']}; S4: {dv['S4']['src']}:", ""]
    out += table(["период", "Шарп S3", "Шарп S4", "дох. S3, %", "дох. S4, %", "мера S3, %", "мера S4, %", "мера пары, %"], rows) + [""]
    return out


def sec2e(ctx):
    return sec2e_stab(ctx) + sec2e_boot(ctx)


def sec2f(ctx):
    gc, bd, k, ev = ctx["gc"], ctx["bdmap"][str(ctx["num"])], ctx["kmap"][str(ctx["num"])], ctx["gc"]["events"]
    out = ["### 2е. Роль дивидендного правила", "",
           "Отсечки окна (03.01.2022 … 03.02.2026) по своду выплат (бумаги из 17; день отсечки в ряду бумаги); «на позицию» — состояние стратегии с отбором на закрытии последнего дня с дивидендом ненулевое, и выход его закрыл; "
           "«падение цены» — Σ (вес позиции / 17 × дивиденд / закрытие накануне) по таким отсечкам: оценка того, что позиция потеряла бы на цене в день отсечки (налог на этот эффект не действует; получить дивиденд позиция не могла бы — "
           "при выходе его нет).", ""]
    out += table(["стратегия", "отсечек в окне", "пришлось на позицию (пропущено выходом)", "падение цены, п.п. за период", "п.п. в год", "средняя доходность выплаты на такую позицию, %"],
                 [[s, ev[s]["events"], ev[s]["held"], n(ev[s]["avoid_pp"], 2), n(ev[s]["avoid_pp_year"], 2), n(ev[s]["yield_held"], 2)] for s in C2.STRATS]) + [""]
    rows = []
    for key, lab in ((MAIN, "22-26"), (P25, "22-25")):
        for s in C2.STRATS:
            a, bb, base = ctx["cp"][s][key]["c"], gc["B"][s][key]["c"], bd[key]
            d_sh, d_ret = a["sharpe"] - float(base[f"{s}_sharpe"]), a["ret_k"] - float(base[f"{s}_ret_k"])
            ex_sh, ex_ret = a["sharpe"] - bb["sharpe"], a["ret_k"] - bb["ret_k"]
            rows.append([lab, s, n(float(base[f"{s}_sharpe"]), 3), n(bb["sharpe"], 3), n(a["sharpe"], 3), n(d_sh, 3), n(ex_sh, 3), pc(ex_sh / d_sh if abs(d_sh) > 1e-12 else None, 0),
                         n(float(base[f"{s}_ret_k"]), 2), n(bb["ret_k"], 2), n(a["ret_k"], 2), n(d_ret, 2), n(ex_ret, 2), pc(ex_ret / d_ret if abs(d_ret) > 1e-12 else None, 0)])
    out += ["Разложение прибавки точки `exd` к точке без дивидендов (основа на сырых ценах без дивидендов — `vorota_bd.csv`). Промежуточная точка «без выхода» — тот же скорректированный сигнал и отбор, позиция через отсечку "
            "держится, дивиденд не зачисляется (просмотр на барах ворот): основа → без выхода — вклад скорректированного ряда (сигнал и отбор); без выхода → `exd` — вклад выхода перед отсечкой (уход от падения цены "
            "в день отсечки за вычетом комиссии двух лишних сделок и пропущенного возврата).", ""]
    out += table(["период", "стр.", "Шарп: основа", "без выхода", "exd", "прибавка", "из неё выход", "доля выхода, %", "дох.: основа", "без выхода", "exd", "прибавка", "из неё выход", "доля выхода, %"], rows) + [""]
    chk = []
    for s in C2.STRATS:
        a, bb = ctx["cp"][s][MAIN]["c"], gc["B"][s][MAIN]["c"]
        chk.append(f"{s}: оценка падения цены {n(ev[s]['avoid_pp_year'], 2)} п.п. в год, измеренный вклад выхода в доходность {n(a['ret_k'] - bb['ret_k'], 2)} п.п. в год")
    out += ["Сверка арифметики: " + "; ".join(chk) + " (измеренный вклад — после комиссии двух лишних сделок и с учётом пропущенных возвратов; два числа одного порядка, не равны).", ""]
    m = gc["sel_months"]
    out += ["**Оговорка проверяющего П19.** Под `exd` отбор и сигнал считаются по скорректированным ценам и отличаются от отбора основы на сырых ценах: в основном периоде состав отбора отличается в "
            f"{m['S3']['differ']} из {m['S3']['months']} месяцев (S3 и S4 — одинаково: {m['S4']['differ']} из {m['S4']['months']}). Поэтому разность «`exd` минус основа» смешивает сигнал, отбор и выход; выход — только вторая "
            "ступень разложения. Доля выхода в прибавке — оценка при данной последовательности ступеней (при обратной она была бы иной).", ""]
    return out


def sec2g(ctx):
    out = ["### 2ж. Поправка на число проб (DSR)", "",
           "DSR (`chest_k2.dsr`, Bailey, López de Prado 2014): шкала одного дня; ряд — портфель лучшей пары за основной период; g3, g4 — асимметрия и эксцесс (не избыточный) дневного избыточного ряда; "
           "дисперсия Шарпов проб (ddof = 1) — по Шарпам открытых точек: «все открытия» (повтор точки в нескольких открытиях считается каждый раз) и «разные точки»; N — число проб в поправке: "
           f"открытия ({ctx['n_open']}) и попытки + открытия ({ctx['attempts'] + ctx['n_open']}).", ""]
    out += table(["стр.", "разброс по", "проб в разбросе", "N", "Шарп", "T", "g3", "g4", "дисперсия", "SR0", "DSR"],
                 [[x["strat"], x["kind"], x["trials"], x["N"], n(x.get("sharpe"), 3), x.get("T", "—"), n(x.get("skew"), 2), n(x.get("kurt"), 2), n(x.get("var"), 4), n(x.get("sr0"), 3), n(x["dsr"], 4)]
                  for x in ctx["dsr"]]) + [""]
    c4, k4 = ctx["corr"]["S4"], ctx["corr"]["S3"]
    out += [f"**Вероятностная оговорка.** Корреляция открытых точек высокая: медиана попарных корреляций дневных доходностей портфеля по разным открытым точкам S4 — {n(c4[0], 2)} ({c4[1]} точек), S3 — {n(k4[0], 2)} ({k4[1]} точек); "
            "независимых проб существенно меньше N, а попытки на разработке и в Т-003 были сильно связаны (одни и те же основы). N = 47 и N = 1408 — две границы; ни одна не является точной оценкой числа независимых проб. "
            "Лучший вариант выбран по тем же воротам, поэтому DSR — тоже потолок.", ""]
    return out


ELEMENTS = [
    ("внутридневные правила без переноса позиции через ночь", lambda a, b, f: "CD" in f),
    ("вход только на событии: пробой после сжатия диапазона", lambda a, b, f: "BD" in f),
    ("вход только на событии: бумага вошла в отбор (под отбором)", lambda a, b, f: "BE" in f),
    ("вход только на событии: дивидендная отсечка (выход перед отсечкой `exd`)", lambda a, b, f: a.endswith("+exd") or b.endswith("+exd")),
    ("учёт дивидендов в доходности (`dv`) и в сигнале (`dvs`)", lambda a, b, f: any(x.endswith(("+dv", "+dvs")) for x in (a, b))),
    ("иные базы S4 (другой расчёт ATR, полосы по медиане)", lambda a, b, f: "BC" in f or "atr" in b),
    ("сигнал на часовых и четырёхчасовых барах", lambda a, b, f: "-H1-" in a and ("-H4-" in b or "-H1-" in b)),
    ("только длинные позиции", lambda a, b, f: "-L-" in a and "-L-" in b),
    ("отбор N бумаг с самым сильным трендом, N от 3 до 8", lambda a, b, f: bool(re.search(r"top([3-8])", a)) and bool(re.search(r"top([3-8])", b))),
    ("сочетание S3 и S4 как подтверждение друг друга", lambda a, b, f: "cfyx" in a or "cf50x" in b)]


def elements_table(rows, kmap, ri):
    out = []
    for label, pred in ELEMENTS:
        hit = [r for r in rows if pred(r["s3"], r["s4"], {ri.loc[r["s3"], "fam"] if r["s3"] in ri.index else "", ri.loc[r["s4"], "fam"] if r["s4"] in ri.index else ""})]
        if not hit:
            out.append([label, "—", 0, "не испробован"])
            continue
        best = min(hit, key=lambda r: (round(float(kmap[r["num"]][MAIN]["mera_pair_k"]), 9), int(r["num"])))
        k = kmap[best["num"]][MAIN]
        out.append([label, ", ".join(str(x) for x in sorted({KRUG[int(r["num"])] for r in hit})), len(hit),
                    f"№{best['num']}: мера {pc(k['mera_pair_k'])} %, Шарп S3 {n(k['S3_sharpe'], 3)} / S4 {n(k['S4_sharpe'], 3)}, планка {OPEN_BEFORE_PLANKA[int(float(k['planka_k']))]}"])
    out.append(["вход на выходе отчётности", "—", 0, "не испробован: нет данных — собрано 208 дат из 748, по девяти бумагам из 17 дат нет (ZHURNAL, И1)"])
    return out


def cmp3(x, printed):
    """«ниже» / «выше» / «равно» — число сделок по единичной позиции против напечатанного (по значениям, как они напечатаны с одним знаком)."""
    a, b = round(x, 1), round(printed, 1)
    return "ниже" if a < b else ("выше" if a > b else "равно")


def sec3(ctx):
    k, e = ctx["kmap"][str(ctx["num"])], ctx["epy"]
    a, b = k[MAIN], k[P25]
    lab = {"sharpe": "Шарп", "ret_k": "доходность", "dd": "просадка", "wr_t": "доля прибыльных дней"}
    miss = {s: [lab[x] + f" ({pc(a[f'{s}_lag_{x}'])} %)" for x in lab if float(a[f"{s}_lag_{x}"]) > 0] for s in C2.STRATS}
    need = 0.92 * (1 - 0.20)
    out = ["## 3. Чего не хватает до цели", "",
           f"Меру пары {pc(a['mera_pair_k'])} % (22-26) задаёт S4: Шарп {n(a['S4_sharpe'], 3)} при цели 0,92 (отставание {pc(a['S4_lag_sharpe'])} %) и доля прибыльных дней {n(a['S4_wr_t'], 1)} % при 52,2 % "
           f"(отставание {pc(a['S4_lag_wr_t'])} %). Не достигнуто по S3: {', '.join(miss['S3']) or 'ничего'}; по S4: {', '.join(miss['S4']) or 'ничего'}. "
           f"Экспозиция (S3 {n(a['S3_expo'], 1)} %, S4 {n(a['S4_expo'], 1)} % при напечатанных 50,7 и 31,6 %) и сделок в год — справочные показатели цели: экспозиция у варианта выше напечатанной; "
           f"показатель карточки «сделок/год» (входы с весом позиции 17/3: S3 {n(a['S3_tpy_k'], 1)}, S4 {n(a['S4_tpy_k'], 1)}) с напечатанными 4,0 и 2,8 не сопоставим, а число сделок на бумагу в год по единичной позиции "
           f"(S3 {n(e['S3'][MAIN], 1)}, S4 {n(e['S4'][MAIN], 1)}; за 2022–2025 — {n(e['S3'][P25], 1)} и {n(e['S4'][P25], 1)}) {cmp3(e['S3'][MAIN], 4.0)} напечатанных для S3 (4,0) и {cmp3(e['S4'][MAIN], 2.8)} для S4 (2,8). Для ступени «мера ≤ 20 %» (планка 2) S4 нужен Шарп не ниже {n(need, 2)} (отставание ≤ 20 % от 0,92) — на {n(need - float(a['S4_sharpe']), 2)} выше нынешнего (при прочих отставаниях не больше 20 %).", ""]
    out += table(["отставание, %", "S3 22-26", "S3 22-25", "S4 22-26", "S4 22-25"], [[lab, cell(a, "S3", key, 1), cell(b, "S3", key, 1), cell(a, "S4", key, 1), cell(b, "S4", key, 1)]
                                                                                  for lab, key in (("Шарп", "lag_sharpe"), ("доходность", "lag_ret_k"), ("просадка", "lag_dd"), ("доля прибыльных дней", "lag_wr_t"), ("мера", "mera_k"))])
    out += ["", "### Элементы списка владельца Т-005: что испробовано", "",
            "Для каждого элемента — круги, в которых открывались пары с таким элементом, число открытий и лучшее из них по мере основного периода (результат на воротах; семейства — по реестру; "
            "точки с элементом ищутся по имени и семейству, поэтому одна пара может попасть в несколько строк).", ""]
    out += table(["элемент", "круги", "открытий", "лучшее открытие: результат на воротах"], elements_table(ctx["rows"], ctx["kmap"], ctx["reestr"].set_index("name", drop=False))) + [""]
    return out
