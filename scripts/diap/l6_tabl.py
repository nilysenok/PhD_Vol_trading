"""L6: сборка таблиц отчёта по S5/S6 подхода A (svod, opredeleniya, po_tikeram, fig41); параметры — l6_param."""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l6_param as P  # noqa: E402
import l6_prichiny as Pr  # noqa: E402
import l6_raschet as R  # noqa: E402
import l6_vhod as I  # noqa: E402
from a_obshchee import napechatano  # noqa: E402

Y = R.Y
POKAZATELI = ("sharpe", "ann_ret_pct", "exposure", "trades_yr", "max_dd_pct", "win_rate")
_NAP = napechatano()  # напечатанное — только из docs/plany/diap/napechatano_A.csv (a_obshchee.napechatano)
PRINT = {st: {k: _NAP[(st, k)][0] for k in POKAZATELI} for st in ("S5", "S6")}
PRINT_CORR = _NAP[("S5-S6", "korrelyaciya")][0]
DEC = {**{k: _NAP[("S5", k)][1] for k in POKAZATELI}, "korrelyaciya": _NAP[("S5-S6", "korrelyaciya")][1]}
MALO_DNEJ = 10  # бумага с меньшим числом дней в позиции: Шарп бумаги не показателен (sqrt(252/N) при любом доходе)
POMETKA_MALO = f"меньше {MALO_DNEJ} дней в позиции: Шарп бумаги не показателен"
NAME = {"sharpe": "sharpe_skhema_pechati", "ann_ret_pct": "dohodnost_pct", "exposure": "ekspoziciya_pct", "trades_yr": "sdelok_v_god",
        "max_dd_pct": "prosadka_pct", "win_rate": "dolya_pribylnyh_dnej_pct"}
OPR = {"sharpe": "mean(excess)·√252/std(total, ddof=1), портфель схемы печати stage5b (пропуск = 0, делитель 17; perstrat_results.csv): "
                 "S5 W2_InvVol, S6 W1_EW; ставка в excess и fdr (stage5_msp.py:268)",
       "ann_ret_pct": "среднее по 17 бумагам: Σ чистой доходности бумаги/(n_дней/252)·100 (stage5_msp.py:150-152)",
       "exposure": "среднее по 17 бумагам: mean|позиция|·100 (stage5_msp.py:134)",
       "trades_yr": "среднее по 17 бумагам: входы из нуля/(n_дней/252); бумаги без входов — нули (stage5_msp.py:137-138)",
       "max_dd_pct": "минус среднее по 17 бумагам: max(пик − cumsum) чистой доходности бумаги, % (stage5_msp.py:141-144)",
       "win_rate": "среднее по 17 бумагам: доля дней с позицией и чистой доходностью > 0 (stage5_msp.py:147-148); бумаги без позиций — нули",
       "korrelyaciya": "corr дневных торговых доходностей портфелей S5 и S6, равные веса W1_EW (пропуск = 0, делитель 17), без ставки"}
IST = {"P1": "wf_positions_A.parquet (S5, S6), цены/ставка сохранённые; формулы stage5_msp.py → per_ticker_stats.csv",
       "P2": "pozicii_S5S6_daily.parquet (approach A, 2022–2026); ставка: сохранённая до 30.12.2025, далее по датам вступления"}


def _prichina(v, dec, v5, rnd):
    """Период 1 и совпавшие при округлении: что именно не сошлось (для периода 2 — плюс вклад из данных, l6_prichiny)."""
    if v5 and rnd:
        return ""
    if rnd and not v5:
        return f"{v:.3f} → {round(v, dec)} при округлении до {dec} зн.: вне ±5 % от несокруглённого, но печать совпадает при округлении"
    return "не совпадает и при округлении"


def _ryadom(torg, x):
    """Рядом с Шарпом схемы печати: торговый (без ставки), при равных весах (W1_EW) и определение stage5 (msp_results.csv)."""
    s = f"торговый Шарп без ставки (та же схема): {torg:.6f}"
    if "sharpe_ravnye" in x:
        s += f"; Шарп при равных весах (W1_EW, делитель 17): {x['sharpe_ravnye']:.6f}"
    return s + (f"; среднее по бумагам с данными (stage5, msp_results.csv): {x['sharpe_srednee']:.6f}" if "sharpe_srednee" in x else "")


def _stroka_svoda(per, st, k, pr, v, dec, kont, x_ryadom=""):
    """Одна строка l6_svod: напечатанное, допуск ±5 %, воспроизведённое, отклонение, причина. kont — контекст периода 2."""
    dev = (v - pr) / abs(pr) * 100
    v5, rnd = abs(dev) <= 5.0, abs(round(v, dec) - pr) < 1e-9
    prichina = _prichina(v, dec, v5, rnd)
    if per == "P2" and kont and not rnd:
        prichina += "; " + (Pr.prichina_korr(v, kont) if k == "korrelyaciya" else Pr.prichina_p2(st, k, kont))
    return {"period": per, "strategiya": st, "pokazatel": NAME.get(k, k), "napechatano": pr, "dopusk_min": min(pr * 0.95, pr * 1.05),
            "dopusk_max": max(pr * 0.95, pr * 1.05), "vosproizvedeno": v, "otklonenie_pct": dev, "v_predelah_5pct": "да" if v5 else "нет",
            "sovpadaet_pri_okruglenii": "да" if rnd else "нет", "opredelenie": OPR[k], "istochnik": IST[per],
            "prichina": prichina, "ryadom": x_ryadom}


def svod(res, per, kont=None):
    """12 строк: 6 показателей × S5, S6 (+ корреляция — korr_row). res[st] = (pokazateli, tbl, port); kont — l6_prichiny.kontekst."""
    rows = []
    for st in ("S5", "S6"):
        x, tbl, port = res[st]
        torg = Y.metrics(port)["sharpe_trading"]
        rows += [_stroka_svoda(per, st, k, pr, float(x[k]), DEC[k], kont, _ryadom(torg, x) if k == "sharpe" else "")
                 for k, pr in PRINT[st].items()]
    return rows


def korr_row(per, d5, d6, rf, kont=None):
    c = R.korrelyaciya(d5, d6, rf)
    return _stroka_svoda(per, "S5-S6", "korrelyaciya", PRINT_CORR, c["portfolio_return"], DEC["korrelyaciya"], kont,
                         f"с учётом ставки (portfolio_total): {c['portfolio_total']:.6f}")


def _per_ticker(tbl, key, divisor, agg, n_dates):
    """Значение показателя «сделок в год» при определении (событие, делитель, усреднение)."""
    yrs = 4.0 if divisor == "4_kalendarnyh_goda" else None
    cnt = tbl[key].astype(float)
    if agg == "portfel_celikom":
        return float(cnt.sum() / (yrs or n_dates / Y.BPY))
    per = cnt / (yrs or tbl["n_days"] / Y.BPY)
    return float(per.mean() if agg == "srednee_po_17" else per[tbl["dney_v_pozicii"] > 0].mean())


def _win(tbl, base, agg):
    if base == "dni_s_poziciej":
        win = (tbl["win_rate_dney"] * tbl["dney_v_pozicii"] / 100.0).round()
        tot, share = tbl["dney_v_pozicii"], tbl["win_rate_dney"]
    else:
        win, tot, share = tbl["sdelok_vyigr"], tbl["sdelok"], tbl["win_rate_sdelok"]
    if agg == "vse_vmeste":
        return float(win.sum() / tot.sum() * 100)
    return float(share.mean() if agg == "srednee_po_17" else share[tbl["dney_v_pozicii"] > 0].mean())


def opredeleniya(res, d):
    """Все разумные определения «сделок в год» и «доли прибыльных» для S5, S6 в П1: значение, даёт ли оно напечатанное при округлении
    до точности печати (отдельно S5 и S6) и какое определение стоит в генераторе печати (`stoit_v_per_ticker_stats` — «да» у одного)."""
    rows = []
    nd = {st: d[st]["date"].nunique() for st in ("S5", "S6")}

    def stroka(pok, osnova, delitel, ag, znach, pech, std, kod):
        daet = {st: "да" if abs(round(znach[st], 1) - pech[st]) < 1e-9 else "нет" for st in ("S5", "S6")}
        return {"period": "P1", "pokazatel": pok, "osnova": osnova, "delitel": delitel, "usrednenie": ag, **znach,
                "napechatano_S5": pech["S5"], "napechatano_S6": pech["S6"], "daet_napechatannoe_S5": daet["S5"],
                "daet_napechatannoe_S6": daet["S6"], "stoit_v_per_ticker_stats": "да" if std else "нет", "stroka_koda": kod if std else ""}
    for ev, key in (("vhody_iz_nulya", "vhodov_iz_nulya"), ("otrezki_odnogo_znaka", "sdelok")):
        for dl in ("4_kalendarnyh_goda", "n_dnej/252"):
            for ag in ("srednee_po_17", "srednee_po_bumagam_s_poziciyami", "portfel_celikom"):
                std = (ev, dl, ag) == ("vhody_iz_nulya", "n_dnej/252", "srednee_po_17")
                rows.append(stroka("sdelok_v_god", ev, dl, ag, {st: _per_ticker(res[st][1], key, dl, ag, nd[st]) for st in ("S5", "S6")},
                                   {st: PRINT[st]["trades_yr"] for st in ("S5", "S6")}, std, "stage5_msp.py:137-138 (входы из нуля; n_years = n/BPY); среднее по 17 — вне кода"))
    for base in ("dni_s_poziciej", "sdelki"):
        for ag in ("srednee_po_17", "srednee_po_bumagam_s_poziciyami", "vse_vmeste"):
            std = (base, ag) == ("dni_s_poziciej", "srednee_po_17")
            rows.append(stroka("dolya_pribylnyh", base, "", ag, {st: _win(res[st][1], base, ag) for st in ("S5", "S6")},
                               {st: PRINT[st]["win_rate"] for st in ("S5", "S6")}, std, "stage5_msp.py:146-148 (дни с |pos|>0, net>0); среднее по 17 — вне кода"))
    return pd.DataFrame(rows)


def massivy_fig(path=I.F_FIG):
    """Числа из fig_4_1_4_2.py:38-42 (вписаны вручную): {имя: [6 значений S1..S6]}."""
    txt = Path(path).read_text(encoding="utf-8")
    out = {}
    for name in ("ret", "exp", "wr", "mdd", "tpy"):
        m = re.search(rf"^{name}\s*=\s*np\.array\(\[([^\]]*)\]\)", txt, re.M)
        out[name] = [float(x) for x in m.group(1).split(",")]
    return out


FIG_MAP = {"ret": "ann_ret_pct", "exp": "exposure", "wr": "win_rate", "mdd": "max_dd_pct", "tpy": "trades_yr"}


def sverka_fig(res):
    """Совпадают ли числа fig_4_1_4_2.py с округлением средних по 17 строкам per_ticker_stats.csv (A, 0.0005)."""
    f = massivy_fig()
    pt = pd.read_csv(I.F_PTK)
    rows = []
    for i, st in ((4, "S5"), (5, "S6")):
        sub = pt[(pt.strategy == st) & (pt.approach == "A") & (pt.comm == Y.COMM)]
        for nm, col in FIG_MAP.items():
            sgn = -1.0 if nm == "mdd" else 1.0
            mean_csv = float(sub[col].mean()) * sgn
            ours = float(res[st][1][{"win_rate": "win_rate_dney"}.get(col, col)].mean()) * sgn
            rows.append({"strategiya": st, "massiv": nm, "n_bumag_csv": len(sub), "v_fig": f[nm][i],
                         "srednee_csv": mean_csv, "okrugleno_do_1": round(mean_csv, 1),
                         "sovpadaet": "да" if abs(round(mean_csv, 1) - f[nm][i]) < 1e-9 else "нет",
                         "srednee_nashe_neokrugl": ours})
    return pd.DataFrame(rows)


TIK_COLS = {"ticker": "bumaga", "sharpe_trading": "sharpe_torgovyj", "ann_ret_pct": "dohodnost_god_pct", "exposure": "ekspoziciya_pct",
            "vhodov_iz_nulya": "sdelok_vhodov", "sdelok": "sdelok_otrezkov", "dney_v_pozicii": "dnej_v_pozicii",
            "max_dd_pct": "prosadka_pct", "win_rate_dney": "dolya_pribylnyh_dnej_pct", "win_rate_sdelok": "dolya_pribylnyh_sdelok_pct",
            "trades_yr": "sdelok_v_god"}
TIK_ORDER = ["strategiya", "period", "bumaga", "sharpe_torgovyj", "sharpe_stavka", "dohodnost_god_pct", "ekspoziciya_pct",
             "sdelok_vhodov", "sdelok_otrezkov", "dnej_v_pozicii", "prosadka_pct", "dolya_pribylnyh_dnej_pct",
             "dolya_pribylnyh_sdelok_pct", "sdelok_vyigr", "n_days", "sdelok_v_god", "pometka", "parametry_po_godam"]


def po_tikeram(res, per, par):
    """Строка на (период, стратегия, бумага) + «параметры по годам» (l6_param). Просадка — отрицательная (Д7);
    сделки — два столбца: входы из нуля и отрезки одного знака; Шарп бумаги без единой позиции — пусто, пометка «нет позиций»;
    меньше MALO_DNEJ дней в позиции — значение остаётся, пометка «Шарп бумаги не показателен»."""
    stroki, out = P.po_bumagam(par, per), []
    for st in ("S5", "S6"):
        t = res[st][1].copy()
        t["max_dd_pct"] = 0.0 - t["max_dd_pct"]  # без «-0.0» у бумаг без позиций
        net = t["dney_v_pozicii"] == 0
        t.loc[net, ["sharpe_trading", "sharpe_stavka"]] = float("nan")
        t["pometka"] = ["нет позиций" if n == 0 else POMETKA_MALO if n < MALO_DNEJ else "" for n in t["dney_v_pozicii"]]
        t["parametry_po_godam"] = [stroki.get((st, tk), "") for tk in t["ticker"]]
        t.insert(0, "period", per)
        t.insert(0, "strategiya", st)
        out.append(t.rename(columns=TIK_COLS)[TIK_ORDER])
    return pd.concat(out)
