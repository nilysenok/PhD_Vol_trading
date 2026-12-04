"""L6: сборка таблиц отчёта по S5/S6 подхода A (svod, opredeleniya, po_tikeram, fig41); параметры — l6_param."""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l6_param as P  # noqa: E402
import l6_raschet as R  # noqa: E402
import l6_vhod as I  # noqa: E402

Y = R.Y
PRINT = {"S5": {"sharpe": 1.28, "ann_ret_pct": 1.8, "exposure": 1.1, "trades_yr": 0.7, "max_dd_pct": -1.9, "win_rate": 57.8},
         "S6": {"sharpe": 2.06, "ann_ret_pct": 3.7, "exposure": 3.1, "trades_yr": 2.0, "max_dd_pct": -4.7, "win_rate": 61.4}}
PRINT_CORR = 0.21
DEC = {"sharpe": 2, "ann_ret_pct": 1, "exposure": 1, "trades_yr": 1, "max_dd_pct": 1, "win_rate": 1, "korrelyaciya": 2}
NAME = {"sharpe": "sharpe_skhema_pechati", "ann_ret_pct": "dohodnost_pct", "exposure": "ekspoziciya_pct", "trades_yr": "sdelok_v_god",
        "max_dd_pct": "prosadka_pct", "win_rate": "dolya_pribylnyh_dnej_pct"}
OPR = {"sharpe": "mean(excess)·√252/std(total, ddof=1), портфель схемы печати stage5b (пропуск = 0, делитель 17; perstrat_results.csv): "
                 "S5 W2_InvVol, S6 W1_EW; ставка в excess и fdr (stage5_msp.py:268)",
       "ann_ret_pct": "среднее по 17 бумагам: Σ чистой доходности бумаги/(n_дней/252)·100 (stage5_msp.py:150-152)",
       "exposure": "среднее по 17 бумагам: mean|позиция|·100 (stage5_msp.py:134)",
       "trades_yr": "среднее по 17 бумагам: входы из нуля/(n_дней/252); бумаги без входов — нули (stage5_msp.py:137-138)",
       "max_dd_pct": "минус среднее по 17 бумагам: max(пик − cumsum) чистой доходности бумаги, % (stage5_msp.py:141-144)",
       "win_rate": "среднее по 17 бумагам: доля дней с позицией и чистой доходностью > 0 (stage5_msp.py:147-148); бумаги без позиций — нули",
       "korrelyaciya": "corr дневных торговых доходностей портфелей S5 и S6, равные веса (stage5), без ставки"}
IST = {"P1": "wf_positions_A.parquet (S5, S6), цены/ставка сохранённые; формулы stage5_msp.py → per_ticker_stats.csv",
       "P2": "pozicii_S5S6_daily.parquet (approach A, 2022–2026); ставка: сохранённая до 30.12.2025, далее по датам вступления"}


def _prichina(per, pr, v, dec, v5, rnd):
    if v5 and rnd:
        return ""
    if rnd and not v5:
        return f"{v:.3f} → {round(v, dec)} при округлении до {dec} зн.: вне ±5 % от несокруглённого, но печать совпадает при округлении"
    base = "не совпадает и при округлении"
    return base + ("; П2 длиннее печати: хвост 05.01–03.02.2026 (27 дней), другая ставка в хвосте" if per == "P2" else "")


def _ryadom(torg, x):
    """Рядом с Шарпом схемы печати: торговый (без ставки) и при равных весах (stage5, msp_results.csv)."""
    s = f"торговый Шарп без ставки (та же схема): {torg:.3f}"
    return s + (f"; Шарп при равных весах (stage5): {x['sharpe_ravnye']:.4f}" if "sharpe_ravnye" in x else "")


def svod(res, per):
    """12 строк: 6 показателей × S5, S6 (+ корреляция — korr_row). res[st] = (pokazateli, tbl, port)."""
    rows = []
    for st in ("S5", "S6"):
        x, tbl, port = res[st]
        torg = Y.metrics(port)["sharpe_trading"]
        for k, pr in PRINT[st].items():
            v, dec = float(x[k]), DEC[k]
            dev = (v - pr) / abs(pr) * 100
            v5, rnd = abs(dev) <= 5.0, abs(round(v, dec) - pr) < 1e-9
            rows.append({"period": per, "strategiya": st, "pokazatel": NAME[k], "napechatano": pr, "vosproizvedeno": round(v, 4),
                         "otklonenie_pct": round(dev, 3), "v_predelah_5pct": "да" if v5 else "нет",
                         "sovpadaet_pri_okruglenii": "да" if rnd else "нет", "opredelenie": OPR[k], "istochnik": IST[per],
                         "prichina": _prichina(per, pr, v, dec, v5, rnd),
                         "ryadom": _ryadom(torg, x) if k == "sharpe" else ""})
    return rows


def korr_row(per, d5, d6, rf):
    c = R.korrelyaciya(d5, d6, rf)
    v = c["portfolio_return"]
    dev = (v - PRINT_CORR) / PRINT_CORR * 100
    v5, rnd = abs(dev) <= 5.0, abs(round(v, 2) - PRINT_CORR) < 1e-9
    return {"period": per, "strategiya": "S5-S6", "pokazatel": "korrelyaciya", "napechatano": PRINT_CORR, "vosproizvedeno": round(v, 4),
            "otklonenie_pct": round(dev, 3), "v_predelah_5pct": "да" if v5 else "нет",
            "sovpadaet_pri_okruglenii": "да" if rnd else "нет", "opredelenie": OPR["korrelyaciya"], "istochnik": IST[per],
            "prichina": _prichina(per, PRINT_CORR, v, 2, v5, rnd), "ryadom": f"с учётом ставки (portfolio_total): {c['portfolio_total']:.3f}"}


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
    """Все разумные определения «сделок в год» и «доли прибыльных» для S5, S6 в П1; какое стоит в per_ticker_stats.csv."""
    rows = []
    nd = {st: d[st]["date"].nunique() for st in ("S5", "S6")}
    for ev, key in (("vhody_iz_nulya", "vhodov_iz_nulya"), ("otrezki_odnogo_znaka", "sdelok")):
        for dl in ("4_kalendarnyh_goda", "n_dnej/252"):
            for ag in ("srednee_po_17", "srednee_po_bumagam_s_poziciyami", "portfel_celikom"):
                std = (ev, dl, ag) == ("vhody_iz_nulya", "n_dnej/252", "srednee_po_17")
                rows.append({"pokazatel": "sdelok_v_god", "osnova": ev, "delitel": dl, "usrednenie": ag,
                             **{st: round(_per_ticker(res[st][1], key, dl, ag, nd[st]), 4) for st in ("S5", "S6")},
                             "napechatano_S5": 0.7, "napechatano_S6": 2.0, "stoit_v_per_ticker_stats": "да" if std else "нет",
                             "stroka_koda": "stage5_msp.py:137-138 (входы из нуля; n_years = n/BPY); среднее по 17 — вне кода" if std else ""})
    for base in ("dni_s_poziciej", "sdelki"):
        for ag in ("srednee_po_17", "srednee_po_bumagam_s_poziciyami", "vse_vmeste"):
            std = (base, ag) == ("dni_s_poziciej", "srednee_po_17")
            rows.append({"pokazatel": "dolya_pribylnyh", "osnova": base, "delitel": "", "usrednenie": ag,
                         **{st: round(_win(res[st][1], base, ag), 4) for st in ("S5", "S6")},
                         "napechatano_S5": 57.8, "napechatano_S6": 61.4, "stoit_v_per_ticker_stats": "да" if std else "нет",
                         "stroka_koda": "stage5_msp.py:146-148 (дни с |pos|>0, net>0); среднее по 17 — вне кода" if std else ""})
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
                         "srednee_csv": round(mean_csv, 4), "okrugleno_do_1": round(mean_csv, 1),
                         "sovpadaet": "да" if abs(round(mean_csv, 1) - f[nm][i]) < 1e-9 else "нет",
                         "srednee_nashe_neokrugl": round(ours, 4)})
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
    сделки — два столбца: входы из нуля и отрезки одного знака; Шарп бумаги без единой позиции — пусто, пометка «нет позиций»."""
    stroki, out = P.po_bumagam(par, per), []
    for st in ("S5", "S6"):
        t = res[st][1].copy()
        t["max_dd_pct"] = 0.0 - t["max_dd_pct"]  # без «-0.0» у бумаг без позиций
        net = t["dney_v_pozicii"] == 0
        t.loc[net, ["sharpe_trading", "sharpe_stavka"]] = float("nan")
        t["pometka"] = net.map({True: "нет позиций", False: ""})
        t["parametry_po_godam"] = [stroki.get((st, tk), "") for tk in t["ticker"]]
        t.insert(0, "period", per)
        t.insert(0, "strategiya", st)
        out.append(t.rename(columns=TIK_COLS)[TIK_ORDER])
    return pd.concat(out)
