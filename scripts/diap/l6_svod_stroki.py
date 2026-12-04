"""L6: строки главной таблицы l6_svod — напечатанное против воспроизведённого, допуск ±5 %.

Шарп — два значения рядом (Д-008): при ОСНОВНОМ ряду ставки (ключевая по датам вступления; столбцы без суффикса) и при ряде диссертации
(как напечатано; суффикс `_ryad_dissertacii`); отклонение, флаг ±5 % и совпадение при округлении — для обоих. Пять показателей от ставки
не зависят: их два набора столбцов равны. Сверка с файлами печати идёт по ряду диссертации (l6_sverka).
Напечатанное — только из docs/plany/diap/napechatano_A.csv (a_obshchee.napechatano); пометка владельца — столбец `resheno_vladelcem` там же.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l6_prichiny as Pr  # noqa: E402
import l6_raschet as R  # noqa: E402
from a_obshchee import F_NAPECHATANO, napechatano  # noqa: E402

Y = R.Y
POKAZATELI = ("sharpe", "ann_ret_pct", "exposure", "trades_yr", "max_dd_pct", "win_rate")
_NAP = napechatano()  # напечатанное — только из docs/plany/diap/napechatano_A.csv (a_obshchee.napechatano)
PRINT = {st: {k: _NAP[(st, k)][0] for k in POKAZATELI} for st in ("S5", "S6")}
PRINT_CORR = _NAP[("S5-S6", "korrelyaciya")][0]
DEC = {**{k: _NAP[("S5", k)][1] for k in POKAZATELI}, "korrelyaciya": _NAP[("S5-S6", "korrelyaciya")][1]}
NAME = {"sharpe": "sharpe_skhema_pechati", "ann_ret_pct": "dohodnost_pct", "exposure": "ekspoziciya_pct", "trades_yr": "sdelok_v_god",
        "max_dd_pct": "prosadka_pct", "win_rate": "dolya_pribylnyh_dnej_pct"}
OPR = {"sharpe": "mean(excess)·√252/std(total, ddof=1), портфель схемы печати stage5b (пропуск = 0, делитель 17; perstrat_results.csv): "
                 "S5 W2_InvVol, S6 W1_EW; ставка в excess и fdr (stage5_msp.py:268); основной ряд ставки — ключевая по датам вступления",
       "ann_ret_pct": "среднее по 17 бумагам: Σ чистой доходности бумаги/(n_дней/252)·100 (stage5_msp.py:150-152)",
       "exposure": "среднее по 17 бумагам: mean|позиция|·100 (stage5_msp.py:134)",
       "trades_yr": "среднее по 17 бумагам: входы из нуля/(n_дней/252); бумаги без входов — нули (stage5_msp.py:137-138)",
       "max_dd_pct": "минус среднее по 17 бумагам: max(пик − cumsum) чистой доходности бумаги, % (stage5_msp.py:141-144)",
       "win_rate": "среднее по 17 бумагам: доля дней с позицией и чистой доходностью > 0 (stage5_msp.py:147-148); бумаги без позиций — нули",
       "korrelyaciya": "corr дневных торговых доходностей портфелей S5 и S6, равные веса W1_EW (пропуск = 0, делитель 17), без ставки"}
IST = {"P1": "wf_positions_A.parquet (S5, S6), цены сохранённые; формулы stage5_msp.py → per_ticker_stats.csv; ставка — основной ряд и ряд диссертации",
       "P2": "pozicii_S5S6_daily.parquet (approach A, 2022–2026); ставка: основной ряд (ключевая по датам вступления) и ряд диссертации"}
KOLONKA_RESHENO = "resheno_vladelcem"


def reshenie_vladelca(path=F_NAPECHATANO):
    """{(стратегия, показатель): пометка владельца} из столбца `resheno_vladelcem` файла напечатанного (нет столбца или пусто — нет пометок)."""
    f = pd.read_csv(path, dtype=str)
    if KOLONKA_RESHENO not in f.columns:
        return {}
    return {(r.strategiya, r.pokazatel): r.resheno_vladelcem for r in f.fillna("").itertuples() if r.resheno_vladelcem}


def _prichina(v, dec, v5, rnd):
    """Период 1 и совпавшие при округлении: что именно не сошлось (для периода 2 — плюс вклад из данных, l6_prichiny)."""
    if v5 and rnd:
        return ""
    if rnd and not v5:
        return f"{v:.3f} → {round(v, dec)} при округлении до {dec} зн.: вне ±5 % от несокруглённого, но печать совпадает при округлении"
    return "не совпадает и при округлении"


def _ryadom(torg, x, x2=None):
    """Рядом с Шарпом схемы печати: торговый (без ставки), при равных весах (W1_EW), определение stage5 (msp_results.csv); при ряде
    диссертации (x2) — те же два Шарпа."""
    s = f"торговый Шарп без ставки (та же схема): {torg:.6f}"
    if "sharpe_ravnye" in x:
        s += f"; Шарп при равных весах (W1_EW, делитель 17): {x['sharpe_ravnye']:.6f}"
    s += f"; среднее по бумагам с данными (stage5): {x['sharpe_srednee']:.6f}" if "sharpe_srednee" in x else ""
    if x2 is not None and "sharpe_ravnye" in x2:
        s += (f"; при ряде диссертации: равные веса {x2['sharpe_ravnye']:.6f}, среднее по бумагам с данными (stage5, "
              f"msp_results.csv) {x2['sharpe_srednee']:.6f}")
    return s


def _ocenka(v, pr, dec):
    """(отклонение от напечатанного, %; в допуске ±5 %; совпадает при округлении до знаков печати)."""
    dev = (v - pr) / abs(pr) * 100
    return dev, abs(dev) <= 5.0, abs(round(v, dec) - pr) < 1e-9


def _stroka_svoda(per, st, k, pr, v, dec, kont, x_ryadom="", v2=None, resheno=""):
    """Одна строка l6_svod: напечатанное, допуск ±5 %, воспроизведённое при основном ряду и при ряде диссертации (v2; нет — то же),
    отклонение, причина. kont — контекст периода 2."""
    dev, v5, rnd = _ocenka(v, pr, dec)
    dev2, v52, rnd2 = _ocenka(v if v2 is None else v2, pr, dec)
    prichina = _prichina(v, dec, v5, rnd)
    if per == "P2" and kont and not rnd:
        prichina += "; " + (Pr.prichina_korr(v, kont) if k == "korrelyaciya" else Pr.prichina_p2(st, k, kont))
    da = lambda b: "да" if b else "нет"  # noqa: E731
    return {"period": per, "strategiya": st, "pokazatel": NAME.get(k, k), "napechatano": pr, "dopusk_min": min(pr * 0.95, pr * 1.05),
            "dopusk_max": max(pr * 0.95, pr * 1.05), "vosproizvedeno": v, "otklonenie_pct": dev, "v_predelah_5pct": da(v5),
            "sovpadaet_pri_okruglenii": da(rnd), "vosproizvedeno_ryad_dissertacii": v if v2 is None else v2,
            "otklonenie_ryad_dissertacii_pct": dev2, "v_predelah_5pct_ryad_dissertacii": da(v52),
            "sovpadaet_pri_okruglenii_ryad_dissertacii": da(rnd2), "opredelenie": OPR[k], "istochnik": IST[per],
            "prichina": prichina, "ryadom": x_ryadom, KOLONKA_RESHENO: resheno}


def svod(res, per, kont=None, res2=None):
    """12 строк: 6 показателей × S5, S6 (+ корреляция — korr_row). res[st] = (pokazateli, tbl, port) при основном ряду; res2 — то же при
    ряде диссертации (нет — те же); kont — l6_prichiny.kontekst."""
    rows, nota = [], reshenie_vladelca()
    for st in ("S5", "S6"):
        x, tbl, port = res[st]
        x2 = (res2 or res)[st][0]
        torg = Y.metrics(port)["sharpe_trading"]
        rows += [_stroka_svoda(per, st, k, pr, float(x[k]), DEC[k], kont, _ryadom(torg, x, x2) if k == "sharpe" else "", float(x2[k]),
                               nota.get((st, k), "")) for k, pr in PRINT[st].items()]
    return rows


def korr_row(per, d5, d6, rf, kont=None, rf2=None):
    """Корреляция S5 и S6 (торговые доходности — от ставки не зависит); со ставкой — рядом, при обоих рядах."""
    c = R.korrelyaciya(d5, d6, rf)
    c2 = c if rf2 is None else R.korrelyaciya(d5, d6, rf2)
    return _stroka_svoda(per, "S5-S6", "korrelyaciya", PRINT_CORR, c["portfolio_return"], DEC["korrelyaciya"], kont,
                         f"с учётом ставки (portfolio_total): {c['portfolio_total']:.6f}; при ряде диссертации {c2['portfolio_total']:.6f}",
                         c2["portfolio_return"])
