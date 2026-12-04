"""L6: причины расхождений периода 2 с напечатанным — из данных (вклад бумаг, ставка хвоста), не шаблон.

Напечатанное относится к периоду 1; период 2 длиннее на хвост 05.01–03.02.2026. Причина строки = общая часть (на сколько дней длиннее)
+ посчитанный вклад: для средних по 17 бумагам — какие бумаги изменились и на сколько (вклад = Δ значения бумаги / 17), для Шарпа по схеме
печати — разложение прироста на вклад ставки хвоста (Шарп при ставке хвоста минус Шарп при ставке последнего дня 2025 года) и остальное.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import l6_raschet as R  # noqa: E402
import l6_stavka as V  # noqa: E402
import l6_vhod as I  # noqa: E402
from a_obshchee import HVOST_GOD  # noqa: E402

Y = R.Y
KOL = {"ann_ret_pct": ("ann_ret_pct", 1.0, "п. п."), "exposure": ("exposure", 1.0, "п. п."),
       "trades_yr": ("trades_yr", 1.0, "сделок в год"), "max_dd_pct": ("max_dd_pct", -1.0, "п. п."),
       "win_rate": ("win_rate_dney", 1.0, "п. п.")}


def dni_hvosta(dd):
    """Даты хвоста (позже конца периода 1) в позициях периода 2."""
    t = dd["P2"]["S5"]["date"]
    return t[t > I.P1_END].drop_duplicates()


def obshchaya(dd):
    """Общая часть: на сколько торговых дней период 2 длиннее напечатанного (из данных)."""
    t = dni_hvosta(dd)
    return (f"период 2 длиннее напечатанного на {len(t)} торговых дней (хвост {t.min():%d.%m}–{t.max():%d.%m.%Y}); "
            "напечатанное относится к периоду 1")


def kontekst(res, dd, rf):
    """Всё, что нужно строкам периода 2: общая часть, Шарп схемы печати при ставке хвоста = ставке 2025 года, корреляция П1."""
    alt = V.rf_kak_2025(rf)
    k = {"obshchaya": obshchaya(dd), "dnej_hvosta": len(dni_hvosta(dd)),
         "korr_p1": R.korrelyaciya(dd["P1"]["S5"], dd["P1"]["S6"], rf)["portfolio_return"]}
    for st in ("S5", "S6"):
        k[st] = {"p1": res["P1"][st], "p2": res["P2"][st], "d2": dd["P2"][st],
                 "sharpe_alt": Y.metrics(R.portfel_pechat(st, dd["P2"][st], alt))["sharpe"]}
    return k


def _vklady(t1, t2, pokazatel):
    """Вклад каждой бумаги в изменение среднего по бумагам (Δ значения / число бумаг) с учётом знака показателя."""
    col, znak, ed = KOL[pokazatel]
    a, b = t1.set_index("ticker"), t2.set_index("ticker")
    n = len(a)
    dv = (b[col] - a[col]) * znak / n
    top = dv.abs().sort_values(ascending=False)
    top = top[top > 0.1 * abs(dv.sum())].index[:4] if dv.sum() != 0 else dv.index[:0]
    chasti = [f"{tk}: дней в позиции {int(a.loc[tk, 'dney_v_pozicii'])} → {int(b.loc[tk, 'dney_v_pozicii'])}, "
              f"значение {a.loc[tk, col] * znak:.4f} → {b.loc[tk, col] * znak:.4f}, вклад {dv[tk]:+.4f}" for tk in top]
    return (f"изменение среднего по {n} бумагам {dv.sum():+.4f} {ed}; " + "; ".join(chasti) +
            f"; остальные {n - len(top)} бумаг {dv.sum() - dv[top].sum():+.4f}; "
            f"бумаг без позиций {int((a['dney_v_pozicii'] == 0).sum())} → {int((b['dney_v_pozicii'] == 0).sum())}")


def _sharpe(st, k):
    """Прирост Шарпа схемы печати П2 − П1: вклад ставки хвоста и остальное (вес бумаг, торгующих в хвосте)."""
    s = k[st]
    s1, s2 = s["p1"][0]["sharpe"], s["p2"][0]["sharpe"]
    stavka = s2 - s["sharpe_alt"]
    w = R.vesa_po_godam(s["d2"], R.SHEMA_PECHATI[st], [HVOST_GOD])[HVOST_GOD]
    sv = R.bumagi_s_vesom(s["d2"], w, HVOST_GOD)
    return (f"Шарп схемы печати {s1:.4f} → {s2:.4f}, прирост {s2 - s1:+.4f}: ставка хвоста {stavka:+.4f} (Шарп периода 2 при ставке "
            f"последнего дня ряда печати 30.12.2025 — {s['sharpe_alt']:.4f}), остальное {s2 - s1 - stavka:+.4f}; в хвосте вес получили {sv['bumag_s_vesom']} бумаг, "
            f"торгуют {sv['bumag_s_vesom_torguyut']}: {sv['bumagi_s_vesom_torguyut'] or 'нет'}")


def prichina_p2(st, pokazatel, k):
    """Текст причины для строки периода 2: общая часть + вклад. pokazatel — ключ показателя (sharpe, exposure, …)."""
    if pokazatel == "sharpe":
        chast = _sharpe(st, k)
    else:
        chast = _vklady(k[st]["p1"][1], k[st]["p2"][1], pokazatel)
    return f"{k['obshchaya']}; {chast}"


def prichina_korr(v2, k):
    return f"{k['obshchaya']}; корреляция {k['korr_p1']:.4f} → {v2:.4f}: добавлены дни хвоста в ряды обоих портфелей"
