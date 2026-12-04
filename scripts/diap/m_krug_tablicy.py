"""M2: таблицы круга честного отбора — из реестра попыток, описаний карточки и малых файлов вариантов (m_krug.py).
Лучший вариант стратегии — наименьшая мера стратегии, при равенстве меньший номер; лучшая пара = лучший S5 × лучший S6
(толкование 1 карточки K1). В таблицах нет данных после 30.12.2025 (позиции хвоста 2026 в них не входят)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

import l7_ocenka as O  # noqa: E402
import m_otbor as M  # noqa: E402

TABL = M.ROOT / "docs/plany/diap/tables"
GRANICY_STROKI = (("нижняя граница (среднее по сетке)", "nizhnyaya"), ("потолок (а): своя лучшая конфигурация", "potolok"),
                  ("потолок (б): свой лучший ансамбль 10", "potolok"), ("потолок (в): одна лучшая общая конфигурация", "potolok"),
                  ("как в диссертации (окно включает год)", "dissertaciya"), ("цель", "cel"))


def luchshij_po_strategii(df):
    """{S5: строка, S6: строка} с наименьшей мерой стратегии (при равенстве — меньший номер)."""
    return {s: g.sort_values(["mera_strategii", "nomer"]).iloc[0] for s, g in df.groupby("strategiya")}


def planka_pary(mera, sharpe_s5, sharpe_s6):
    return next((p for p, lim in M.PLANKI if mera <= lim), "П0" if sharpe_s5 > 0 and sharpe_s6 > 0 else "нет")


def stroka_pary(krug, df):
    lu = luchshij_po_strategii(df)
    m = max(lu["S5"]["mera_strategii"], lu["S6"]["mera_strategii"])
    return {"krug": krug, "nomer_S5": lu["S5"]["nomer"], "nomer_S6": lu["S6"]["nomer"],
            "mera_S5": lu["S5"]["mera_strategii"], "mera_S6": lu["S6"]["mera_strategii"], "mera": m,
            "planka": planka_pary(m, lu["S5"]["sharpe_ew"], lu["S6"]["sharpe_ew"])}


def tablica_pary(krug, df, put=TABL / "m_pary.csv"):
    """Строка лучшей пары круга (заменяет прежнюю строку этого круга) и строка «все» — лучшая по мере за все круги."""
    put = Path(put)
    staryj = pd.read_csv(put, dtype={"krug": str}) if put.exists() else pd.DataFrame()
    if len(staryj):
        staryj = staryj[(staryj["krug"] != "все") & (staryj["krug"] != str(krug))]
    novyj = pd.concat([staryj, pd.DataFrame([stroka_pary(str(krug), df)])], ignore_index=True)
    luchshaya = novyj.sort_values(["mera", "krug"]).iloc[0].to_dict()
    luchshaya["krug"] = "все"
    itog = pd.concat([novyj, pd.DataFrame([luchshaya])], ignore_index=True)
    itog.round(6).to_csv(put, index=False)
    return itog


def tekst_konfiga(kesh, s, cfg):
    d = kesh.opisat_konfig(s, cfg)
    return " ".join(f"{st}({','.join(f'{k}={v}' for k, v in d[st].items())})" for st in ("sig", "rm", "ex"))


def tekst_parametrov(kesh, s, karta_bumagi):
    """По периодам переотбора: до 3 конфигураций ансамбля полностью, иначе первая по рангу и число остальных."""
    chasti = []
    for _, _, data, cfgs in karta_bumagi:
        if not cfgs:
            chasti.append(f"{data}: без позиции")
        elif len(cfgs) <= 3:
            chasti.append(f"{data}: " + " / ".join(tekst_konfiga(kesh, s, c) for c in cfgs))
        else:
            chasti.append(f"{data}: {tekst_konfiga(kesh, s, cfgs[0])} (+{len(cfgs) - 1} других)")
    return " | ".join(chasti)


def stroki_po_tikeram(kesh, rf, krug, s, nomer, itog, karta):
    """17 строк бумаг варианта: показатели периода печати (без ставки; комиссия 0,05 %) и параметры по периодам."""
    fr = M.tablica_pozicij(kesh, itog, dict(M.STRAT)[s], "variant")
    d, _, _, t = O.ocenit(fr, rf, s, O.P1_END)
    t = t.set_index("ticker")
    rows = []
    for tk in sorted(t.index):
        g = d[d["ticker"] == tk]
        rows.append({"krug": krug, "strategiya": s, "nomer": nomer, "ticker": tk,
                     "sharpe_torgovyj": t.loc[tk, "sharpe_trading"], "dohodnost_pct": t.loc[tk, "ann_ret_pct"],
                     "ekspoziciya_pct": t.loc[tk, "exposure"], "vhodov_za_period": int(t.loc[tk, "entries"]),
                     "dnej_v_pozicii": int((g["position"].abs() > 0).sum()),
                     # даты переотбора позже конца периода печати (01.01.2026 — хвост) в таблицу не выводятся
                     "parametry_po_periodam": tekst_parametrov(
                         kesh, s, [x for x in karta if x[1] == tk and pd.Timestamp(x[2]) <= O.P1_END])})
    return rows


def pokazateli_tablic(imya_stroki, strategiya, znach):
    return {"stroka": imya_stroki, "strategiya": strategiya, **dict(zip(M.POKAZ, znach))}


def tablica_granic(celi, tabl=TABL):
    """Строки границ рядом: из таблиц M1 (m_nizhnyaya_granica, m_potolki, m_etalony) без пересчёта; цель — celi_chestnyj."""
    niz = pd.read_csv(tabl / "m_nizhnyaya_granica.csv")
    pot = pd.read_csv(tabl / "m_potolki.csv")
    et = pd.read_csv(tabl / "m_etalony.csv")
    rows = []
    for s in ("S5", "S6"):
        z = niz[niz["strategiya"] == s].set_index("pokazatel")["srednee"]
        rows.append(pokazateli_tablic(GRANICY_STROKI[0][0], s, [z[k] for k in M.POKAZ]))
        for imya, _ in GRANICY_STROKI[1:4]:
            r = pot[(pot["strategiya"] == s) & (pot["stroka"] == imya)].iloc[0]
            rows.append(pokazateli_tablic(imya, s, [r[k] for k in M.POKAZ]))
        r = et[(et["strategiya"] == s) & et["stroka"].str.startswith("V0 L7")].iloc[0]
        rows.append(pokazateli_tablic(GRANICY_STROKI[4][0], s, [r[k] for k in M.POKAZ]))
        rows.append(pokazateli_tablic("цель", s, celi[s]))
    df = pd.DataFrame(rows)
    df["mera_strategii"] = [M.mera_strategii(list(r[M.POKAZ]), celi[r["strategiya"]])[1] for _, r in df.iterrows()]
    return df
