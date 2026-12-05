"""M2: таблицы круга честного отбора — из реестра попыток, описаний карточки и малых файлов вариантов (m_krug.py).
Лучший вариант стратегии — наименьшая мера стратегии, при равенстве меньший номер; лучшая пара = лучший S5 × лучший S6
(толкование 1 карточки K1). В таблицах нет данных после 30.12.2025 (позиции хвоста 2026 в них не входят)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import l7_ocenka as O  # noqa: E402
import m_otbor as M  # noqa: E402

TABL = M.ROOT / "docs/plany/diap/tables"
GRANICY_STROKI = (("нижняя граница (среднее по сетке)", "nizhnyaya"), ("потолок (а): своя лучшая конфигурация", "potolok"),
                  ("потолок (б): свой лучший ансамбль 10", "potolok"), ("потолок (в): одна лучшая общая конфигурация", "potolok"),
                  ("как в диссертации (окно включает год)", "dissertaciya"), ("цель", "cel"))


def nepustye(df):
    """Строки без пустых вариантов (Д-010, уточнение 1: вариант без единого входа лучшим не считается). Нет столбца pustoj
    (таблица до Д-010) — все строки."""
    return df[df["pustoj"] != "да"] if "pustoj" in df.columns else df


def luchshij_po_strategii(df):
    """{S5: строка, S6: строка} с наименьшей мерой стратегии среди непустых вариантов (при равенстве — меньший номер).
    Стратегия, у которой все варианты пустые, лучшего не имеет (KeyError при обращении)."""
    return {s: g.sort_values(["mera_strategii", "nomer"]).iloc[0] for s, g in nepustye(df).groupby("strategiya")}


def planka_pary(mera, sharpe_s5, sharpe_s6):
    return M.planka_po_mere(mera, sharpe_s5 > 0 and sharpe_s6 > 0)


def prezhnie_varianty(vse, krug):
    """Варианты кругов до круга krug из таблицы vse (все круги вместе); нет таблицы или нет прошлых кругов — пустая."""
    if vse is None or not len(vse):
        return vse.iloc[0:0] if vse is not None else None
    return vse[vse["krug"].astype(int) < int(krug)]


def stroka_pary(krug, df, vse=None):
    """Пара круга: лучший непустой S5 × лучший непустой S6 круга. Круг без вариантов одной из стратегий (круг 4 — только S6; Д-013:
    мера пары — по лучшим за все круги) берёт лучший непустой вариант этой стратегии из прошлых кругов (vse — таблица всех кругов)."""
    otsutstvuet = [s for s in ("S5", "S6") if not (df["strategiya"] == s).any()]
    ostalnye = prezhnie_varianty(vse, krug) if otsutstvuet and krug != "все" else None
    if ostalnye is not None and len(ostalnye):
        dobavka = ostalnye[ostalnye["strategiya"].isin(otsutstvuet)].dropna(axis=1, how="all")
        df = pd.concat([df.dropna(axis=1, how="all"), dobavka], ignore_index=True)
    lu = luchshij_po_strategii(df)
    m = max(lu["S5"]["mera_strategii"], lu["S6"]["mera_strategii"])
    return {"krug": krug, "nomer_S5": lu["S5"]["nomer"], "nomer_S6": lu["S6"]["nomer"],
            "mera_S5": lu["S5"]["mera_strategii"], "mera_S6": lu["S6"]["mera_strategii"], "mera": m,
            "planka": planka_pary(m, lu["S5"]["sharpe_ew"], lu["S6"]["sharpe_ew"])}


PRAVILO_STAROE, PRAVILO_NOVOE = "до Д-010", "Д-010"


def tablica_pary(krug, df, put=TABL / "m_pary.csv", vse=None):
    """Строка лучшей пары круга (заменяет прежнюю строку этого круга по правилу Д-010) и строка «все» — лучшая пара за все
    круги: лучший непустой S5 × лучший непустой S6 по таблице vse (нет — лучшая по мере из строк кругов). Строки, записанные до
    Д-010 (пустой вариант мог быть лучшим), остаются с pravilo = «до Д-010»; новые — «Д-010»."""
    put = Path(put)
    staryj = pd.read_csv(put, dtype={"krug": str}) if put.exists() else pd.DataFrame()
    if len(staryj) and "pravilo" not in staryj.columns:
        staryj["pravilo"] = PRAVILO_STAROE
    if len(staryj):
        staryj = staryj[(staryj["pravilo"] == PRAVILO_STAROE) | ~staryj["krug"].isin(["все", str(krug)])]
    novoe = staryj[staryj["pravilo"] == PRAVILO_NOVOE] if len(staryj) else staryj
    starye = staryj[staryj["pravilo"] == PRAVILO_STAROE] if len(staryj) else staryj
    kruglye = pd.concat([novoe, pd.DataFrame([{**stroka_pary(str(krug), df, vse), "pravilo": PRAVILO_NOVOE}])], ignore_index=True)
    kruglye = kruglye.sort_values("krug", key=lambda k: k.astype(int)).reset_index(drop=True)
    if vse is not None:
        luchshaya = {**stroka_pary("все", vse), "pravilo": PRAVILO_NOVOE}
    else:
        luchshaya = {**kruglye.sort_values(["mera", "krug"]).iloc[0].to_dict(), "krug": "все"}
    kruglye = pd.concat([kruglye, pd.DataFrame([luchshaya])], ignore_index=True)
    itog = pd.concat([starye, kruglye], ignore_index=True)
    itog.round(6).to_csv(put, index=False)
    return itog


def luchshij_staroe(df):
    """Правило ДО Д-010 (круг 1, M2): лучший вариант стратегии — наименьшая мера среди ВСЕХ строк, пустой вариант тоже может быть
    лучшим; равенство — меньший номер. Нужно, чтобы строки «до Д-010» воспроизводились командой, а не жили в файле как есть."""
    return {s: g.sort_values(["mera_strategii", "nomer"]).iloc[0] for s, g in df.groupby("strategiya")}


def stroka_pary_staraya(krug, df):
    lu = luchshij_staroe(df)
    m = max(lu["S5"]["mera_strategii"], lu["S6"]["mera_strategii"])
    return {"krug": krug, "nomer_S5": lu["S5"]["nomer"], "nomer_S6": lu["S6"]["nomer"],
            "mera_S5": lu["S5"]["mera_strategii"], "mera_S6": lu["S6"]["mera_strategii"], "mera": m,
            "planka": planka_pary(m, lu["S5"]["sharpe_ew"], lu["S6"]["sharpe_ew"]), "pravilo": PRAVILO_STAROE}


def pary_iz_tablic(tablicy, vse):
    """m_pary.csv с нуля из таблиц вариантов кругов {номер круга: DataFrame} и их объединения vse: две строки «до Д-010» (круг 1 и
    «все» — тогда существовал один круг), затем строка по Д-010 на каждый круг и строка «все» по Д-010. Тот же порядок и
    округление, что у tablica_pary."""
    starye = [stroka_pary_staraya("1", tablicy[1]), stroka_pary_staraya("все", tablicy[1])]
    novye = [{**stroka_pary(str(n), tablicy[n], vse), "pravilo": PRAVILO_NOVOE} for n in sorted(tablicy)]
    novye.append({**stroka_pary("все", vse), "pravilo": PRAVILO_NOVOE})
    return pd.DataFrame(starye + novye).round(6)


def poziciya_na_poslednem_bare(kesh, itog):
    """Число бумаг с ненулевой позицией на закрытии последнего бара периода печати (30.12.2025, O.P1_END): толкование 1 записи
    Д-011 — доходность такой позиции в оценке считается по цене 05.01.2026. itog — {бумага: (номер первого бара, позиции)}."""
    chislo, konec = 0, O.P1_END.to_datetime64().astype("datetime64[D]")
    for t, (i0, pos) in itog.items():
        i = int(np.searchsorted(kesh.daty(t), konec, side="right")) - 1  # последний бар не позже 30.12.2025
        chislo += int(i >= i0 and pos[i - i0] != 0)
    return chislo


def poz_hash_perioda(kesh, itog):
    """Хэш позиций варианта на периоде оценки (по 30.12.2025 включительно): бумага, первый бар, позиции int8 — побайтно; хвост 2026
    года в него не входит. Равные хэши — одни и те же позиции (столбец `povtor_rezultata`, M9a, раздел Б, п. 3)."""
    import hashlib
    konec, sha = O.P1_END.to_datetime64().astype("datetime64[D]"), hashlib.sha256()
    for t in sorted(itog):
        i0, pos = itog[t]
        n = max(int(np.searchsorted(kesh.daty(t), konec, side="right")) - i0, 0)
        sha.update(f"{t}|{i0}|".encode() + np.asarray(pos[:n], dtype=np.int8).tobytes())
    return sha.hexdigest()[:16]


def tekst_konfiga(kesh, s, cfg):
    d = kesh.opisat_konfig(s, cfg)
    return " ".join(f"{st}({','.join(f'{k}={v}' for k, v in d[st].items())})" for st in ("sig", "rm", "ex"))


def tekst_parametrov(kesh, s, karta_bumagi, polno=False):
    """По периодам переотбора: до 3 конфигураций ансамбля полностью, иначе первая по рангу и число остальных; polno — все
    конфигурации ансамбля полностью (без «+N других»)."""
    chasti = []
    for _, _, data, cfgs in karta_bumagi:
        if not cfgs:
            chasti.append(f"{data}: без позиции")
        elif len(cfgs) <= 3 or polno:
            chasti.append(f"{data}: " + " / ".join(tekst_konfiga(kesh, s, c) for c in cfgs))
        else:
            chasti.append(f"{data}: {tekst_konfiga(kesh, s, cfgs[0])} (+{len(cfgs) - 1} других)")
    return " | ".join(chasti)


def stroki_po_tikeram(kesh, rf, krug, s, nomer, itog, karta, polno=False):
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
                         kesh, s, [x for x in karta if x[1] == tk and pd.Timestamp(x[2]) <= O.P1_END], polno)})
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
