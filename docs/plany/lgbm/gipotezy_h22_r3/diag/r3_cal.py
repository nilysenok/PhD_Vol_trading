"""П. 2 листа В6-H22R3: другие заранее известные события на дату цели (заседания ЦБ и ФРС, CPI США, пересмотр IMOEX, экспирации фьючерсов на акции,
первый и последний торговый день года и месяца, дни у праздников). Только dev, обучений бустинга нет.

Категория даты цели t⁺ считается «известной на d», если её known_from ≤ d (поле файла календаря; для категорий, выведенных из календаря торгов, —
1 января года даты по правилу проекта «не видна → 1 января», `data/calendar/calendar_sources.csv`). Неизвестная на d категория — поправка 0.
Коэффициент категории — PIT-регрессия расширяющимся окном: отклонение рыночной ln RV даты j от среднего 22 предыдущих дат (`X["dev"]`) на индикаторы категорий
S4 (день недели, суббота, квартальная и месячная экспирация — контроль, чтобы не взять дважды то, что уже в S4) и новых категорий; только даты j ≤ d;
категория с числом прошлых дат < 3 — коэффициент 0. Слой: ln F' = ln F + γ · Σ c_k на строках, где категория t⁺ известна на d.
Дата цели строки — фактическая t⁺ панели (на dev совпадает с календарной там, где календарь её знает: `OTCHET_V5_H22C.md`); в коде ступени — только календарь, видимый на d.

E4_sobytiya_dannye — источник и PIT-статус каждого ряда событий (G5). E5_sobytiya_dolya — доля М17 и снимаемая часть по категориям.
E5b_posle_pereryva — даты цели категории «сессия после перерыва ≥ 4 дней». E6_sobytiya_popravki — сочетания и контроли (перестановка дат событий внутри года).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import r3_lib as R

L, M, DP = R.L, R.M, R.DP
CALDIR = "data/calendar/"
EVENTS = "data/events.csv"
NPERM = 19
S4C = ("wd1", "wd2", "wd3", "wd4", "sat", "expq", "expm")  # категории, уже учтённые в S4 (wd0 — в константе)
NAMES = {"cbr": "заседание ЦБ (плановое), день решения", "cbr_p1": "сессия после заседания ЦБ", "fomc_p1": "сессия после планового заседания ФРС",
         "cpi_us": "день выхода CPI США", "reb": "день вступления в силу пересмотра IMOEX (третья пятница, правило)", "reb_m1": "сессия перед пересмотром IMOEX",
         "fexp_stk": "день экспирации фьючерсов на акции (FORTS)", "yr_first": "первая сессия года", "yr_last": "последняя сессия года",
         "m_first": "первая сессия месяца", "m_last": "последняя сессия месяца", "pre_hol": "сессия перед перерывом ≥ 4 дней", "post_hol": "сессия после перерыва ≥ 4 дней"}
SUBSETS = (("только «сессия после перерыва ≥ 4 дней»", ["post_hol"]), ("все новые категории без «после перерыва»", [c for c in NAMES if c != "post_hol"]),
           ("только третья пятница квартала: пересмотр IMOEX + экспирация фьючерсов на акции", ["reb", "fexp_stk"]))  # наборы выбраны после просмотра dev


def read_cal(name: str) -> pd.DataFrame:
    """Файл календаря проекта: строки с датой события ≤ 31.12.2021 (отсечение сразу после чтения)."""
    d = pd.read_csv(M.src(CALDIR + name), parse_dates=["date", "known_from"])
    return d[d["date"] <= R.CUT].reset_index(drop=True)


def read_events() -> pd.DataFrame:
    d = pd.read_csv(M.src(EVENTS), parse_dates=["data_obyavleniya", "data_sobytiya"])
    return d[d["data_sobytiya"] <= R.CUT].reset_index(drop=True)


def _first_ge(dates: pd.DatetimeIndex, ev: pd.Series, strict: bool = False) -> np.ndarray:
    """Номер первой сессии не раньше (strict — строго позже) даты события; −1 — за краем календаря."""
    i = np.searchsorted(dates.to_numpy(), ev.to_numpy("datetime64[ns]"), side="right" if strict else "left")
    return np.where(i < len(dates), i, -1)


def _jan1(yr: np.ndarray) -> np.ndarray:
    return pd.to_datetime(pd.Series(yr).astype(str) + "-01-01").to_numpy()


def categories(dates: pd.DatetimeIndex) -> tuple:
    """(Z, KF): индикаторы категорий по рыночным датам и дата известности каждой категории на этой дате (NaT — категории нет)."""
    n = len(dates)
    Z = pd.DataFrame(False, index=dates, columns=list(NAMES))
    KF = pd.DataFrame(pd.NaT, index=dates, columns=list(NAMES), dtype="datetime64[ns]")

    def put(cat, idx, known):
        j = Z.columns.get_loc(cat)
        for i, k in zip(idx, known):
            if 0 <= i < n:
                Z.iloc[i, j] = True
                old = KF.iloc[i, j]
                KF.iloc[i, j] = k if pd.isna(old) else max(old, k)
    c = read_cal("cbr.csv")
    c = c[c["vneplan"].fillna(0).astype(int) == 0]
    put("cbr", _first_ge(dates, c["date"]), c["known_from"])
    put("cbr_p1", _first_ge(dates, c["date"], True), c["known_from"])
    f = read_cal("fomc.csv")
    f = f[(f["vneplan"].fillna(0).astype(int) == 0) & ~f["event"].str.contains("cancelled")]
    put("fomc_p1", _first_ge(dates, f["date"], True), f["known_from"])
    u = read_cal("cpi_us.csv")
    put("cpi_us", _first_ge(dates, u["date"]), u["known_from"])
    r = read_cal("imoex_rebal.csv")
    i = _first_ge(dates, r["date"])
    put("reb", i, r["known_from"])
    put("reb_m1", np.where(i > 0, i - 1, -1), r["known_from"])
    e = read_events()
    e = e[(e["tip"] == "forts_expiraciya") & e["ticker"].isin(M.TICKERS)]
    put("fexp_stk", _first_ge(dates, e["data_sobytiya"]), e["data_obyavleniya"])
    yr, mo = dates.year.to_numpy(), dates.month.to_numpy()
    last_dec = bool(dates[-1].month == 12 and dates[-1].day >= 28)  # последняя дата панели — последняя сессия года
    gap_next = np.append(np.diff(dates.to_numpy()).astype("timedelta64[D]").astype(int), 99 if last_dec else 0)
    gap_prev = np.append(0, gap_next[:-1])
    flags = {"yr_first": np.append(False, yr[1:] != yr[:-1]), "yr_last": np.append(yr[1:] != yr[:-1], last_dec),
             "m_first": np.append(False, mo[1:] != mo[:-1]), "m_last": np.append(mo[1:] != mo[:-1], last_dec),
             "pre_hol": gap_next >= 4, "post_hol": gap_prev >= 4}
    for cat, m in flags.items():
        Z[cat] = m
        KF[cat] = np.where(m, _jan1(yr), np.datetime64("NaT"))
    return Z, KF


def coef_pit(X: pd.DataFrame, Z: pd.DataFrame, cats: list, dates_u: np.ndarray) -> pd.DataFrame:
    """Коэффициенты новых категорий для каждой даты d: МНК dev_j на [1, категории S4, cats] по рыночным датам j ≤ d (расширяющееся окно, нормальные уравнения накопленными суммами)."""
    dev = X["dev"].to_numpy()
    fin = np.isfinite(dev)
    s4 = DP.cal_cat(X.index)
    A = np.column_stack([np.ones(len(X))] + [(s4 == c).astype(float) for c in S4C] + [Z[c].to_numpy(float) for c in cats])
    A[~fin] = 0.0
    y = np.where(fin, dev, 0.0)
    AA = np.concatenate([np.zeros((1,) + (A.shape[1],) * 2), np.einsum("ij,ik->ijk", A, A).cumsum(0)])
    Ay = np.concatenate([np.zeros((1, A.shape[1])), (A * y[:, None]).cumsum(0)])
    cnt = np.concatenate([np.zeros((1, A.shape[1])), A.cumsum(0)])
    pos = np.searchsorted(X.index.to_numpy(), dates_u, side="right")
    k0 = 1 + len(S4C)
    B = np.zeros((len(dates_u), len(cats)))
    for r, p in enumerate(pos):
        use = cnt[p] >= 3
        use[0] = True
        if use[k0:].any():
            full = np.zeros(A.shape[1])
            full[use] = np.linalg.lstsq(AA[p][np.ix_(use, use)], Ay[p][use], rcond=None)[0]
            B[r] = full[k0:]
    return pd.DataFrame(B, index=pd.DatetimeIndex(dates_u), columns=cats)


def row_flags(D: pd.DataFrame, Z: pd.DataFrame, KF: pd.DataFrame, cats: list) -> tuple:
    """(есть категория у t⁺, она же известна на d) по строкам кадра."""
    has = Z.reindex(D["tp"])[cats].to_numpy(bool)
    kf = KF.reindex(D["tp"])[cats].to_numpy("datetime64[ns]")
    known = has & (kf <= D["date"].to_numpy("datetime64[ns]")[:, None])
    return has, known


def shift_row(D: pd.DataFrame, B: pd.DataFrame, known: np.ndarray) -> np.ndarray:
    """Сумма коэффициентов известных категорий даты цели по строкам."""
    return (B.reindex(D["date"]).to_numpy() * known).sum(axis=1)


def shift_set(D, X, Z, KF, cats: list, du: np.ndarray) -> np.ndarray:
    return shift_row(D, coef_pit(X, Z, cats, du), row_flags(D, Z, KF, cats)[1])


def permute_cats(Z: pd.DataFrame, KF: pd.DataFrame, cats: list, seed: int) -> tuple:
    """Контроль: даты событий каждой категории переставлены внутри года (то же число дат в году, случайные сессии); дата известности — 1 января года."""
    rng = np.random.default_rng(seed)
    Zp, Kp = Z.copy(), KF.copy()
    yr = Z.index.year.to_numpy()
    for c in cats:
        m = np.zeros(len(Z), bool)
        for y in np.unique(yr):
            i = np.flatnonzero(yr == y)
            k = int(Z[c].to_numpy()[i].sum())
            if k:
                m[rng.choice(i, size=k, replace=False)] = True
        Zp[c] = m
        Kp[c] = np.where(m, _jan1(yr), np.datetime64("NaT"))
    return Zp, Kp


def own_fexp(D: pd.DataFrame, P: pd.DataFrame, X: pd.DataFrame) -> tuple:
    """Экспирация фьючерса на свою акцию: (есть у t⁺, известна на d, коэффициент строки). Коэффициент — среднее по прошлым (бумага, дата ≤ d) экспирациям
    относительного отклонения: (ln RV бумаги − её среднее за 22 предыдущие сессии) − то же по рынку; меньше 3 прошлых — 0."""
    e = read_events()
    e = e[(e["tip"] == "forts_expiraciya") & e["ticker"].isin(M.TICKERS)].rename(columns={"data_sobytiya": "date"})
    Pp = P[P["rv"] > 0].sort_values(["ticker", "date"]).copy()
    lr = np.log(Pp["rv"])
    Pp["rel"] = lr - lr.groupby(Pp["ticker"]).transform(lambda s: s.shift(1).rolling(22).mean()) - Pp["date"].map(X["dev"])
    h = e[["ticker", "date"]].merge(Pp[["ticker", "date", "rel"]], on=["ticker", "date"], how="inner").dropna(subset=["rel"]).sort_values("date")
    d = D["date"].to_numpy("datetime64[ns]")
    n = np.searchsorted(h["date"].to_numpy("datetime64[ns]"), d, side="right")
    c = np.where(n >= 3, np.concatenate([[0.0], np.cumsum(h["rel"].to_numpy())])[n] / np.maximum(n, 1), 0.0)
    k = D[["ticker", "tp"]].merge(e[["ticker", "date", "data_obyavleniya"]].rename(columns={"date": "tp"}).drop_duplicates(["ticker", "tp"]), on=["ticker", "tp"], how="left")
    has = k["data_obyavleniya"].notna().to_numpy()
    known = has & (k["data_obyavleniya"].to_numpy("datetime64[ns]") <= d)
    return has, known, c


def known22(dates: pd.DatetimeIndex, ev_dates, known_from, lo, hi) -> tuple:
    """(число событий в окне цели dev, доля известных за 22 сессии): known_from ≤ дата, отстоящая на 22 сессии раньше события."""
    i = np.searchsorted(dates.to_numpy(), np.asarray(ev_dates, "datetime64[ns]"))
    ok = (i < len(dates)) & (i >= R.H)
    ed, kf, i = np.asarray(ev_dates, "datetime64[ns]")[ok], np.asarray(known_from, "datetime64[ns]")[ok], i[ok]
    w = (ed >= np.datetime64(lo)) & (ed <= np.datetime64(hi))
    if not w.any():
        return 0, float("nan")
    return int(w.sum()), 100 * float((kf[w] <= dates.to_numpy()[i[w] - R.H]).mean())


def t_dannye(D, X, ev_div: pd.DataFrame, Z, KF) -> pd.DataFrame:  # xtask: длинная — линейный перечень рядов событий
    """Источник и PIT-статус каждого ряда событий (G5). Число событий и доля известных за 22 сессии — по окну дат цели dev."""
    dates, lo, hi = X.index, D["tp"].min(), D["tp"].max()
    rows = []

    def add(name, file, source, kind, n, sh, how, note):
        rows.append({"ряд_событий": name, "файл": file, "источник": source, "дата_известности": kind, "событий_в_окне_цели_dev": n,
                     "известно_за_22_сессии_%": sh, "как_задана_известность": how, "примечание": note})
    for nm, e in (("дивидендные отсечки: свод Д8, строгий набор", ev_div[ev_div["strict"] == 1]), ("дивидендные отсечки: свод Д8 как есть", ev_div)):
        n, sh = known22(dates, e["gap"], e["announce_pit"], lo, hi)
        w = e[e["gap"] >= lo]
        add(nm, R.SVOD, "первый источник — агрегатор dohod.ru (страницы от 2026-10-27/28); второй — файлы сверки docs/issledovaniya/*div_sverka*: первичное раскрытие (эмитент, биржа, SEC 6-K) либо новость; класс — " + R.SRC,
            "есть", n, sh, "announce_pit — более поздняя из двух дат объявления (рекомендация совета директоров); дата утверждения собранием в проекте не записана",
            "; ".join(f"{k}: {v}" for k, v in w["klass"].value_counts().items()) + "; вторая дата объявления не найдена (только dohod): " + str(int((w["verified"] == "net_istochnika").sum()))
            + "; размер (DPS) есть; дата гэпа — расчёт T+2 от реестра по сессиям панели")
    for cat, file, src in (("cbr", "cbr.csv", "cbr.ru/dkp/cal_mp/ (2026-10-25)"), ("fomc_p1", "fomc.csv", "federalreserve.gov (2026-10-25)"), ("cpi_us", "cpi_us.csv", "bls.gov/schedule (2026-10-25)"),
                           ("reb", "imoex_rebal.csv", "moex.com/ru/factsheet/rebalance — правило «третья пятница» (2026-10-25)")):
        m = Z[cat].to_numpy()
        n, sh = known22(dates, dates[m], KF[cat].to_numpy()[m], lo, hi)
        add(NAMES[cat], CALDIR + file, src, "правило", n, sh, "known_from файла: 1 января года события («не видна → 1 января», data/calendar/calendar_sources.csv); у правок графика CPI — дата правки",
            "реальная дата публикации графика в проекте не записана; правило консервативно: для d в декабре событие января–февраля считается неизвестным")
    o = read_cal("imoex_rebal_official.csv")
    n, sh = known22(dates, o["date"], o["known_from"], lo, hi)
    add("пересмотр IMOEX: официальная дата и состав", CALDIR + "imoex_rebal_official.csv", "moex.com/ru/factsheet/rebalance (2026-10-25)", "есть", n, sh,
        "known_from — дата объявления базы расчёта (за 2–3 недели)", "за 22 сессии известна только дата по правилу; состав изменений — нет")
    e = read_events()
    notes = {"imoex_peresmotr": ("пересмотр IMOEX (новости биржи)", "объявление за 15–21 календарный день: за 22 сессии не известно"),
             "imoex_free_float": ("изменение free-float бумаги в IMOEX", "объявление за 15–21 календарный день: как признак h22 недоступно"),
             "forts_expiraciya": ("экспирации фьючерсов FORTS по бумагам", "дата последнего дня торгов контракта известна с начала его обращения"),
             "cbr_zasedanie_klyuchevaya_stavka": ("заседания ЦБ (дубль, с 2016)", "data_obyavleniya = дата события: PIT-даты нет, использовать cbr.csv"),
             "div_last_cum": ("дивиденды, последний день с дивидендом (dohod, до сверки)", "строки dohod без второго источника: по правилу Д8 в расчёт не идут, заменены сводом")}
    for tip, (nm, note) in notes.items():
        x = e[e["tip"] == tip]
        n, sh = known22(dates, x["data_sobytiya"], x["data_obyavleniya"], lo, hi)
        add(nm, EVENTS, x["istochnik"].str.extract(r"https?://([^/]+)")[0].value_counts().index[0], "нет" if tip == "cbr_zasedanie_klyuchevaya_stavka" else "есть", n, sh, "data_obyavleniya", note)
    t = pd.read_csv(M.src(CALDIR + "torgovye_dni_moex.csv"), parse_dates=["date"])
    t = t[t["date"] <= R.CUT]
    add("календарь торговых дней (первый / последний день года и месяца, дни у праздников, рабочие субботы)", CALDIR + "torgovye_dni_moex.csv", "сессии MOEX (файл проекта от 2026-10-29)", "нет",
        int(((t["date"] >= lo) & (t["date"] <= hi)).sum()), float("nan"), "поля known_from нет; правило проекта — календарь года виден с 1 января этого года",
        "первая сессия года при d в начале декабря по правилу неизвестна; реальная дата публикации расписания биржей в проекте не записана")
    for nm, file in (("ожидаемые дивиденды (прогноз до объявления)", "dividends_expected.csv"), ("дивиденды фактические (календарь)", "dividends_actual.csv"), ("CPI России", "cpi_ru.csv")):
        add(nm, CALDIR + file, "нет данных: в файле только шапка", "нет", 0, float("nan"), "—", "файл пуст")
    for nm in ("даты отчётности МСФО / РСБУ", "даты ГОСА и заседаний советов директоров (до объявления дивиденда)", "пересмотры MSCI", "сокращённые торговые дни и изменения режима торгов"):
        add(nm, "нет в проекте", "нет данных в проекте (рычаг 4: только после «да» владельца)", "нет", 0, float("nan"), "—", "ряда нет")
    return pd.DataFrame(rows)


def _cat_row(D, C, c: str, what: str, m: np.ndarray, mk: np.ndarray, sh: np.ndarray, coef_end: float, coef_joint: float, ndates: int, gs: np.ndarray) -> dict:
    b4, be = D["s4"].to_numpy(), D["ens"].to_numpy()
    r4 = (D["rv"] / b4).to_numpy()
    orc = np.where(m, b4 * (r4[m].mean() / r4[~m].mean()), b4)
    f4 = b4 * np.exp(sh)
    r = C.row("", f4, "", base="s4") if (sh != 0).any() else {"лет_лучше": 0, "худший_год_%": 0.0, "DM_NW_p1": float("nan")}
    return {"категория": c, "что": what, "дат_в_окне_цели": ndates, "строк": int(m.sum()), "доля_строк_%": 100 * float(m.mean()), "известна_на_d_%_строк": 100 * float(mk.sum() / max(m.sum(), 1)),
            "доля_М17_S4_%": R.share(D, b4, m), "доля_М17_S4+K1_%": R.share(D, b4 + gs, m), "bias_ln(RV/S4)_в_категории": float(np.log(r4[m]).mean()), "bias_прочих": float(np.log(r4[~m]).mean()),
            "коэф_PIT_на_конец_dev": coef_end, "коэф_в_общей_регрессии_на_конец_dev": coef_joint, "эффект_к_S4_%_(γ=1,PIT)": R.eff(D, f4, b4), "лет_лучше": r["лет_лучше"],
            "худший_год_%": r["худший_год_%"], "p_DM": r["DM_NW_p1"], "эффект_к_S4_без_t+_2020-02…04_%": R.eff(D, f4, b4, R.no_spike(D)), "эффект_к_ENS_%_(γ=1,PIT)": R.eff(D, be * np.exp(sh), be),
            "оракул_категории_к_S4_%": R.eff(D, orc, b4), "оракул_категории_без_t+_2020-02…04_%": R.eff(D, orc, b4, R.no_spike(D))}


def t_dolya(D, C, X, P, Z, KF, gs: np.ndarray) -> tuple:
    cats, du = list(NAMES), np.unique(D["date"].to_numpy("datetime64[ns]"))
    has, known = row_flags(D, Z, KF, cats)
    inwin = Z.index.isin(pd.DatetimeIndex(D["tp"].unique()))
    Bfull = coef_pit(X, Z, cats, du)
    rows = []
    for j, c in enumerate(cats):
        B = coef_pit(X, Z, [c], du)
        rows.append(_cat_row(D, C, c, NAMES[c], has[:, j], known[:, j], shift_row(D, B, known[:, [j]]), float(B.iloc[-1, 0]), float(Bfull.iloc[-1, j]), int((Z[c].to_numpy() & inwin).sum()), gs))
    ho, ko, co = own_fexp(D, P, X)
    rows.append(_cat_row(D, C, "fexp_own", "экспирация фьючерса на свою акцию (относительно рынка)", ho, ko, np.where(ko, co, 0.0), float(co[-1]), float("nan"), int(D.loc[ho, "tp"].nunique()), gs))
    return pd.DataFrame(rows), shift_row(D, Bfull, known), np.where(ko, co, 0.0)


def t_pereryv(D, Z) -> pd.DataFrame:
    """Даты цели категории «сессия после перерыва ≥ 4 дней»: средняя потеря S4, средняя ошибка ln(RV/S4), доля М17 S4 на эту дату."""
    m = Z.reindex(D["tp"])["post_hol"].to_numpy(bool)
    q, e = R.ql(D["rv"], D["s4"]), np.log(D["rv"] / D["s4"]).to_numpy()
    rows = []
    for t in np.unique(D.loc[m, "tp"].to_numpy()):
        k = (D["tp"] == t).to_numpy()
        rows.append({"дата_цели": str(pd.Timestamp(t).date()), "строк": int(k.sum()), "средняя_потеря_S4": float(q[k].mean()), "средняя_ошибка_ln(RV/S4)": float(e[k].mean()), "доля_М17_S4_%": R.share(D, D["s4"], k)})
    return pd.DataFrame(rows)


def t_popravki(D, C, X, Z, KF, sh_all: np.ndarray, sh_own: np.ndarray, gs: np.ndarray) -> pd.DataFrame:
    cats, du = list(NAMES), np.unique(D["date"].to_numpy("datetime64[ns]"))
    rows = []
    add = lambda *a, **k: rows.append(R.row(C, *a, **k))  # noqa: E731
    perm = []
    for s in range(1, NPERM + 1):
        Zp, Kp = permute_cats(Z, KF, cats, s)
        perm.append(shift_set(D, X, Zp, Kp, cats, du))
    sub = [(nm, shift_set(D, X, Z, KF, cs, du)) for nm, cs in SUBSETS]
    for base in ("s4", "ens"):
        b = D[base].to_numpy()
        for g in (1.0, 0.5):
            add(f"календарь событий: все {len(cats)} новых категорий, общая PIT-регрессия, доля γ = {g}", b * np.exp(g * sh_all), base, "PIT коэф.", note=f"строк с поправкой {int((sh_all != 0).sum())}",
                seeds=lambda c, g=g: D[c].to_numpy() * np.exp(g * sh_all))
        f, i = L.pit_pick(C, [b * np.exp(g * sh_all) for g in DP.GG])
        add("календарь событий: все новые категории, доля γ PIT из (0; 0,5; 1)", f, base, "PIT", note=f"γ по годам {L.by_year(np.array(DP.GG)[i], D)}")
        for nm, sh in sub:
            for g in (1.0, 0.5):
                add(f"{nm}, γ = {g} (набор выбран после просмотра dev)", b * np.exp(g * sh), base, "PIT коэф., выбор по dev", note=f"строк с поправкой {int((sh != 0).sum())}")
        add("экспирация фьючерса на свою акцию, γ = 1", b * np.exp(sh_own), base, "PIT коэф.", note=f"строк с поправкой {int((sh_own != 0).sum())}")
        rows.append(R.perm_row(f"контроль: {NPERM} перестановок дат событий внутри года, γ = 0,5 (seed 1…{NPERM})", base, D, b, b * np.exp(0.5 * sh_all), [b * np.exp(0.5 * p) for p in perm]))
        k1 = b + gs
        f = b * np.exp(0.5 * sh_all) + gs
        add("K1 + календарь событий (γ = 0,5): всё известное по дате цели вместе", f, base, "PIT", seeds=lambda c: D[c].to_numpy() * np.exp(0.5 * sh_all) + gs,
            note=f"сверх K1: {R.eff(D, f, k1):+.3f} %; сверх K1 без t⁺ 2020-02…04: {R.eff(D, f, k1, R.no_spike(D)):+.3f} %")
        f = b * np.exp(0.5 * sub[1][1]) + gs
        add("K1 + календарь событий без «после перерыва» (γ = 0,5)", f, base, "PIT, выбор по dev", note=f"сверх K1: {R.eff(D, f, k1):+.3f} %; сверх K1 без t⁺ 2020-02…04: {R.eff(D, f, k1, R.no_spike(D)):+.3f} %")
    return pd.DataFrame(rows)


def build(D, C, P, X, ev, gs) -> tuple:
    Z, KF = categories(X.index)
    e5, sh_all, sh_own = t_dolya(D, C, X, P, Z, KF, gs)
    out = {"E4_sobytiya_dannye.csv": t_dannye(D, X, ev, Z, KF), "E5_sobytiya_dolya.csv": e5, "E5b_posle_pereryva.csv": t_pereryv(D, Z),
           "E6_sobytiya_popravki.csv": t_popravki(D, C, X, Z, KF, sh_all, sh_own, gs)}
    return out, Z, sh_all
