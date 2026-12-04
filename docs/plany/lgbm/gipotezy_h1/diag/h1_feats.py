"""В1-H1, диагностика: внутридневные величины дня d из баров M10 (только dev, бары < 2022-01-01). Диагностика, не выбор.

Правило PIT: каждая величина дня d считается только из баров с календарной датой d (и раньше — для скользящих окон).
Столбец «время» (INFO): main — бары 10:00…18:40 дня d; day — все бары дня d (как у действующего входа `rv`);
cal — календарь торгов (дата следующей сессии известна заранее).
Ничего не пишет. Бары читаются только чтением из копии gl3v (в рабочей копии их нет).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

EXT = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v")  # только чтение
BARS = EXT / "data/iss_check/bars_10m_full"
DEV_END = pd.Timestamp("2021-12-31")
BAR_CUT = pd.Timestamp("2022-01-01")  # бары >= этой даты не читаются (dev); отложенная выборка >= 2026-03-02 тем более
TICKERS = ("AFLT", "ALRS", "HYDR", "IRAO", "LKOH", "LSRG", "MGNT", "MOEX", "MTLR",
           "MTSS", "NVTK", "OGKB", "PHOR", "RTKM", "SBER", "TATN", "VTBR")
T_FROM, T_TO, MIN_BARS = 600, 18 * 60 + 40, 42
LN2 = np.log(2.0)

# имя -> (группа, время, формула)
INFO = {
    "f_pk": ("диапазон", "main", "ln(PK/RVc), PK = ln²(H/L)/(4 ln 2) по дню"),
    "f_gk": ("диапазон", "main", "ln(GK/RVc), GK = ½ln²(H/L) − (2ln2−1)ln²(C/O)"),
    "f_rs": ("диапазон", "main", "RS/RVc, RS = ln(H/C)ln(H/O) + ln(L/C)ln(L/O)"),
    "f_rr": ("диапазон", "main", "ln(RR/RVc), RR = Σ_k ln²(h_k/l_k)/(4 ln 2) по барам"),
    "f_xd": ("диапазон", "main", "ln xD склада c1_m10 (E_перест[D]/RV)"),
    "f_xdr": ("диапазон", "main", "ln xDr склада c1_m10 (D/RV)"),
    "f_sj": ("знак", "main", "(RS⁺ − RS⁻)/RVc"),
    "f_ret": ("знак", "main", "ln(C/O)/√RVc"),
    "f_retd": ("знак", "day", "ln(C_d/C_{d−1})/√RV, C — последний бар дня"),
    "f_rq": ("квартичность", "main", "½ ln(K·Σr⁴/(3(Σr²)²))"),
    "f_hq": ("квартичность", "main", "f_rq × ln(RV_d/RV_w) (HARQ: шумная RV — меньше вес отклонения)"),
    "f_max": ("концентрация", "main", "ln(max r²/RVc)"),
    "f_z2": ("концентрация", "main", "z2 склада c1_m10 (Херфиндаль к профилю)"),
    "f_tot": ("ночь/день", "day", "ln(RV/RVc): вся RV дня к RV основной сессии"),
    "f_gap": ("ночь/день", "main", "gap²/(gap² + RVc), gap = ln(O_первый бар d / C_последний бар d−1)"),
    "f_gaps": ("ночь/день", "main", "gap/√RVc (со знаком)"),
    "f_eve": ("ночь/день", "day", "RV баров после 18:40 / RV"),
    "f_fh": ("профиль", "main", "ln(доля RVc первого часа 10:00–10:50 + 0,01)"),
    "f_lh": ("профиль", "main", "ln(доля RVc последнего часа 17:50–18:40 + 0,01)"),
    "f_z3": ("профиль", "main", "z3 склада c1_m10 (последний час к профилю)"),
    "f_rvol": ("объём", "day", "ln(объём дня / медиана 20 прошлых дней)"),
    "f_rval": ("объём", "day", "ln(оборот дня / медиана 20 прошлых дней)"),
    "f_rvolm": ("объём", "main", "ln(объём основной сессии / медиана 20 прошлых дней)"),
    "f_rvol5": ("объём", "day", "ln(объём дня / медиана 5 прошлых дней)"),
    "f_rvol60": ("объём", "day", "ln(объём дня / медиана 60 прошлых дней)"),
    "f_liq": ("объём", "main", "ln(объём осн. сессии/RVc) минус медиана той же величины за 20 прошлых дней"),
    "f_vlh": ("объём", "main", "ln(доля объёма последнего часа основной сессии + 0,01)"),
    "f_vfh": ("объём", "main", "ln(доля объёма первого часа основной сессии + 0,01)"),
    "f_veve": ("объём", "day", "объём баров после 18:40 / объём дня"),
    "f_vconc": ("объём", "main", "ln(K·Σ v_k²/(Σ v_k)²): концентрация объёма по барам"),
    "f_30": ("сетка", "main", "ln(RV30sub/RVc): субвыборочная RV на 30 мин (3 сдвига)"),
    "f_ac1": ("сетка", "main", "Σ r_k r_{k−1}/RVc"),
    "f_zero": ("сетка", "main", "доля баров с r = 0"),
    "f_rvc": ("сетка", "main", "ln RVc − ln RV_w (RV основной сессии к недельному среднему RV)"),
    "f_rrl": ("сетка", "main", "ln RR − ln RV_w (уровень по диапазонам баров к недельному RV)"),
}


def load_bars(t: str) -> pd.DataFrame:
    """Бары бумаги строго до 2022-01-01 (фильтр в чтении parquet); иначе отказ."""
    p = BARS / f"{t}.parquet"
    if "fwd" in str(p) or ".full." in p.name:
        raise RuntimeError("запрещённый путь")
    b = pd.read_parquet(p, filters=[("begin", "<", BAR_CUT)])
    if len(b) == 0 or b["begin"].max() >= BAR_CUT:
        raise RuntimeError(f"{t}: бары >= {BAR_CUT.date()}")
    return b.sort_values("begin").reset_index(drop=True)


def _sub30(p: np.ndarray) -> float:
    """Субвыборочная RV: p — лог-цены узлов (открытие + закрытия баров); шаг 3 бара, 3 сдвига, с краевыми кусками."""
    n = len(p) - 1
    out = []
    for o in range(3):
        g = np.unique(np.r_[0, np.arange(o if o else 3, n, 3), n])
        out.append(float((np.diff(p[g]) ** 2).sum()))
    return float(np.mean(out))


def day_table(b: pd.DataFrame, lead: int = 0) -> pd.DataFrame:
    """Таблица дней бумаги. lead=1 — МУТАНТ для самопроверки (признак дня d из баров дня d+1); в расчётах не используется."""
    day = b["begin"].dt.normalize().to_numpy()
    mins = (b["begin"].dt.hour * 60 + b["begin"].dt.minute).to_numpy()
    o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    vol, val = b["volume"].to_numpy(float), b["value"].to_numpy(float)
    lc = np.log(c)
    r_all = np.r_[np.nan, np.diff(lc)]  # доходность диссертации: close к close по всем барам подряд
    ud, st, cnt = np.unique(day, return_index=True, return_counts=True)
    rows = []
    for d0, a, n in zip(ud, st, cnt):
        sl = slice(a, a + n)
        m = (mins[sl] >= T_FROM) & (mins[sl] <= T_TO)
        rec = {"date": pd.Timestamp(d0), "K": int(m.sum()), "rv_all": float(np.nansum(r_all[sl] ** 2)),
               "vol": float(vol[sl].sum()), "val": float(val[sl].sum()), "c_last": float(c[a + n - 1]),
               "o_first": float(o[a]), "volm": float(vol[sl][m].sum()), "vole": float(vol[sl][mins[sl] > T_TO].sum())}
        if rec["K"] >= MIN_BARS:
            om, hm, lm, cm, vm = o[sl][m], h[sl][m], l[sl][m], c[sl][m], vol[sl][m]
            r = np.r_[np.log(cm[0] / om[0]), np.diff(np.log(cm))]
            r2 = r ** 2
            rvc = float(r2.sum())
            O, C, H, L = om[0], cm[-1], hm.max(), lm.min()
            mm = mins[sl][m]
            vs = float(vm.sum())
            rec.update(rvc=rvc, O=float(O), C=float(C),
                       pk=float(np.log(H / L) ** 2 / (4 * LN2)),
                       gk=float(0.5 * np.log(H / L) ** 2 - (2 * LN2 - 1) * np.log(C / O) ** 2),
                       rs=float(np.log(H / C) * np.log(H / O) + np.log(L / C) * np.log(L / O)),
                       rr=float((np.log(hm / lm) ** 2).sum() / (4 * LN2)),
                       rsp=float(r2[r > 0].sum()), rsn=float(r2[r < 0].sum()), r4=float((r ** 4).sum()),
                       rmax=float(r2.max()), fh=float(r2[mm <= 650].sum()), lh=float(r2[mm >= 1070].sum()),
                       ac1=float((r[1:] * r[:-1]).sum()), zero=float((r == 0).mean()),
                       rv30=_sub30(np.r_[np.log(om[0]), np.log(cm)]),
                       eve=float(np.nansum((r_all[sl][mins[sl] > T_TO]) ** 2)),
                       vfh=float(vm[mm <= 650].sum() / vs) if vs > 0 else np.nan,
                       vlh=float(vm[mm >= 1070].sum() / vs) if vs > 0 else np.nan,
                       vconc=float(len(vm) * (vm ** 2).sum() / vs ** 2) if vs > 0 else np.nan)
        rows.append(rec)
    t = pd.DataFrame(rows)
    ok = t["rvc"] > 0
    f = pd.DataFrame({"date": t["date"], "K": t["K"], "rv_all": t["rv_all"], "rvc": t["rvc"]})
    with np.errstate(divide="ignore", invalid="ignore"):
        f["f_pk"] = np.log(t["pk"] / t["rvc"])
        f["f_gk"] = np.where(t["gk"] > 0, np.log(t["gk"].clip(lower=1e-300) / t["rvc"]), np.nan)
        f["f_rs"] = t["rs"] / t["rvc"]
        f["f_rr"] = np.log(t["rr"] / t["rvc"])
        f["f_sj"] = (t["rsp"] - t["rsn"]) / t["rvc"]
        f["f_ret"] = np.log(t["C"] / t["O"]) / np.sqrt(t["rvc"])
        f["f_retd"] = np.log(t["c_last"] / t["c_last"].shift(1)) / np.sqrt(t["rv_all"])
        f["f_rq"] = 0.5 * np.log(t["K"] * t["r4"] / (3 * t["rvc"] ** 2))
        f["f_max"] = np.log(t["rmax"] / t["rvc"])
        f["f_tot"] = np.log(t["rv_all"] / t["rvc"])
        gap = np.log(t["o_first"] / t["c_last"].shift(1))
        f["f_gap"] = gap ** 2 / (gap ** 2 + t["rvc"])
        f["f_gaps"] = gap / np.sqrt(t["rvc"])
        f["f_eve"] = t["eve"] / t["rv_all"]
        f["f_fh"] = np.log(t["fh"] / t["rvc"] + 0.01)
        f["f_lh"] = np.log(t["lh"] / t["rvc"] + 0.01)
        for name, col, w in (("f_rvol", "vol", 20), ("f_rval", "val", 20), ("f_rvolm", "volm", 20), ("f_rvol5", "vol", 5), ("f_rvol60", "vol", 60)):
            med = t[col].where(t[col] > 0).rolling(w, min_periods=max(3, w // 2)).median().shift(1)
            f[name] = np.log(t[col].where(t[col] > 0) / med)
        liq = np.log(t["volm"].where(t["volm"] > 0) / t["rvc"])
        f["f_liq"] = liq - liq.rolling(20, min_periods=10).median().shift(1)
        f["f_vlh"] = np.log(t["vlh"] + 0.01)
        f["f_vfh"] = np.log(t["vfh"] + 0.01)
        f["f_veve"] = t["vole"] / t["vol"].where(t["vol"] > 0)
        f["f_vconc"] = np.log(t["vconc"])
        f["f_30"] = np.log(t["rv30"] / t["rvc"])
        f["f_ac1"] = t["ac1"] / t["rvc"]
        f["f_zero"] = t["zero"]
        rvw = t["rv_all"].rolling(5, min_periods=5).mean()
        f["f_rvc"] = np.log(t["rvc"] / rvw)
        f["f_rrl"] = np.log(t["rr"] / rvw)
        f["f_hq"] = f["f_rq"] * np.log(t["rv_all"] / rvw)
    f.loc[~ok.fillna(False), [c for c in f.columns if c.startswith("f_")]] = np.nan
    f = f.replace([np.inf, -np.inf], np.nan)
    if lead:
        fc = [c for c in f.columns if c.startswith("f_")]
        f[fc] = f[fc].shift(-lead)
    return f


def build(tickers=TICKERS, lead: int = 0) -> pd.DataFrame:
    parts = []
    for t in tickers:
        parts.append(day_table(load_bars(t), lead).assign(ticker=t))
    out = pd.concat(parts, ignore_index=True)
    if out["date"].max() > DEV_END:
        raise RuntimeError("дата признака > 2021-12-31")
    return out


def pit_probe(t: str = "SBER", lead: int = 0, n: int = 6) -> list:
    """Проба PIT: признак дня d, посчитанный по барам, обрезанным после дня d, равен признаку из полной таблицы.

    Возвращает список расхождений (пусто — честно). Для мутанта lead=1 список обязан быть непустым.
    """
    b = load_bars(t)
    full = day_table(b, lead).set_index("date")
    days = full.index[full["rvc"].notna()]
    pick = days[np.linspace(300, len(days) - 3, n).astype(int)]
    bad = []
    cols = [c for c in full.columns if c.startswith("f_")]
    for d in pick:
        cut = day_table(b[b["begin"] < d + pd.Timedelta(days=1)], lead).set_index("date")
        a, z = full.loc[d, cols].to_numpy(float), cut.loc[d, cols].to_numpy(float)
        if not np.array_equal(np.isnan(a), np.isnan(z)) or not np.allclose(np.nan_to_num(a), np.nan_to_num(z), rtol=0, atol=1e-12):
            bad.append(str(d.date()))
    return bad


def corrupt_probe(t: str = "SBER") -> bool:
    """Порча баров после дня d (цены ×1,5, объём ×7) не меняет признаки дней ≤ d."""
    b = load_bars(t)
    d = pd.Timestamp("2019-06-14")
    x = b.copy()
    m = x["begin"] >= d + pd.Timedelta(days=1)
    for k in ("open", "high", "low", "close"):
        x.loc[m, k] = x.loc[m, k] * 1.5
    x.loc[m, "volume"] = x.loc[m, "volume"] * 7
    a = day_table(b).set_index("date").loc[:d]
    z = day_table(x).set_index("date").loc[:d]
    return bool(np.allclose(a.to_numpy(float), z.to_numpy(float), rtol=0, atol=1e-12, equal_nan=True))
