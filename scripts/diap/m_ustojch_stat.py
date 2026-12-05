"""M7: показатели второго периода, хвоста, Шарп по годам, портфель без бумаги, бутстрап по дням, исполнение на d+1.
Все функции принимают таблицу позиций формата l7 (date, ticker, position, daily_gross_return) и ряд ставки; определения —
те же, что у меры: равные веса по всем бумагам таблицы (пропуск = 0), Шарп = mean(excess)·√252 / std(total, ddof=1),
комиссия оценки 0,05 % за сторону (l2_yadro.ticker_net)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import a_obshchee as A  # noqa: E402
import l2_yadro as Y  # noqa: E402
import m_otbor as M  # noqa: E402
import m_rezhim as R  # noqa: E402

GODA_PECHAT = list(Y.OOS_YEARS)
GODA_P2 = GODA_PECHAT + [A.HVOST_GOD]
ZERNO, POVTOROV, SREDNYAYA_DLINA, KUSOK = 20261205, 10000, 10, 2500
ZERNA_5 = tuple(ZERNO + i for i in range(5))  # зерно таблицы и четыре следующих: доля выше нуля не зависит от одного зерна
PRIMETKA_HVOST = "только смотреть; в выборе не участвует"
SQRT252 = np.sqrt(252.0)


def shest(z):
    return [float(z[k]) for k in M.POKAZ]


def stroka_perioda(frame, rf, konec, goda, celi_s, imya):
    """Шесть показателей, вход, мера стратегии и планка за период до `konec` (определения меры)."""
    z = R.pokazateli_perioda(frame, rf, konec, goda)
    otkl, m, planka = M.mera_strategii(shest(z), celi_s)
    d = frame[frame["date"] <= konec]
    return {"period": imya, "data_nachala": str(d["date"].min().date()), "data_konca": str(d["date"].max().date()),
            "dnej": int(d["date"].nunique()), **{k: z[k] for k in M.POKAZ}, "vhodov_vsego": z["vhodov_vsego"],
            "mera_strategii": m, "planka": planka}


def hvost(frame):
    """Хвост 05.01–03.02.2026 (только смотреть): торговая доходность за отрезок, %, — сумма по датам средней по бумагам чистой
    доходности (после комиссии), делитель — число бумаг; входы из нуля, дни в позиции (бумаго-дни), число торговавших бумаг."""
    d = Y.ticker_net(frame.sort_values(["ticker", "date"]).reset_index(drop=True))
    prev = d.groupby("ticker")["position"].shift(1)
    d["vhod"] = (d["position"] != 0) & (prev == 0)
    h = d[(d["date"] >= A.HVOST_NACHALO) & (d["date"] <= A.LAST)]
    n = d["ticker"].nunique()
    return {"data_nachala": str(h["date"].min().date()), "data_konca": str(h["date"].max().date()),
            "sessij": int(h["date"].nunique()), "dohodnost_torgovaya_pct": float(h["net"].sum() / n * 100.0),
            "vhodov": int(h["vhod"].sum()), "dnej_v_pozicii": int((h["position"] != 0).sum()),
            "bumag_torgovalo": int(h.groupby("ticker")["position"].apply(lambda x: (x != 0).any()).sum()),
            "pometka": PRIMETKA_HVOST}


def vhody_po_godam(d):
    """Входы из нуля по годам (первый бар бумаги не считается, как в l2_yadro.per_ticker_stats): Series год → число."""
    d = d.sort_values(["ticker", "date"])
    prev = d.groupby("ticker")["position"].shift(1)
    return ((d["position"] != 0) & (prev == 0)).groupby(d["date"].dt.year).sum()


def stroki_godov(d, rf):
    """Шарп портфеля (равные веса, ключевая ставка) по годам печати: срез года из ряда периода; число входов в году."""
    ew = A.portfel_ravnye(d, rf, GODA_PECHAT)
    vh = vhody_po_godam(d)
    rows = []
    for y in GODA_PECHAT:
        e = ew[ew.index.year == y]
        rows.append({"god": y, "dnej": len(e), "sharpe_ew": Y.metrics(e)["sharpe"] if len(e) > 1 else np.nan,
                     "vhodov_v_godu": int(vh.get(y, 0))})
    return rows


def portfel_bez(d, rf, bumaga, goda):
    """Портфель равных весов без одной бумаги: делитель — число оставшихся бумаг (16 из 17)."""
    return A.portfel_ravnye(d[d["ticker"] != bumaga], rf, goda)


def torgovali(d):
    """{бумага: были ли ненулевые позиции в таблице}: удаление бумаги без позиций лишь меняет делитель портфеля."""
    return {t: bool((g["position"] != 0).any()) for t, g in d.groupby("ticker")}


def stroki_bez_bumagi(d, rf):
    """Шарп портфеля без каждой бумаги по очереди + строка сводки. Прежние столбцы сводки (минимум, максимум, сколько выше нуля,
    из скольких) — по всем бумагам; справа — `torgovala` (да/нет) у бумаг и в сводке отдельно по торговавшим: минимум, максимум,
    сколько оставляют Шарп выше нуля, всего бумаг торговало."""
    torg = torgovali(d)
    rows = []
    for t in sorted(d["ticker"].unique()):
        rows.append({"tip": "bumaga", "bez_bumagi": t, "bumag_v_portfele": d["ticker"].nunique() - 1,
                     "sharpe_ew": Y.metrics(portfel_bez(d, rf, t, GODA_PECHAT))["sharpe"], "torgovala": "да" if torg[t] else "нет"})
    sh = np.array([r["sharpe_ew"] for r in rows])
    st = np.array([r["sharpe_ew"] for r in rows if r["torgovala"] == "да"])
    rows.append({"tip": "svodka", "bez_bumagi": "", "bumag_v_portfele": "", "sharpe_ew": np.nan, "sharpe_min": sh.min(),
                 "sharpe_max": sh.max(), "vyshe_nulya": int((sh > 0).sum()), "iz": len(sh),
                 "torg_sharpe_min": st.min() if len(st) else np.nan, "torg_sharpe_max": st.max() if len(st) else np.nan,
                 "torg_vyshe_nulya": int((st > 0).sum()), "bumag_torgovalo": len(st)})
    return rows


def sharpe_po_indeksam(excess, total, idx):
    """Шарп повторов: те же индексы дней `idx` (повторов × дней) для избыточной и полной доходности."""
    e, t = excess[idx], total[idx]
    s = t.std(axis=1, ddof=1)
    return np.where(s > 1e-12, e.mean(axis=1) * SQRT252 / np.where(s > 1e-12, s, 1.0), 0.0)


def indeksy_prostye(rng, n, k):
    return rng.integers(0, n, size=(k, n))


def indeksy_stacionarnye(rng, n, k, srednyaya):
    """Стационарный бутстрап (Политис–Романо): блок продолжается со следующего дня (по кругу) с вероятностью 1 − 1/srednyaya,
    иначе новый блок с равновероятного дня; средняя длина блока — srednyaya."""
    start = rng.integers(0, n, size=(k, n))
    novyj = rng.random((k, n)) < 1.0 / srednyaya
    novyj[:, 0] = True
    pos = np.arange(n)[None, :]
    last = np.maximum.accumulate(np.where(novyj, pos, 0), axis=1)
    return (np.take_along_axis(start, last, axis=1) + pos - last) % n


def butstrap(excess, total, metod, povtorov=POVTOROV, zerno=ZERNO, srednyaya=SREDNYAYA_DLINA):
    """Шарпы повторов бутстрапа по дням: metod = «stacionarnyj» (блоки со средней длиной srednyaya) или «prostoj» (по дням)."""
    rng = np.random.default_rng([zerno, 0 if metod == "stacionarnyj" else 1])
    n, sh = len(total), []
    for k in [min(KUSOK, povtorov - i) for i in range(0, povtorov, KUSOK)]:
        idx = indeksy_stacionarnye(rng, n, k, srednyaya) if metod == "stacionarnyj" else indeksy_prostye(rng, n, k)
        sh.append(sharpe_po_indeksam(excess, total, idx))
    return np.concatenate(sh)


def dolya_5_zeren(ex, tot, metod, povtorov, sh0, srednyaya=SREDNYAYA_DLINA):
    """Доля повторов с Шарпом выше нуля — среднее по пяти зёрнам ZERNA_5 (первое — зерно таблицы, его повторы `sh0` готовы)."""
    d = [float((sh0 > 0).mean())] + [float((butstrap(ex, tot, metod, povtorov, z, srednyaya) > 0).mean()) for z in ZERNA_5[1:]]
    return float(np.mean(d))


def stroki_butstrap(d, rf, povtorov=POVTOROV):
    """Две строки (стационарный со средней длиной блока 10 и простой по дням): исходный Шарп, медиана, 5-й и 95-й процентили,
    доля повторов с Шарпом выше нуля; зерно записано; справа — доля выше нуля как среднее по пяти зёрнам (число не зависит от одного)."""
    ew = A.portfel_ravnye(d, rf, GODA_PECHAT)
    ex, tot = ew["excess"].values, ew["portfolio_total"].values
    rows = []
    for metod, blok in (("stacionarnyj", SREDNYAYA_DLINA), ("prostoj", 1)):
        sh = butstrap(ex, tot, metod, povtorov)
        rows.append({"metod": metod, "srednyaya_dlina_bloka": blok, "povtorov": povtorov, "zerno": ZERNO,
                     "dnej": len(tot), "sharpe_ishodnyj": Y.metrics(ew)["sharpe"], "sharpe_mediana": float(np.median(sh)),
                     "sharpe_p05": float(np.percentile(sh, 5)), "sharpe_p95": float(np.percentile(sh, 95)),
                     "dolya_vyshe_nulya": float((sh > 0).mean()),
                     "dolya_vyshe_nulya_5_zeren": dolya_5_zeren(ex, tot, metod, povtorov, sh)})
    return rows


def sdvinut_pozicii(p):
    """Исполнение сигнала дня d по закрытию дня d+1: позиция[t] := позиция[t−1]; на первом баре — 0."""
    p = np.asarray(p)
    return np.concatenate([np.zeros(1, dtype=p.dtype), p[:-1]]) if len(p) else p.copy()


def itog_d_plyus_1(itog):
    """Позиции всех бумаг, сдвинутые на один бар позже (sdvinut_pozicii)."""
    return {t: (i0, sdvinut_pozicii(p)) for t, (i0, p) in itog.items()}


def tekst_tablicy(df):
    return A.tekst_csv(df)


CELYE = ("krug", "nomer", "dnej", "sessij", "vhodov_vsego", "vhodov", "vhodov_v_godu", "dnej_v_pozicii", "bumag_torgovalo",
         "bumag_v_portfele", "vyshe_nulya", "iz", "chislo_sdvigov", "chislo_bez_zameny", "povtorov", "zerno",
         "srednyaya_dlina_bloka", "torg_vyshe_nulya", "chislo_izmenivshih", "chislo_neizmenivshih", "sdelok")
# прежние столбцы таблиц (порядок до M8c): новые столбцы всегда справа от них, прежние не переименовываются и не двигаются
STARYE = {"bez_bumagi": ["tip", "bez_bumagi", "bumag_v_portfele", "sharpe_ew", "sharpe_min", "sharpe_max", "vyshe_nulya", "iz"],
          "sdvig": ["tip", "dolya_zamenennyh", "sharpe_ew", "dohodnost_pct", "ekspoziciya_pct", "sdelok_vhodov_v_god",
                    "prosadka_pct", "dolya_pribylnyh_dnej_pct", "vhodov_vsego", "stupen", "parametr", "napravlenie",
                    "chislo_sdvigov", "chislo_bez_zameny", "sharpe_mediana", "sharpe_min", "sharpe_max",
                    "dolya_sharpe_vyshe_nulya"]}


def kolonki(rows, pervye):
    """DataFrame из строк-словарей: столбцы `pervye` первыми, остальные — в порядке появления; целые столбцы — Int64 (пустые
    поля строк сводки не превращают их в дробные)."""
    df = pd.DataFrame(rows)
    df = df[[c for c in pervye if c in df.columns] + [c for c in df.columns if c not in pervye]]
    for c in CELYE:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    return df
