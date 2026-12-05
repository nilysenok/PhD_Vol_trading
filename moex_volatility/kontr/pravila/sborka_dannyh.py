"""Сборка данных по таймфреймам (K12): бары 10 мин, 1 ч, 4 ч, день для 17 бумаг и IMOEX, два физически отдельных набора.

python3 -m moex_volatility.kontr.pravila.sborka_dannyh            # собрать out/pravila/{razrabotka,vorota}/ и SHA256SUMS.txt
python3 -m moex_volatility.kontr.pravila.sborka_dannyh --proverit # 16 файлов, число строк, границы дат, хэши (ворота — без цен)
python3 -m moex_volatility.kontr.pravila.sborka_dannyh --sverki   # сверки раздела «разработка» для DANNYE.md (только <= 2021-12-30)

Источник 10 минут: data/iss_check/bars_10m_full (основная копия, чтение). День — дневной файл диссертации (эталон).
Данные >= 2026-03-02 не читаются: фильтр parquet при чтении режет всё с датой >= 2026-02-04 (бары 04.02–01.03.2026 никуда не входят).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as pads

from .. import dannye
from . import dannye_tf as T

OSNOVNAYA_KOPIYA = Path("/Users/nilysenok/Developer/PhD_Vol_trading")
AKCII_10M = OSNOVNAYA_KOPIYA / "data" / "iss_check" / "bars_10m_full"
INDEKS_10M = OSNOVNAYA_KOPIYA / "data" / "iss_check" / "index_10m" / "IMOEX.parquet"
CHASOVOJ = dannye.DATA / "data" / "ohlcv_hourly_full.parquet"
GRANICA = T.VOROTA_KONEC + pd.Timedelta(days=1)          # строго раньше: 2026-02-04
FAJLY = [f"{p}_{tf}.parquet" for p in ("bars", "indeks") for tf in T.TF]
STOLBCY = ["ticker"] + T.KOLONKI


def _chitat(path, kolonka, stolbcy):
    t = pads.dataset(str(path)).to_table(columns=[kolonka] + stolbcy, filter=pads.field(kolonka) < GRANICA.to_pydatetime())
    df = t.to_pandas().rename(columns={kolonka: "datetime"})
    df["datetime"] = pd.to_datetime(df["datetime"]).astype("datetime64[ns]")
    assert df["datetime"].max() < GRANICA, "в данных остались даты после границы"
    return df


def chitat_10m(path, kolonka="begin"):
    df = _chitat(path, kolonka, T.OHLCV)
    df["volume"] = df["volume"].astype("int64")
    assert not df["datetime"].duplicated().any(), f"дубликаты времени в {path}"
    return df.sort_values("datetime").reset_index(drop=True)


def chitat_dnevnoj(path, bumagi):
    df = _chitat(path, "date", ["ticker"] + T.OHLCV)
    df = df[df["ticker"].isin(bumagi)].copy()
    df["sessiya"] = "den"
    return df


def agregirovat_den(df, tf_den="den", tolko_osnovnaya=False):
    """10-минутные бары одной бумаги -> дневные бары (все сессии календарного дня или только основная)."""
    d = df.sort_values("datetime")
    if tolko_osnovnaya:
        d = d[T.sessiya(d["datetime"]) == "osnovnaya"]
    g = d.groupby(d["datetime"].dt.normalize())
    out = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"),
                volume=("volume", "sum")).rename_axis("datetime").reset_index()
    out["sessiya"] = tf_den
    return out[T.KOLONKI]


def sravnit_dni(a, b, porog=1e-3):
    """Сравнение двух рядов дневных баров одной бумаги по датам: число общих дней, только в a / только в b, расхождения."""
    j = a.set_index("datetime")[T.OHLCV].join(b.set_index("datetime")[T.OHLCV], how="outer", lsuffix="_a", rsuffix="_b")
    obshie = j.dropna()
    r = {"obshie": len(obshie), "tolko_a": int(j["open_b"].isna().sum()), "tolko_b": int(j["open_a"].isna().sum())}
    plohoj = pd.Series(False, index=obshie.index)
    for c in ("open", "high", "low", "close"):
        bad = np.abs(obshie[c + "_a"] / obshie[c + "_b"] - 1) > porog
        r[c] = int(bad.sum())
        plohoj |= bad
    r["volume"] = int((obshie["volume_a"] != obshie["volume_b"]).sum())
    r["lyuboe"] = int((plohoj | (obshie["volume_a"] != obshie["volume_b"])).sum())
    return r


def _do_dnya(df, chast):
    return df[df["datetime"].dt.normalize() <= T.KONEC[chast]]


def _zapisat(df, put):
    put.parent.mkdir(parents=True, exist_ok=True)
    df[STOLBCY].reset_index(drop=True).to_parquet(put, index=False)


def sobrat(out=None, akcii=AKCII_10M, indeks=INDEKS_10M, dnevnoj=dannye.CENY, bumagi=T.BUMAGI):
    """Собрать 16 файлов + 16 файлов ворот + SHA256SUMS.txt. Возвращает счётчики целостности (без цен)."""
    out = Path(out or T.KATALOG)
    kadry = {(p, tf): [] for p in ("bars", "indeks") for tf in T.TF}
    stat = {"anomalii_vremeni": 0, "dni_sverka": {}}
    dn = chitat_dnevnoj(dnevnoj, bumagi)
    sver_dni = {"razrabotka": [0, 0, 0], "vorota": [0, 0, 0]}   # сравнено, расхождений, дней только с одной стороны

    def obrabotat(d10, ticker, pref):
        m = d10["datetime"].dt.hour * 60 + d10["datetime"].dt.minute
        stat["anomalii_vremeni"] += int(((m < 6 * 60 + 50) | (m > 23 * 60 + 40)).sum())
        dev10 = _do_dnya(d10, "razrabotka")
        for tf in ("10m", "1h", "4h"):
            vse = T.agregirovat(d10, tf)
            if tf != "10m":   # бар не пересекает конец разработки: сборка по разработке = срез сборки по всем данным
                assert _do_dnya(vse, "razrabotka").reset_index(drop=True).equals(T.agregirovat(dev10, tf)), (ticker, tf)
            kadry[(pref, tf)].append(vse.assign(ticker=ticker))
        return agregirovat_den(d10)

    for tk in bumagi:
        den10 = obrabotat(chitat_10m(akcii / f"{tk}.parquet"), tk, "bars")
        ref = dn[dn["ticker"] == tk].drop(columns="ticker")
        kadry[("bars", "1d")].append(ref.assign(ticker=tk).sort_values("datetime"))
        for chast in ("razrabotka", "vorota"):    # целостность: день из 10 минут = дневной файл (счётчики, без цен)
            s = sravnit_dni(_do_dnya(den10, chast), _do_dnya(ref, chast), porog=1e-9)
            sver_dni[chast][0] += s["obshie"]
            sver_dni[chast][1] += s["lyuboe"]
            sver_dni[chast][2] += s["tolko_a"] + s["tolko_b"]
    i10 = chitat_10m(indeks)
    den_i = obrabotat(i10, T.INDEKS, "indeks")
    kadry[("indeks", "1d")].append(den_i.assign(ticker=T.INDEKS))
    stat["dni_sverka"] = sver_dni
    i = {t: n for n, t in enumerate(bumagi + [T.INDEKS])}
    for (pref, tf), lst in kadry.items():
        df = pd.concat(lst, ignore_index=True)
        df = df.sort_values(["ticker", "datetime"], key=lambda s: s.map(i) if s.name == "ticker" else s).reset_index(drop=True)
        _zapisat(_do_dnya(df, "vorota"), out / "vorota" / f"{pref}_{tf}.parquet")
        _zapisat(_do_dnya(df, "razrabotka"), out / "razrabotka" / f"{pref}_{tf}.parquet")
    zapisat_sums(out)
    return stat


def zapisat_sums(out):
    out = Path(out)
    strok = [f"{T.hash_fajla(out / c / f)}  {c}/{f}" for c in ("razrabotka", "vorota") for f in FAJLY]
    (out / "SHA256SUMS.txt").write_text("\n".join(strok) + "\n", encoding="utf-8")


def proverit(katalog=None):
    """16 файлов: строки, первая/последняя дата (читается только столбец datetime), границы, хэши. True, если всё в порядке."""
    katalog = Path(katalog or T.KATALOG)
    sums = katalog / "SHA256SUMS.txt"
    zapis = {ln.split("  ", 1)[1]: ln.split("  ", 1)[0] for ln in sums.read_text().splitlines()} if sums.exists() else {}
    ok = bool(zapis)
    n_est = 0
    for chast in ("razrabotka", "vorota"):
        for f in FAJLY:
            p = katalog / chast / f
            if not p.exists():
                print(f"НЕТ {chast}/{f}")
                ok = False
                continue
            n_est += 1
            t = pads.dataset(str(p)).to_table(columns=["datetime"]).to_pandas()["datetime"]
            granica_ok = t.dt.normalize().max() <= T.KONEC[chast]
            hash_ok = zapis.get(f"{chast}/{f}") == T.hash_fajla(p)
            ok &= bool(granica_ok and hash_ok)
            print(f"{chast}/{f}: строк {len(t)}; первая {t.min():%Y-%m-%d}; последняя {t.max():%Y-%m-%d}; "
                  f"граница {'да' if granica_ok else 'НЕТ'}; хэш {'да' if hash_ok else 'НЕТ'}")
    print(f"файлов {n_est} из {2 * len(FAJLY)}; итог: {'OK' if ok and n_est == 2 * len(FAJLY) else 'ОШИБКА'}")
    return ok and n_est == 2 * len(FAJLY)


def _tabl(df, indeks=True):
    """Markdown-таблица без tabulate."""
    d = df.reset_index() if indeks else df
    st = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    st += ["| " + " | ".join(str(x) for x in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(st)


def _hhmm(m):
    return f"{int(m) // 60:02d}:{int(m) % 60:02d}"


def _probegi(flag):
    """(число серий >= 3 повторов подряд, максимальное число повторов подряд) для булева ряда `flag`."""
    f = pd.Series(np.asarray(flag, dtype=bool))
    grp = (~f).cumsum()
    dl = f.groupby(grp).sum()
    return int((dl >= 3).sum()), int(dl.max()) if len(dl) else 0


def sverki(katalog=None, chasovoj=CHASOVOJ):
    """Сверки раздела «разработка» (читает только файлы разработки и часовой файл до 2022-01-01). Текст в Markdown."""
    katalog = Path(katalog or T.KATALOG)
    B = {tf: pd.read_parquet(katalog / "razrabotka" / f"bars_{tf}.parquet") for tf in T.TF}
    I = {tf: pd.read_parquet(katalog / "razrabotka" / f"indeks_{tf}.parquet") for tf in T.TF}
    for df in list(B.values()) + list(I.values()):
        T.proverit_granicu(df, "razrabotka")
    st = T.RAZRABOTKA_START
    L = []
    nazv = T.BUMAGI + [T.INDEKS]
    vse10 = pd.concat([B["10m"], I["10m"]], ignore_index=True)
    vse1d = pd.concat([B["1d"], I["1d"]], ignore_index=True)
    dev10, dev1d = vse10[vse10["datetime"] >= st], vse1d[vse1d["datetime"] >= st]

    L += ["### 1. Покрытие источника 10 минут", ""]
    g = vse10.groupby("ticker")
    cov = pd.DataFrame({"первая дата 10м": g["datetime"].min().dt.strftime("%Y-%m-%d"),
                        "баров 10м (по 30.12.2021)": g.size(),
                        "дней разработки 10м (с 27.03.2015)": dev10.groupby("ticker")["datetime"].apply(lambda s: s.dt.normalize().nunique()),
                        "дней в дневном файле (с 27.03.2015)": dev1d.groupby("ticker")["datetime"].nunique()}).reindex(nazv)
    L += [_tabl(cov.rename_axis("бумага")), ""]

    L += ["### 2. Сессии и число баров в день (10 минут, разработка с 27.03.2015)", ""]
    d = dev10.assign(den=dev10["datetime"].dt.normalize(), god=dev10["datetime"].dt.year,
                     m=dev10["datetime"].dt.hour * 60 + dev10["datetime"].dt.minute)
    c = d.groupby(["ticker", "den", "sessiya", "god"]).agg(n=("m", "size")).reset_index()
    s = c.groupby(["god", "sessiya"]).agg(sredn=("n", "mean"), mn=("n", "min"), mx=("n", "max"), tiker_dnej=("n", "size"))
    sber = c[c["ticker"] == "SBER"].groupby(["god", "sessiya"])["n"].mean()
    tod = d.groupby(["god", "sessiya"])["m"].agg(["min", "max"])
    t1 = pd.DataFrame({"баров/день, среднее по 17 бумагам+IMOEX": s["sredn"].round(1), "мин": s["mn"], "макс": s["mx"],
                       "SBER, среднее": sber.round(1), "тикеро-дней": s["tiker_dnej"],
                       "первый бар": tod["min"].map(_hhmm), "последний бар": tod["max"].map(_hhmm)})
    L += [_tabl(t1.rename_axis(["год", "сессия"])), ""]
    L += ["Баров 1 ч и 4 ч в день (SBER, среднее по дням с баром в сессии):", ""]
    kol = {}
    for tf in ("1h", "4h"):
        x = B[tf][(B[tf]["ticker"] == "SBER") & (B[tf]["datetime"] >= st)]
        cc = x.groupby([x["datetime"].dt.year.rename("god"), "sessiya", x["datetime"].dt.normalize().rename("den")]).size()
        kol[tf] = cc.groupby(["god", "sessiya"]).mean().round(1)
    L += [_tabl(pd.DataFrame(kol).rename_axis(["год", "сессия"])), ""]

    L +=["### 3. День из 10 минут против дневного файла диссертации (разработка с 27.03.2015; доля дней с расхождением > 0,1 %)", ""]
    for nm, tolko_osn in (("все сессии календарного дня", False), ("только основная сессия [09:50, 19:00)", True)):
        rows = []
        for tk in T.BUMAGI:
            a = agregirovat_den(B["10m"][B["10m"]["ticker"] == tk], tolko_osnovnaya=tolko_osn)
            ref = B["1d"][B["1d"]["ticker"] == tk]
            r = sravnit_dni(a[a["datetime"] >= st], ref[ref["datetime"] >= st])
            n = r["obshie"]
            rows.append({"бумага": tk, "общих дней": n, "только 10м": r["tolko_a"], "только дневной": r["tolko_b"],
                         "open, %": round(100 * r["open"] / n, 2), "high, %": round(100 * r["high"] / n, 2),
                         "low, %": round(100 * r["low"] / n, 2), "close, %": round(100 * r["close"] / n, 2),
                         "volume ≠, %": round(100 * r["volume"] / n, 2), "любой, %": round(100 * r["lyuboe"] / n, 2)})
        L += [f"**{nm}**", "", _tabl(pd.DataFrame(rows), indeks=False), ""]

    L += ["### 4. Час из 10 минут против часового файла диссертации (только основная сессия, с 27.03.2015)", ""]
    hf = pads.dataset(str(chasovoj)).to_table(filter=pads.field("datetime") < pd.Timestamp("2022-01-01").to_pydatetime()).to_pandas()
    hf["datetime"] = pd.to_datetime(hf["datetime"])
    mi = B["1h"][(B["1h"]["sessiya"] == "osnovnaya") & (B["1h"]["datetime"] >= st)]
    rows = []
    for tk in T.BUMAGI:
        a = mi[mi["ticker"] == tk].set_index("datetime")[T.OHLCV]
        b = hf[(hf["ticker"] == tk) & (hf["datetime"] >= st)].set_index("datetime")[T.OHLCV]
        j = a.join(b, how="outer", lsuffix="_a", rsuffix="_b")
        o = j.dropna()
        r = {"бумага": tk, "общих баров": len(o), "только 10м-сборка": int(j["open_b"].isna().sum()), "только час. файл": int(j["open_a"].isna().sum())}
        for cc in ("open", "high", "low", "close"):
            r[cc + ", %"] = round(100 * float((np.abs(o[cc + "_a"] / o[cc + "_b"] - 1) > 1e-3).mean()), 2)
        r["volume ≠, %"] = round(100 * float((o["volume_a"] != o["volume_b"]).mean()), 2)
        rows.append(r)
    L += [_tabl(pd.DataFrame(rows), indeks=False), ""]

    L += ["### 5. Пропуски, нулевой объём, целостность баров (разработка с 27.03.2015)", ""]
    kal = dev1d[dev1d["ticker"].isin(T.BUMAGI)].groupby("datetime")["ticker"].nunique()
    kal = kal[kal >= 9].index
    rows = []
    for tk in nazv:
        dd = dev1d[dev1d["ticker"] == tk]
        pervyj = dd["datetime"].min()
        bez = len(kal[(kal >= pervyj) & ~kal.isin(dd["datetime"])])
        r = {"бумага": tk, "дней в календаре": int((kal >= pervyj).sum()), "дней без дневного бара": bez}
        for tf in T.TF:
            x = (vse10 if tf == "10m" else pd.concat([B[tf], I[tf]]))
            x = x[(x["ticker"] == tk) & (x["datetime"] >= st)]
            r[f"объём 0, {tf}"] = int((x["volume"] == 0).sum())
        x = dev10[dev10["ticker"] == tk]
        r["битых OHLC 10м"] = int(((x["high"] < x[["open", "close", "low"]].max(axis=1)) | (x["low"] > x[["open", "close", "high"]].min(axis=1))).sum())
        rows.append(r)
    L += [_tabl(pd.DataFrame(rows), indeks=False), ""]

    L += ["### 6. Скачки цены закрытия день к дню > 25 % (разработка; признак сплита или консолидации)", ""]
    rows = []
    for tk in nazv:
        dd = vse1d[vse1d["ticker"] == tk].sort_values("datetime")
        rt = dd["close"] / dd["close"].shift() - 1
        vr = dd["volume"] / dd["volume"].shift()
        for ix in rt.index[rt.abs() > 0.25]:
            rows.append({"бумага": tk, "дата": f"{dd.loc[ix, 'datetime']:%Y-%m-%d}", "close_t/close_t-1": round(1 + rt[ix], 4),
                         "volume_t/volume_t-1": round(vr[ix], 2)})
    L += [_tabl(pd.DataFrame(rows), indeks=False) if rows else "Скачков > 25 % нет.", ""]

    L += ["### 7. Константа на отрезке длиннее одного бара (серия = не менее 3 повторов подряд; повтор = цена как у предыдущего)", ""]
    rows = []
    for tk in nazv:
        x = dev10[dev10["ticker"] == tk].sort_values("datetime")
        ploskij = (x["open"] == x["high"]) & (x["high"] == x["low"]) & (x["low"] == x["close"])
        odin = ploskij & ploskij.shift(fill_value=False) & (x["close"] == x["close"].shift())
        k10 = _probegi(odin.values)
        y = vse1d[vse1d["ticker"] == tk].sort_values("datetime")
        kd = _probegi((y["close"] == y["close"].shift()).values)
        rows.append({"бумага": tk, "10м: серий плоских баров с одной ценой": k10[0], "10м: макс. длина": k10[1],
                     "день: серий неизменной цены закрытия": kd[0], "день: макс. длина": kd[1]})   # длина — число повторов
    L += [_tabl(pd.DataFrame(rows), indeks=False), ""]
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--proverit", action="store_true")
    ap.add_argument("--sverki", action="store_true")
    a = ap.parse_args(argv)
    if a.proverit:
        raise SystemExit(0 if proverit(a.out) else 1)
    if a.sverki:
        print(sverki(a.out))
        raise SystemExit(0)
    stat = sobrat(a.out)
    s = stat["dni_sverka"]
    for nm, (n, bad, one) in (("разработка", s["razrabotka"]),
                              ("ворота без разработки", [x - y for x, y in zip(s["vorota"], s["razrabotka"])])):
        print(f"целостность, {nm}: день из 10 минут (все сессии) против дневного файла: сравнено {n}, "
              f"с расхождением > 1e-9: {bad}, дней только с одной стороны: {one}")
    print(f"баров вне 06:50–23:40: {stat['anomalii_vremeni']}")
    raise SystemExit(0 if proverit(a.out) else 1)


if __name__ == "__main__":
    main()
