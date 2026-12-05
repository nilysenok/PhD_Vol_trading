"""K12: сессии, сборка 1 ч и 4 ч из 10 минут на синтетике с известным ответом, границы дат файлов, мутант границы бара.
Без сети; настоящие файлы ворот не читаются."""
import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr.pravila import dannye_tf as T
from moex_volatility.kontr.pravila import sborka_dannyh as S


def den_osnovnoj(den="2020-03-02"):
    """Основная сессия: 54 бара с 09:50 по 18:40; бар i: open=100+i, high=101+i, low=99+i, close=100.5+i, volume=i+1."""
    i = np.arange(54)
    t = pd.Timestamp(den) + pd.Timedelta(hours=9, minutes=50) + pd.to_timedelta(10 * i, unit="m")
    return pd.DataFrame({"datetime": t, "open": 100.0 + i, "high": 101.0 + i, "low": 99.0 + i, "close": 100.5 + i,
                         "volume": (i + 1).astype("int64")})


def bary(den, nachalo, n, i0=0):
    """n баров по 10 минут с `nachalo` (часы, минуты); цены и объём как в `den_osnovnoj` с номера i0."""
    i = np.arange(n) + i0
    t = pd.Timestamp(den) + pd.Timedelta(hours=nachalo[0], minutes=nachalo[1]) + pd.to_timedelta(10 * np.arange(n), unit="m")
    return pd.DataFrame({"datetime": t, "open": 100.0 + i, "high": 101.0 + i, "low": 99.0 + i, "close": 100.5 + i,
                         "volume": (i + 1).astype("int64")})


def proverit_osnovnuyu(agregirovat):
    """Известный ответ: часы 10:00…18:00 и четырёхчасовые 10:00, 14:00, 18:00; бар 09:50 входит в первый бар."""
    h = agregirovat(den_osnovnoj(), "1h")
    assert h["datetime"].dt.strftime("%H:%M").tolist() == [f"{x}:00" for x in range(10, 19)]
    assert set(h["sessiya"]) == {"osnovnaya"}
    r = h.iloc[0]      # бары i = 0…6 (09:50 … 10:50)
    assert (r.open, r.high, r.low, r.close, r.volume) == (100.0, 107.0, 99.0, 106.5, 28)
    r = h.iloc[1]      # 11:00 … 11:50: i = 7…12
    assert (r.open, r.high, r.low, r.close, r.volume) == (107.0, 113.0, 106.0, 112.5, sum(range(8, 14)))
    r = h.iloc[-1]     # 18:00 … 18:40: i = 49…53 — неполный последний бар
    assert (r.open, r.high, r.low, r.close, r.volume) == (149.0, 154.0, 148.0, 153.5, sum(range(50, 55)))
    q = agregirovat(den_osnovnoj(), "4h")
    assert q["datetime"].dt.strftime("%H:%M").tolist() == ["10:00", "14:00", "18:00"]
    r = q.iloc[0]      # 09:50 … 13:50: i = 0…24
    assert (r.open, r.high, r.low, r.close, r.volume) == (100.0, 125.0, 99.0, 124.5, sum(range(1, 26)))
    r = q.iloc[1]      # 14:00 … 17:50: i = 25…48
    assert (r.open, r.high, r.low, r.close, r.volume) == (125.0, 149.0, 124.0, 148.5, sum(range(26, 50)))
    r = q.iloc[2]      # 18:00 … 18:40
    assert (r.open, r.high, r.low, r.close, r.volume) == (149.0, 154.0, 148.0, 153.5, sum(range(50, 55)))


def test_sessiya_granicy():
    t = pd.to_datetime(["2021-12-06 06:50", "2021-12-06 09:40", "2021-12-06 09:50", "2021-12-06 10:00", "2021-12-06 18:40",
                        "2021-12-06 18:50", "2021-12-06 19:00", "2021-12-06 23:40"])
    assert list(T.sessiya(t)) == ["utro", "utro", "osnovnaya", "osnovnaya", "osnovnaya", "osnovnaya", "vecher", "vecher"]


def test_sborka_1h_4h_izvestnyj_otvet():
    proverit_osnovnuyu(T.agregirovat)


def test_myutant_bar_vklyuchaet_sleduyushchuyu_desyatiminutku_pojman(monkeypatch):
    """Мутант: ячейка сетки сдвинута на 10 минут — бар 11:00 уходит в бар 10:00 (включена 10-минутка следующего бара)."""
    nastoyashchaya = T._nachalo_yachejki
    monkeypatch.setattr(T, "_nachalo_yachejki", lambda g, den, tf: nastoyashchaya(g - pd.Timedelta(minutes=10), den, tf))
    with pytest.raises(AssertionError):
        proverit_osnovnuyu(T.agregirovat)


def test_sessii_ne_smeshivayutsya_i_metki_unikalny():
    d = pd.concat([bary("2021-12-06", (6, 50), 18), bary("2021-12-06", (9, 50), 54), bary("2021-12-06", (19, 0), 29)],
                  ignore_index=True)
    h, q = T.agregirovat(d, "1h"), T.agregirovat(d, "4h")
    assert h["datetime"].is_unique and q["datetime"].is_unique
    f = lambda df, s: df[df["sessiya"] == s]["datetime"].dt.strftime("%H:%M").tolist()
    assert f(h, "utro") == ["06:50", "07:00", "08:00", "09:00"]
    assert f(h, "osnovnaya") == [f"{x}:00" for x in range(10, 19)]
    assert f(h, "vecher") == ["19:00", "20:00", "21:00", "22:00", "23:00"]
    assert f(q, "utro") == ["06:50"] and f(q, "osnovnaya") == ["10:00", "14:00", "18:00"] and f(q, "vecher") == ["19:00", "22:00"]
    for tf_df in (h, q):    # объём и число баров сохраняются
        assert tf_df["volume"].sum() == d["volume"].sum()
        assert (tf_df["high"].max(), tf_df["low"].min()) == (d["high"].max(), d["low"].min())
    # утренний 06:50 — один 10-минутный бар: часовой бар 06:50 состоит из него одного
    assert h.iloc[0]["volume"] == 1 and h.iloc[0]["open"] == 100.0 and h.iloc[0]["close"] == 100.5


def test_dva_dnya_ne_sklevayutsya():
    d = pd.concat([den_osnovnoj("2020-03-02"), den_osnovnoj("2020-03-03")], ignore_index=True)
    q = T.agregirovat(d, "4h")
    assert len(q) == 6 and q["datetime"].dt.normalize().nunique() == 2


# --- границы дат файлов -------------------------------------------------------------------------

def zapisat_istochnik(papka):
    """Синтетический источник: даты до, на и после границ (в том числе >= 2026-03-02, которых в реальных данных читать нельзя)."""
    dni = ["2021-12-29", "2021-12-30", "2022-01-03", "2026-02-02", "2026-02-03", "2026-02-04", "2026-03-02", "2026-03-03"]
    akcii = papka / "akcii"
    akcii.mkdir()
    daily = []
    for k, tk in enumerate(["AAA", "BBB"]):
        d10 = pd.concat([den_osnovnoj(x).assign(close=lambda f: f["close"] + k) for x in dni], ignore_index=True)
        out = d10.rename(columns={"datetime": "begin"}).assign(value=1.0)
        out["begin"] = out["begin"].astype("datetime64[ms]")
        out.to_parquet(akcii / f"{tk}.parquet", index=False)
        day = S.agregirovat_den(d10).rename(columns={"datetime": "date"}).drop(columns="sessiya")
        daily.append(day.assign(ticker=tk))
    pd.concat(daily).to_parquet(papka / "dnevnoj.parquet", index=False)
    ind = pd.concat([den_osnovnoj(x) for x in dni], ignore_index=True).rename(columns={"datetime": "begin"}).assign(value=1.0)
    ind["begin"] = ind["begin"].astype("datetime64[ms]")
    ind.to_parquet(papka / "IMOEX.parquet", index=False)
    return akcii, papka / "IMOEX.parquet", papka / "dnevnoj.parquet"


@pytest.fixture(scope="module")
def sborka(tmp_path_factory):
    p = tmp_path_factory.mktemp("sborka")
    akcii, ind, dnev = zapisat_istochnik(p)
    out = p / "out"
    stat = S.sobrat(out, akcii=akcii, indeks=ind, dnevnoj=dnev, bumagi=["AAA", "BBB"])
    return out, stat


def test_granicy_dat_razrabotki_i_vorot(sborka):
    out, _ = sborka
    for pref in ("bars", "indeks"):
        for tf in T.TF:
            dev = pd.read_parquet(out / "razrabotka" / f"{pref}_{tf}.parquet")
            vor = pd.read_parquet(out / "vorota" / f"{pref}_{tf}.parquet")
            assert dev["datetime"].max() < pd.Timestamp("2021-12-31"), (pref, tf)
            assert vor["datetime"].max() < pd.Timestamp("2026-02-04"), (pref, tf)
            assert vor["datetime"].max() >= pd.Timestamp("2026-02-03"), (pref, tf)
            assert (vor["datetime"].dt.normalize() >= pd.Timestamp("2022-01-03")).any()
            assert len(dev) < len(vor)
    assert S.proverit(out)


def test_ne_chitaet_posle_granicy_i_vorota_otdelny(sborka):
    out, stat = sborka
    vor = pd.read_parquet(out / "vorota" / "bars_1d.parquet")
    assert not (vor["datetime"] >= pd.Timestamp("2026-02-04")).any()
    assert stat["dni_sverka"]["razrabotka"][:2] == [4, 0]          # 2 бумаги × 2 дня; расхождений нет
    dev = pd.read_parquet(out / "razrabotka" / "bars_10m.parquet")
    assert not (dev["datetime"] >= pd.Timestamp("2022-01-01")).any()


def test_zagruzchik_razrabotki_proveryaet_granicu(sborka, tmp_path):
    out, _ = sborka
    d = T.zagruzit("1h", "razrabotka", katalog=out)
    assert list(d) == ["AAA", "BBB"] and "ticker" not in d["AAA"].columns
    assert d["AAA"]["datetime"].max() < pd.Timestamp("2021-12-31")
    assert T.zagruzit_indeks("1d", "razrabotka", katalog=out)["datetime"].max() < pd.Timestamp("2021-12-31")
    # файл «разработки» с баром после границы: загрузка падает громко
    (tmp_path / "razrabotka").mkdir()
    plohoj = pd.concat([T.agregirovat(den_osnovnoj("2021-12-30"), "10m"), T.agregirovat(den_osnovnoj("2022-01-03"), "10m")])
    plohoj.assign(ticker="AAA")[S.STOLBCY].to_parquet(tmp_path / "razrabotka" / "bars_10m.parquet", index=False)
    with pytest.raises(AssertionError):
        T.zagruzit("10m", "razrabotka", katalog=tmp_path)


def proverit_chtenie(akcii, ind, dnev):
    """Чтение источников режет всё с датой >= 2026-02-04 до любой другой операции."""
    for d in (S.chitat_10m(akcii / "AAA.parquet"), S.chitat_10m(ind), S.chitat_dnevnoj(dnev, ["AAA", "BBB"])):
        assert d["datetime"].max() < pd.Timestamp("2026-02-04")
        assert d["datetime"].max() >= pd.Timestamp("2026-02-03")


def test_chtenie_rezhet_granicu(tmp_path):
    proverit_chtenie(*zapisat_istochnik(tmp_path))


def test_myutant_chtenie_bez_obrezki_granicy_lovitsya(tmp_path, monkeypatch):
    """Мутант: граница чтения отодвинута на 04.03.2026 — бары 02–03.03.2026 читаются; проверка чтения это ловит."""
    istochnik = zapisat_istochnik(tmp_path)
    monkeypatch.setattr(S, "GRANICA", pd.Timestamp("2026-03-04"))
    with pytest.raises(AssertionError):
        proverit_chtenie(*istochnik)


def test_razrabotka_realnye_fajly_esli_est():
    """Настоящие файлы разработки (если собраны): нет дат > 2021-12-30 и 17 бумаг + индекс; ворота не читаются."""
    p = T.KATALOG / "razrabotka" / "bars_1d.parquet"
    if not p.exists():
        pytest.skip("файлы разработки не собраны")
    d = T.zagruzit("1d")
    assert list(d) == T.BUMAGI
    assert max(x["datetime"].max() for x in d.values()) <= T.RAZRABOTKA_KONEC
    assert T.zagruzit_indeks("1d")["datetime"].max() <= T.RAZRABOTKA_KONEC
