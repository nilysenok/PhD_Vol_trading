"""Ц3, Т3.10: сквозной тест на настоящих модулях Ц1 и Ц2 и синтетическом рынке через `puti` (настоящие файлы данных не читаются):
`--run` → пропуск → `--vorota` → `--otchet` → `--check`; порча сырых баров после T не меняет позиций до T; сделки идут по открытию бара,
а не по цене бара сигнала; замок записан до чтения данных; процессов счёта не больше трёх."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c as C  # noqa: E402
import c_dannye as D  # noqa: E402
import c_dvizhok as DV  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_vorota as VO  # noqa: E402

TS = pd.Timestamp
KONEC_SINT = TS("2026-02-03")
OPISANIYA = [{"strategiya": "S5", "urovni": ["S1", "P", "R1"], "podtverzhdenie": False}, {"strategiya": "S5", "rezhim": "proboj", "storony": "long"},
             {"strategiya": "S6", "otkl_atr": 0.3}, {"strategiya": "S6", "otkl_atr": 0.3, "rezhim": "proboj", "vwap": "ned"}]


def _dni():
    """Каждый второй будний день 2014-12-01 … 03.02.2026 без 31.12.2021 (каждый день — девять часовых баров 10…18)."""
    d = pd.bdate_range("2014-12-01", "2026-02-03")[::2]
    return d[d != TS("2021-12-31")]


def _bary(porcha_s=None, seed=7):
    """Длинная таблица часовых баров 17 бумаг: случайное блуждание. `porcha_s` — бары с этого момента заменяются другим блужданием."""
    rng = np.random.RandomState(seed)
    dni = _dni()
    chasy = np.arange(10, 19)
    vr = (dni.to_numpy()[:, None] + (chasy * 3600 * 10 ** 9).astype("timedelta64[ns]")[None, :]).ravel()
    n, chasti = len(vr), []
    for i, tk in enumerate(D.BUMAGI):
        ret = rng.normal(0, 0.004, n) + 0.0002 * np.sin(np.arange(n) / 40.0 + i)
        c = 100 * np.exp(np.cumsum(ret))
        o = np.r_[c[0], c[:-1]] * np.exp(rng.normal(0, 0.001, n))
        h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.002, n)))
        lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.002, n)))
        v = rng.randint(1000, 5000, n).astype("float64")
        if porcha_s is not None:
            m, rp = vr >= np.datetime64(porcha_s), np.random.RandomState(100 + i)   # порча — отдельным генератором: ряд до T тот же
            k = int(m.sum())
            o[m], c[m], h[m], lo[m] = o[m] * rp.uniform(0.7, 1.4, k), c[m] * rp.uniform(0.7, 1.4, k), h[m] * 1.5, lo[m] * 0.6
            v[m] = v[m] * rp.uniform(0.1, 9.0, k)
        chasti.append(pd.DataFrame({"ticker": tk, "datetime": vr, "open": o, "high": np.maximum.reduce([o, c, h]),
                                    "low": np.minimum.reduce([o, c, lo]), "close": c, "volume": v}))
    return pd.concat(chasti, ignore_index=True)


def sintez_puti(papka, porcha_s=None):
    """Файлы-подмены (путей `c_dannye.PUTI`): бары, IMOEX (с хвостом после границы), ставки, ряд диссертации."""
    papka.mkdir(parents=True, exist_ok=True)
    _bary(porcha_s).to_parquet(papka / "h1.parquet")
    dni = _dni()
    im = pd.DataFrame({"begin": dni + pd.Timedelta(hours=10), "close": 1000 + np.cumsum(np.random.RandomState(3).normal(0, 5, len(dni)))})
    hvost = pd.DataFrame({"begin": pd.to_datetime(["2026-02-10 10:00", "2026-02-11 10:00"]), "close": [1.0, 1.0]})
    pd.concat([im, hvost], ignore_index=True).to_parquet(papka / "imoex.parquet")
    (papka / "stavka.csv").write_text("data_vstupleniya,stavka_pct,istochnik\n2017-12-18,7.75,t\n2019-06-17,7.5,t\n2022-02-28,20.0,t\n2025-10-24,16.5,t\n",
                                      encoding="utf-8")
    pd.DataFrame({"date": pd.to_datetime(["2013-09-13", "2014-12-01", "2016-06-14"]), "value": [5.5, 9.5, 11.0], "ticker": "KR"}).to_parquet(papka / "cbr.parquet")
    d = pd.bdate_range("2022-01-03", "2025-12-30")
    pd.DataFrame({"date": d, "rf_daily": 0.13 / 365, "variant": "S5_A_inst"}).to_parquet(papka / "msp.parquet")
    (papka / "m10").mkdir(exist_ok=True)
    return {"H1": papka / "h1.parquet", "M10": papka / "m10", "imoex": papka / "imoex.parquet", "stavka": papka / "stavka.csv",
            "stavka_cbr": papka / "cbr.parquet", "msp": papka / "msp.parquet", "kesh": papka / "kesh"}


@pytest.fixture(scope="module")
def mir(tmp_path_factory):
    """Синтетический мир модуля: файлы, карточка, прогретое ядро счёта (numba компилируется один раз)."""
    k = tmp_path_factory.mktemp("integr")
    mp = pytest.MonkeyPatch()
    for imya in ("c_signaly", "c_ispolnenie", "c_variant"):          # соседний тест мог оставить в sys.modules подмены: берём настоящие файлы
        mp.delitem(sys.modules, imya, raising=False)
    puti = sintez_puti(k / "dannye")
    kd = k / "kart"
    kd.mkdir()
    kart = {"v": 1, "kartochka": "C7", "krug": 7, "dopusk": [["R_vhodov", ">", 0]], "luchshij": {"po": "R_mera", "napravlenie": "min"},
            "varianty": [{"nomer": i + 1, "opisanie": o} for i, o in enumerate(OPISANIYA)]}
    (kd / "C7_varianty.json").write_text(json.dumps(kart), encoding="utf-8")
    r = D.zagruzit("razrabotka", "H1", kesh=False, puti=puti)
    DV.poschitat(r, OPISANIYA[0])
    yield {"puti": puti, "kd": kd, "cel": k / "cel", "kart": kart, "papka": k}
    mp.undo()


def test_porcha_posle_T_ne_menyaet_pozicii_do_T(mir):
    """Т3.10: порча всех сырых баров (цены, объёмы) с момента T — позиции баров до T и строки дней раньше дня T прежние."""
    T = TS("2019-06-03 12:00")
    puti2 = sintez_puti(mir["papka"] / "porcha", porcha_s=T)
    r1, r2 = (D.zagruzit("razrabotka", "H1", kesh=False, puti=p) for p in (mir["puti"], puti2))
    for op in OPISANIYA:
        a, b = (DV.poschitat(r, op, s_poziciyami=True) for r in (r1, r2))
        pa, pb = a["pozicii"], b["pozicii"]
        assert len(pa) == len(pb) and (pa["vremya"] == pb["vremya"]).all()
        do = pa["vremya"] < T
        assert do.sum() > 1000 and np.array_equal(pa["poz"].to_numpy()[do], pb["poz"].to_numpy()[do])
        da, db = a["dni"], b["dni"]
        m = da["den"] < T.normalize()
        pd.testing.assert_frame_equal(da[m].reset_index(drop=True), db[db["den"] < T.normalize()].reset_index(drop=True))
        assert not np.array_equal(pa["poz"].to_numpy(), pb["poz"].to_numpy()) or len(a["sdelki"]) == 0   # порча на деле меняет позиции после T


def test_ispolnenie_po_otkrytiyu_baru_a_ne_po_baru_signala(mir):
    """Каждая сделка открыта по `open` своего бара (начало `vhod`) — не по закрытию предыдущего бара и не внутри бара сигнала."""
    r = D.zagruzit("razrabotka", "H1", kesh=False, puti=mir["puti"])
    vsego = 0
    for op in OPISANIYA:
        rez = DV.poschitat(r, op)
        for _, s in rez["sdelki"].iterrows():
            b = r["bary"][s["ticker"]]
            i = int(np.searchsorted(b["vremya"].to_numpy(), np.datetime64(s["vhod"])))
            assert b["vremya"].iloc[i] == s["vhod"] and i > 0                      # перед баром входа есть бар сигнала
            assert s["cena_vhoda"] == pytest.approx(b["open"].iloc[i], rel=1e-12)
            vsego += 1
            assert s["cena_vhoda"] != b["close"].iloc[i]                             # и не по закрытию бара входа (не «внутри бара»)
    assert vsego >= 50                                                              # на синтетике сделки есть, проверка не пустая


def test_skvoznoj_run_propusk_vorota_otchet_check(mir, monkeypatch, capsys):
    cel, kw = mir["cel"], {"puti": mir["puti"], "papka_kart": mir["kd"]}
    pool = []
    import concurrent.futures as cf
    nastoyashchij = cf.ProcessPoolExecutor

    class Pul(nastoyashchij):
        def __init__(self, max_workers=None, *a, **k):
            pool.append(max_workers)
            super().__init__(max_workers, *a, **k)
    monkeypatch.setattr(cf, "ProcessPoolExecutor", Pul)
    assert C.main(["--run", "C7", "--processov", "10"], papka=cel, **kw) == 0
    assert pool == [3] and "дописано строк реестра: 4 [1, 2, 3, 4]" in capsys.readouterr().out      # не больше трёх процессов
    r = RE.chitat(cel)
    assert [x["nomer_v_kartochke"] for x in r] == ["1", "2", "3", "4"] and RE.proverit_pechat(cel) == []
    for x in r:
        assert int(x["R_n_dnej"]) == int(((_dni() >= TS("2015-01-01")) & (_dni() <= TS("2021-12-30"))).sum()) and int(x["R1_n_dnej"]) < int(x["R_n_dnej"])
        assert x["sha_koda"] == D.sha_koda() and x["pustoj"] in ("0", "1") and x["dopushchen"] in ("0", "1")
    assert C.main(["--run", "C7"], papka=cel, **kw) == 0 and "дописано строк реестра: 0" in capsys.readouterr().out   # повтор — пропуск
    assert C.main(["--check"], papka=cel, **kw) == 0
    # пропуск дирижёра и открытие первых строк S5 и S6
    zamok_pri_chtenii, nastoyashchij_zagruzit = [], D.zagruzit

    def zagruzit(rezhim="razrabotka", tf="H1", kesh=True, puti=None, bumagi=None):
        if rezhim == "proverka":
            zamok_pri_chtenii.append(RE.chitat_csv(VO.put_zamka(cel)))
        return nastoyashchij_zagruzit(rezhim, tf, kesh, puti, bumagi)
    monkeypatch.setattr(D, "zagruzit", zagruzit)
    with open(VO.put_propuskov(cel), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["v", "data", "nomer", "strategiya", "hash", "sha_koda", "proveril"])
        for x in (r[0], r[2]):
            w.writerow([1, "2026-12-07", x["nomer"], x["strategiya"], x["hash"], x["sha_koda"], "proveryayushchiy"])
    assert C.main(["--vorota", "1"], papka=cel, puti=mir["puti"]) == 0 and C.main(["--vorota", "3"], papka=cel, puti=mir["puti"]) == 0
    assert [len(z) for z in zamok_pri_chtenii] == [1, 2]                              # замок записан до чтения данных проверки
    v = RE.chitat_csv(VO.put_vorot(cel))
    assert [x["sverka_R"] for x in v] == ["1", "1"]                                   # R открытия = R реестра: нет заглядывания вперёд
    assert int(v[0]["V_n_dnej"]) == int(((_dni() >= TS("2022-01-01")) & (_dni() <= KONEC_SINT)).sum())
    # Ц5а, К1: ряд ставки диссертации взят из подмены (`msp` синтетики: 13 %), а не из настоящего ряда печати 2022–2025
    import c_pokazateli as PK  # noqa: E402
    dni_otk = pd.read_parquet(cel / "vorota" / "1" / "dni.parquet")
    ryad = D.stavka("proverka", "dissertacii", puti=mir["puti"])
    assert ryad.loc[TS("2023-05-03")] == pytest.approx(0.13) and float(v[0]["V_sharpe_ew_ryad_dissertacii"]) == pytest.approx(
        PK.pokazateli(dni_otk, ryad, D.OKNA["V"], D.BUMAGI)["sharpe_ew"], abs=1e-6)
    assert C.main(["--vorota", "1"], papka=cel, puti=mir["puti"]) == 2                # повтор отказан
    capsys.readouterr()
    assert C.main(["--otchet"], papka=cel, **kw) == 0
    t = capsys.readouterr().out
    assert max(len(s) for s in t.split("\n")) <= 60 and "Открытий: S5 1, S6 1" in t and "  S5: этап «Ц» 2; до этапа «Ц» 62; просмотры 0 = 64" in t
    assert (cel / "otchet.md").exists()
    assert C.main(["--check"], papka=cel, **kw) == 0
    out = capsys.readouterr().out
    assert "ворота: согласованы" in out and "сверено 4" in out
