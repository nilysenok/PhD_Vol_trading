"""Ц2б: `poschitat` (c_dvizhok) — порядок сборки vybor → dopusk_bumagi → top_n, склейка кандидатов, Т2.5 (нет заглядывания).

Два режима соседей: «podmena» — простые эталонные подмены `c_signaly.sobytiya` и `c_ispolnenie.pozicii/v_dni` (контракт стыков 18–19
и `zadaniya/C1_C2_C3_dvizhok.md`; ниже, ≈100 строк, без numba), «nastoyashchie» — настоящие модули Ц2а и рынок `c_dannye.sobrat_rynok`
(если их файлов ещё нет — пропуск, лист сдаётся как «передача»). Данные — только синтетика; в сеть и к файлам проверки тест не ходит.
Каталог модулей можно подменить переменной окружения C_DIAP_SKRIPTY (прогон подложенных ошибок).
"""
import importlib
import os
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import c_dvizhok as D  # noqa: E402
import c_otbor as O  # noqa: E402
import c_variant as V  # noqa: E402

BUMAGI = "AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR".split()


# ---------- подмены соседей (эталонный медленный счёт) ----------

def _net_bar(b, poz, kom=0.0005):
    o, c = b["open"].to_numpy(), b["close"].to_numpy()
    pp = np.r_[0.0, poz[:-1]]
    gap = np.log(o / np.r_[o[0], c[:-1]])
    return pp * gap + poz * np.log(c / o) - kom * np.abs(poz - pp), kom * np.abs(poz - pp)


def _v_dni(bary, poz, komissiya=0.0005):
    net, kom = _net_bar(bary, poz, komissiya)
    pp = np.r_[0.0, poz[:-1]]
    df = pd.DataFrame({"den": bary["den"].to_numpy(), "net": net, "kom": kom, "ap": np.abs(poz),
                       "vh": ((poz != 0) & (pp == 0)).astype(float), "ob": np.abs(poz - pp)})
    g = df.groupby("den", sort=True)
    res = pd.DataFrame({"net": g["net"].sum(), "eksp": g["ap"].mean(), "vhody": g["vh"].sum().astype("int64"),
                        "oborot": g["ob"].sum(), "komissiya": g["kom"].sum()})
    pervyj = np.flatnonzero(np.r_[True, df["den"].to_numpy()[1:] != df["den"].to_numpy()[:-1]])
    res["eksp"] = np.maximum(res["eksp"].to_numpy(), np.abs(np.r_[0.0, poz][pervyj]))
    return res.reset_index()


def _sobytiya(bary, op):
    r = bary["close"].to_numpy() / bary["open"].to_numpy() - 1.0
    k = 0.027 * op["otkl_atr"]
    napr = np.where(r < -k, 1, np.where(r > k, -1, 0)).astype(np.int8)
    if op["storony"] == "long":
        napr = np.where(napr < 0, 0, napr).astype(np.int8)
    return {"napr": napr, "sila": np.abs(r) * (napr != 0), "i_urovnya": np.full(len(r), -1, dtype=np.int8)}


def _pozicii(rynok, op, sob, zapret=None, granicy=None):
    bary, bumagi = rynok["bary"], list(rynok["bumagi"])
    ves = 17.0 / op["top_n"] if op["ves"] == "1/N" else 1.0
    n = {t: len(bary[t]) for t in bumagi}
    den = {t: bary[t]["den"].to_numpy() for t in bumagi}
    ryad = {t: dict(zip(bary[t]["i_setki"].tolist(), range(n[t]))) for t in bumagi}
    poz, cur, st, meta = {t: np.zeros(n[t]) for t in bumagi}, {t: 0.0 for t in bumagi}, {}, []

    def pozdno(t, r):  # исполнение на r+1 было бы на последнем баре дня или позже
        return r + 2 >= n[t] or den[t][r + 1] != den[t][r] or den[t][r + 2] != den[t][r]

    for g in range(len(rynok["setka"])):
        rows = {t: ryad[t][g] for t in bumagi if g in ryad[t]}
        for t, r in rows.items():
            poz[t][r] = cur[t]
        zakryto = set()
        for t, r in rows.items():
            if cur[t] == 0 or r + 1 >= n[t]:
                continue
            st[t]["nb"] += 1
            if granicy is not None and granicy[t][r]:
                pr = "period"
            elif op["maks_barov"] and st[t]["nb"] >= op["maks_barov"]:
                pr = "maks_barov"
            elif not op["perenos"] and pozdno(t, r):
                pr = "vremya"
            else:
                continue
            meta.append(dict(st[t], t=t, vyhod=r + 1, prichina=pr))
            cur[t] = 0.0
            zakryto.add(t)
        kand = []
        for t, r in rows.items():
            if cur[t] != 0 or t in zakryto or sob[t]["napr"][r] == 0 or r + 1 >= n[t]:
                continue
            if (zapret and zapret.get(t) is not None and zapret[t][r]) or (granicy is not None and granicy[t][r]):
                continue
            if not op["perenos"] and pozdno(t, r):
                continue
            kand.append((-sob[t]["sila"][r], t, r, int(sob[t]["napr"][r])))
        kand.sort()
        if op["top_n"]:
            kand = kand[: max(op["top_n"] - sum(1 for t in bumagi if cur[t] != 0), 0)]
        for _, t, r, d in kand:
            cur[t] = d * ves
            st[t] = {"vhod": r + 1, "nb": 0, "storona": d, "ves": abs(ves)}
        assert sum(abs(v) for v in cur.values()) <= 17 + 1e-9, "плечо"
    for t in bumagi:
        if cur[t] != 0:
            meta.append(dict(st[t], t=t, vyhod=None, prichina="otkryta"))
    return poz, _sdelki(bary, poz, meta)


def _sdelki(bary, poz, meta):
    kol = ["ticker", "vhod", "vyhod", "storona", "ves", "cena_vhoda", "cena_vyhoda", "barov", "rezultat", "prichina"]
    strok = []
    for m in meta:
        b, t = bary[m["t"]], m["t"]
        net, _ = _net_bar(b, poz[t])
        k1 = len(b) - 1 if m["vyhod"] is None else m["vyhod"]
        strok.append([t, b["vremya"][m["vhod"]], pd.NaT if m["vyhod"] is None else b["vremya"][m["vyhod"]],
                      "long" if m["storona"] > 0 else "short", m["ves"], b["open"][m["vhod"]],
                      np.nan if m["vyhod"] is None else b["open"][m["vyhod"]], k1 - m["vhod"] + 1,
                      float(net[m["vhod"] : k1 + 1].sum()), m["prichina"]])
    df = pd.DataFrame(strok, columns=kol)
    df["vhod"], df["vyhod"] = pd.to_datetime(df["vhod"]), pd.to_datetime(df["vyhod"])
    return df


PODMENA = {"c_signaly": types.SimpleNamespace(sobytiya=_sobytiya),
           "c_ispolnenie": types.SimpleNamespace(pozicii=_pozicii, v_dni=_v_dni)}


# ---------- синтетический рынок ----------

def _bary(seed, ndnej=160):
    rng = np.random.default_rng(seed)
    chasy = pd.timedelta_range("10:00:00", "18:00:00", freq="1h")
    vremena = pd.DatetimeIndex([d + h for d in pd.bdate_range("2021-01-04", periods=ndnej) for h in chasy])
    chasti = []
    for t in BUMAGI:
        o = 100 * np.exp(np.cumsum(rng.normal(0, 0.004, len(vremena))))
        c = o * np.exp(rng.normal(0, 0.004, len(vremena)))
        o = np.r_[o[0], c[:-1]] * np.exp(rng.normal(0, 0.001, len(vremena)))
        chasti.append(pd.DataFrame({"ticker": t, "vremya": vremena, "open": o, "high": np.maximum(o, c) * 1.001,
                                    "low": np.minimum(o, c) * 0.999, "close": c, "volume": rng.integers(100, 1000, len(vremena)).astype(float)}))
    return pd.concat(chasti, ignore_index=True)


def _rynok_ruchnoj(bary_long, tf="H1"):
    b = bary_long.assign(den=bary_long["vremya"].dt.normalize()).sort_values(["ticker", "vremya"], kind="mergesort")
    setka, dni = pd.DatetimeIndex(np.unique(b["vremya"])), pd.DatetimeIndex(np.unique(b["den"]))
    bary = {}
    for t, x in b.groupby("ticker"):
        x = x.drop(columns="ticker").reset_index(drop=True)
        x["i_setki"], x["i_dnya"] = setka.searchsorted(x["vremya"]), dni.searchsorted(x["den"])
        bary[t] = x
    return {"v": 1, "rezhim": "razrabotka", "tf": tf, "konec": dni[-1], "bumagi": sorted(bary), "bary": bary, "setka": setka,
            "dni": dni, "stavka": pd.Series(0.07, index=dni), "klyuch": "k" + str(len(b))}


def _rynok_nastoyashchij(bary_long, tf="H1"):
    import c_dannye as C
    dni = pd.DatetimeIndex(np.unique(bary_long["vremya"].dt.normalize()))
    imoex = pd.Series(np.linspace(2500, 3000, len(dni)) * (1 + 0.01 * np.sin(np.arange(len(dni)))), index=dni)
    imoex[dni >= dni[len(dni) // 2]] *= 1.01  # чтобы порча после T была и в индексе
    stavka = pd.Series(0.07, index=pd.date_range(dni[0] - pd.Timedelta(days=40), dni[-1]))
    return C.sobrat_rynok(bary_long, imoex, stavka, tf, "razrabotka", dni[-1])


@pytest.fixture
def podmena(monkeypatch):
    for imya, m in PODMENA.items():
        monkeypatch.setitem(sys.modules, imya, m)
    return types.SimpleNamespace(imya="podmena", rynok=_rynok_ruchnoj)


@pytest.fixture(params=["podmena", "nastoyashchie"])
def sosedi(request, monkeypatch):
    if request.param == "podmena":
        for imya, m in PODMENA.items():
            monkeypatch.setitem(sys.modules, imya, m)
        return types.SimpleNamespace(imya="podmena", rynok=_rynok_ruchnoj)
    try:
        for imya in ("c_signaly", "c_ispolnenie", "c_dannye"):
            monkeypatch.delitem(sys.modules, imya, raising=False)
            importlib.import_module(imya)
        assert hasattr(sys.modules["c_ispolnenie"], "pozicii") and hasattr(sys.modules["c_ispolnenie"], "v_dni")
    except (ImportError, AssertionError) as e:
        pytest.skip("нет файлов соседей (Ц1/Ц2а): %s" % e)
    return types.SimpleNamespace(imya="nastoyashchie", rynok=_rynok_nastoyashchij)


def _tablica_net(res, rynok):
    return res["dni"].pivot(index="den", columns="ticker", values="net").reindex(rynok["dni"]).fillna(0.0)


S6 = {"strategiya": "S6", "otkl_atr": 0.3}  # порог событий: у подмены 0.027·otkl_atr (≈2σ бара), у настоящего движка — доли ATR дня
KAND = [{"otkl_atr": 0.2}, {"otkl_atr": 0.4}]


def _vybor(**kw):
    return dict({"kandidaty": KAND, "po": "bumaga", "okno_dnej": 60, "shag": "mesyac", "kriterij": "summa"}, **kw)


# ---------- форма результата, тождества ----------

@pytest.mark.parametrize("op", [dict(S6), {**S6,"top_n": 3, "ves": "1/N"},
                                {**S6,"dopusk_bumagi": {"okno_dnej": 20, "porog": 0.0}},
                                {**S6,"vybor": _vybor(po="vse")}, {**S6,"perenos": True, "maks_barov": 5}])
def test_forma_i_tozhdestva(sosedi, op):
    rynok = sosedi.rynok(_bary(1))
    res = D.poschitat(rynok, op, s_poziciyami=True)
    assert res["hash"] == V.hash_opisaniya(op) and res["strategiya"] == "S6" and res["klyuch_rynka"] == rynok["klyuch"]
    assert set(res["sluzhebnoe"]) == {"vynuzhdennyh_perenosov", "sekund"} and res["sluzhebnoe"]["sekund"] > 0
    dni = res["dni"]
    assert list(dni.columns) == D.KOLONKI_DNEJ
    assert len(dni) == sum(len(b) and b["den"].nunique() for b in rynok["bary"].values())
    assert dni.equals(dni.sort_values(["ticker", "den"]).reset_index(drop=True)) and (dni["eksp"] >= 0).all()
    assert len(res["pozicii"]) == sum(len(b) for b in rynok["bary"].values())
    s = res["sdelki"]
    assert len(s) > 0
    for t in BUMAGI:  # Σ rezultat = Σ net бумаги (контракт 2.3)
        assert s.loc[s["ticker"] == t, "rezultat"].sum() == pytest.approx(dni.loc[dni["ticker"] == t, "net"].sum(), abs=1e-9)
    assert D.poschitat(rynok, op)["pozicii"] is None


def test_tf_ne_sovpadaet_otkaz(podmena):
    with pytest.raises(V.OtkazVarianta):
        D.poschitat(podmena.rynok(_bary(1), "H1"), {**S6,"tf": "M10"})


def test_vynuzhdennye_perenosy_schet():
    s = pd.DataFrame({"vhod": pd.to_datetime(["2021-01-04 11:00", "2021-01-04 12:00", "2021-01-05 11:00", "2021-01-05 12:00"]),
                      "vyhod": pd.to_datetime(["2021-01-05 10:00", "2021-01-04 17:00", "2021-01-06 10:00", None]),
                      "prichina": ["vremya", "vremya", "stop", "otkryta"]})
    assert D._vynuzhdennye(s) == 1 and D._vynuzhdennye(s.iloc[:0]) == 0


# ---------- top_n, dopusk_bumagi ----------

def test_top_n_mest_i_plecho(podmena):
    rynok = podmena.rynok(_bary(2))
    op = {**S6, "maks_barov": 8}
    bez = D.poschitat(rynok, op, s_poziciyami=True)["pozicii"]
    s = D.poschitat(rynok, dict(op, top_n=2, ves="1/N"), s_poziciyami=True)["pozicii"]
    zanyato = (s["poz"] != 0).groupby(s["vremya"]).sum()
    assert zanyato.max() == 2 and (bez["poz"] != 0).groupby(bez["vremya"]).sum().max() > 2
    assert (s["poz"].abs().groupby(s["vremya"]).sum() / 17).max() <= 1 + 1e-9
    assert set(s["poz"].abs().round(9)) <= {0.0, round(17 / 2, 9)}


def test_dopusk_vhody_tolko_v_razreshennye_dni(podmena):
    rynok = podmena.rynok(_bary(3))
    bumazh = D.poschitat(rynok, dict(S6))
    ozhid = _tablica_net(bumazh, rynok).shift(1).rolling(20).sum() > 0  # эталон маски: pandas, NaN → False
    res = D.poschitat(rynok, {**S6,"dopusk_bumagi": {"okno_dnej": 20, "porog": 0.0}})
    s = res["sdelki"]
    razresheno = [bool(ozhid.loc[v.normalize(), t]) for v, t in zip(s["vhod"], s["ticker"])]
    assert all(razresheno) and 0 < len(s) < len(bumazh["sdelki"])
    zapr = res["dni"].merge(ozhid.stack().rename("ok").reset_index().rename(columns={"level_0": "den", "level_1": "ticker"}), on=["den", "ticker"])
    assert (zapr.loc[~zapr["ok"], "vhody"] == 0).all() and (zapr.loc[zapr["ok"], "vhody"] > 0).any()


def test_dopusk_bez_ogranicheniya_sovpadaet_s_bazoj_posle_okna(podmena):
    rynok = podmena.rynok(_bary(3))
    baza = D.poschitat(rynok, dict(S6))["sdelki"]
    res = D.poschitat(rynok, {**S6,"dopusk_bumagi": {"okno_dnej": 20, "porog": -1e9}})["sdelki"]
    d20 = rynok["dni"][20]
    ozhid = baza[baza["vhod"] >= d20].reset_index(drop=True)
    assert len(ozhid) > 0 and res.reset_index(drop=True).equals(ozhid)


# ---------- vybor ----------

def _ozhidaemye_pozicii(rynok, op_baza, vybor):
    """Каждый кандидат — отдельным `poschitat` (без переноса: период стыкуется по границам дней); выбор — c_otbor (проверен отдельно)."""
    prob = [D.poschitat(rynok, dict(op_baza, **z), s_poziciyami=True) for z in vybor["kandidaty"]]
    ch = O.vybor_kandidatov([_tablica_net(p, rynok) for p in prob], rynok["dni"], vybor)
    poz = {k: p["pozicii"].set_index(["ticker", "vremya"])["poz"] for k, p in enumerate(prob)}
    return ch, poz


@pytest.mark.parametrize("po,kriterij,shag", [("bumaga", "summa", "mesyac"), ("vse", "sharp", "mesyac"), ("bumaga", "sharp", "god")])
def test_vybor_sklejka_ravna_vybrannomu_kandidatu(podmena, po, kriterij, shag):
    rynok = podmena.rynok(_bary(4, 300 if shag == "god" else 160))
    vybor = _vybor(po=po, kriterij=kriterij, shag=shag, kandidaty=KAND + [{"otkl_atr": 0.3, "storony": "long"}])
    ch, poz = _ozhidaemye_pozicii(rynok, dict(S6), vybor)
    res = D.poschitat(rynok, {**S6,"vybor": vybor}, s_poziciyami=True)
    p = res["pozicii"].set_index(["ticker", "vremya"])["poz"]
    ozhid = np.zeros(len(p))
    for t in BUMAGI:
        b = rynok["bary"][t]
        k = ch[t].to_numpy()[b["i_dnya"].to_numpy()]
        for kk in range(3):
            m = (p.index.get_level_values(0) == t)
            ozhid[m] = np.where(k == kk, poz[kk].loc[t].reindex(b["vremya"]).to_numpy(), ozhid[m])
    assert (p.to_numpy() == ozhid).all() and (ch >= 0).any().any() and (p.to_numpy() != 0).any()
    assert len(np.unique(ch.to_numpy()[ch.to_numpy() >= 0])) > 1  # выбор не вырожден: склейка берёт позиции разных кандидатов


def test_vybor_pozitsiya_zakryta_na_granice_perioda(sosedi):
    """С переносом позиции живут между днями; на границе месяца кандидат стоит в нуле: причина `period`, выход по открытию первого бара."""
    rynok = sosedi.rynok(_bary(5))
    op = {**S6, "perenos": True, "maks_barov": 400}
    baza = D.poschitat(rynok, op, s_poziciyami=True)
    res = D.poschitat(rynok, dict(op, vybor=_vybor(kriterij="sharp")), s_poziciyami=True)
    pid = O.nomer_perioda(rynok["dni"], "mesyac")
    pervye_dni = rynok["dni"][np.flatnonzero(np.r_[False, pid[1:] != pid[:-1]])]  # первые торговые дни 2-го, 3-го … периода
    stoyat_v_baze = 0
    for t in BUMAGI:
        per = pid[rynok["bary"][t]["i_dnya"].to_numpy()]
        pervyj = np.flatnonzero(np.r_[False, per[1:] != per[:-1]])  # первый бар каждого нового периода
        stoyat_v_baze += int((baza["pozicii"].set_index("ticker").loc[t, "poz"].to_numpy()[pervyj] != 0).sum())
        assert (res["pozicii"].set_index("ticker").loc[t, "poz"].to_numpy()[pervyj] == 0).all()
    assert stoyat_v_baze > 0  # без границ позиции через них переходят: тест различает
    s = res["sdelki"]
    per_s = s[s["prichina"] == "period"]
    assert len(per_s) > 0 and per_s["vyhod"].dt.normalize().isin(pervye_dni).all() and (per_s["vyhod"] > per_s["vhod"]).all()


def test_poryadok_vybor_dopusk_top_n(podmena, monkeypatch):
    rynok = podmena.rynok(_bary(6))
    op = {**S6,"top_n": 3, "ves": "1/N", "dopusk_bumagi": {"okno_dnej": 20, "porog": 0.0}, "vybor": _vybor(po="vse")}
    vyzovy, sobyt = [], []
    monkeypatch.setitem(sys.modules, "c_ispolnenie", types.SimpleNamespace(
        v_dni=_v_dni, pozicii=lambda r, o, s, zapret=None, granicy=None: (
            vyzovy.append((o["top_n"], zapret is not None, granicy is not None, o["otkl_atr"])) or _pozicii(r, o, s, zapret, granicy))))
    monkeypatch.setitem(sys.modules, "c_signaly", types.SimpleNamespace(sobytiya=lambda b, o: sobyt.append(1) or _sobytiya(b, o)))
    res = D.poschitat(rynok, op)
    # сначала кандидаты без top_n, без запрета, с границами периодов; потом (после бумажного ряда) — с top_n и запретом
    assert vyzovy == [(None, False, True, 0.2), (None, False, True, 0.4), (3, True, True, 0.2), (3, True, True, 0.4)]
    assert len(sobyt) == 2 * 17  # события каждого кандидата считаются один раз
    monkeypatch.undo()
    for imya, m in PODMENA.items():
        monkeypatch.setitem(sys.modules, imya, m)  # через monkeypatch: после теста sys.modules возвращается прежним (Ц4)
    bumazh = D.poschitat(rynok, {**S6,"vybor": _vybor(po="vse")})  # бумажный ряд = после vybor, без top_n и допуска
    bez_vybora = D.poschitat(rynok, dict(S6))
    ban = ~(_tablica_net(bumazh, rynok).shift(1).rolling(20).sum() > 0)
    ban_bez = ~(_tablica_net(bez_vybora, rynok).shift(1).rolling(20).sum() > 0)
    assert not ban.equals(ban_bez)  # тест различает порядок
    s = res["sdelki"]
    assert len(s) > 0 and not any(ban.loc[v.normalize(), t] for v, t in zip(s["vhod"], s["ticker"]))
    p = D.poschitat(rynok, op, s_poziciyami=True)["pozicii"]
    assert (p["poz"] != 0).groupby(p["vremya"]).sum().max() <= 3


def test_bumaga_s_top_n_tolko_vhodnye_polya(podmena):
    rynok = podmena.rynok(_bary(7))
    ok = {**S6,"top_n": 2, "ves": "1/N", "maks_barov": 6, "vybor": _vybor(po="bumaga", kriterij="sharp")}
    s = D.poschitat(rynok, ok, s_poziciyami=True)["pozicii"]
    assert (s["poz"] != 0).groupby(s["vremya"]).sum().max() <= 2 and (s["poz"] != 0).any()
    with pytest.raises(V.OtkazVarianta):
        D.poschitat(rynok, dict(ok, vybor=_vybor(po="bumaga", kandidaty=[{"maks_barov": 2}, {"maks_barov": 4}])))
    D.poschitat(rynok, dict(ok, vybor=_vybor(po="vse", kandidaty=[{"maks_barov": 2}, {"maks_barov": 4}])))  # «vse» — прогон на кандидата, можно


# ---------- Т2.5: порча цен и объёмов с момента T не меняет позиции до T ----------

def _sluchajnyj_variant(rng):
    op = {**S6, "otkl_atr": float(rng.choice([0.2, 0.3, 0.4])), "perenos": bool(rng.integers(2)),
          "storony": str(rng.choice(["obe", "long"])), "maks_barov": [None, 2, 4][int(rng.integers(3))]}
    if rng.random() < 0.6:
        op["top_n"], op["ves"] = int(rng.integers(1, 6)), str(rng.choice(["1/17", "1/N"]))
    if rng.random() < 0.6:
        op["dopusk_bumagi"] = {"okno_dnej": int(rng.integers(20, 60)), "porog": float(rng.choice([0.0, 0.01]))}
    if rng.random() < 0.7:
        po = str(rng.choice(["bumaga", "vse"]))
        kand = list(KAND) + ([{"maks_barov": 3}] if po == "vse" or "top_n" not in op else [])
        op["vybor"] = _vybor(po=po, kandidaty=kand, shag="mesyac", kriterij=str(rng.choice(["sharp", "summa"])))
    return op


def _isportit(bary, T, rng, sigma=0.05):
    b = bary.copy()
    m = (b["vremya"] >= T).to_numpy()
    for c in ("open", "high", "low", "close"):
        b.loc[m, c] = b.loc[m, c].to_numpy() * np.exp(rng.normal(0, sigma, m.sum()))
    b.loc[m, "volume"] = rng.integers(1, 10**6, m.sum()).astype(float)
    return b


@pytest.mark.parametrize("seed", range(12))
def test_T25_porcha_budushchego_ne_menyaet_pozicii_do_T(sosedi, seed):
    rng = np.random.default_rng(seed)
    bary = _bary(100 + seed)
    op = _sluchajnyj_variant(rng)
    setka = pd.DatetimeIndex(np.unique(bary["vremya"]))
    T = setka[int(len(setka) * rng.uniform(0.4, 0.95))]
    a = D.poschitat(sosedi.rynok(bary), op, s_poziciyami=True)
    b = D.poschitat(sosedi.rynok(_isportit(bary, T, rng)), op, s_poziciyami=True)
    pa, pb = (r["pozicii"][r["pozicii"]["vremya"] <= T].reset_index(drop=True) for r in (a, b))
    assert pa.equals(pb) and (pa["poz"] != 0).any(), op  # (на фиксированных seed отбор не оставляет всех в нуле)
    da, db = (r["dni"][r["dni"]["den"] < T.normalize()].reset_index(drop=True) for r in (a, b))
    pd.testing.assert_frame_equal(da, db, check_exact=True)
    ka = ["ticker", "vhod", "storona", "ves", "cena_vhoda"]
    sa, sb = (r["sdelki"][r["sdelki"]["vhod"] < T][ka].reset_index(drop=True) for r in (a, b))
    pd.testing.assert_frame_equal(sa, sb, check_exact=True)


@pytest.mark.parametrize("po,kriterij", [("vse", "summa"), ("bumaga", "sharp")])
def test_T25_vybor_porcha_v_pervyj_den_perioda(sosedi, po, kriterij):
    """T внутри первого торгового дня периода: порча этого дня не должна менять выбор, а с ним и позиции бумаг до T (Т2.11 через движок)."""
    bary = _bary(21)
    op = {**S6, "vybor": _vybor(po=po, kriterij=kriterij, kandidaty=KAND + [{"otkl_atr": 0.3, "storony": "long"}])}
    rynok = sosedi.rynok(bary)
    a = D.poschitat(rynok, op, s_poziciyami=True)["pozicii"]
    pid = O.nomer_perioda(rynok["dni"], "mesyac")
    nachala = rynok["dni"][np.flatnonzero(np.r_[False, pid[1:] != pid[:-1]])]
    nachala = [d for d in nachala if rynok["dni"].get_loc(d) >= 60]
    assert len(nachala) >= 3
    rng = np.random.default_rng(5)
    for d in nachala:
        T = d + pd.Timedelta(hours=12)
        b = D.poschitat(sosedi.rynok(_isportit(bary, T, rng, sigma=0.3)), op, s_poziciyami=True)["pozicii"]
        assert a[a["vremya"] <= T].reset_index(drop=True).equals(b[b["vremya"] <= T].reset_index(drop=True)), d
    assert (a["poz"] != 0).any()
