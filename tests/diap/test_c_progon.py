"""Ц3, Т3.6 и Т3.9 (прогон на подменах `dannye`, `dvizhok`, `pokaz`, `variant`) + общие подмены для остальных тестов Ц3.

Подмены повторяют контракт (C_KONTRAKT.md, 2.4) на синтетическом рынке: две бумаги, будни 2015…03.02.2026 без 31.12.2021, доходность дня —
детерминированная функция номера дня и `top_n` описания. Известный ответ — число дней окон (будни по календарю), которое тест считает сам."""
import contextlib
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/diap"))
import c_pokazateli as REAL_POK  # noqa: E402
import c_progon as PR  # noqa: E402
import c_reestr as RE  # noqa: E402

TS = pd.Timestamp
OKNA = {"R": (TS("2015-01-01"), TS("2021-12-31")), "R1": (TS("2015-01-01"), TS("2018-12-31")), "R2": (TS("2019-01-01"), TS("2021-12-31")),
        "V": (TS("2022-01-01"), TS("2026-02-03")), "V25": (TS("2022-01-01"), TS("2025-12-31")), "V26": (TS("2026-01-01"), TS("2026-02-03"))}
DNI = pd.bdate_range("2015-01-01", "2026-02-03").drop(TS("2021-12-31"))
GRANICA = TS("2021-12-30")


def dnej_v_okne(w):
    return int(((DNI >= OKNA[w][0]) & (DNI <= OKNA[w][1])).sum())


class Variant:
    @staticmethod
    def normalizovat(op):
        if op.get("strategiya") not in ("S5", "S6"):
            raise ValueError(f"негодное описание {op!r}")
        return {"v": 1, "tf": "H1", "top_n": None, **op}

    @staticmethod
    def hash_opisaniya(op):
        return hashlib.sha256(json.dumps(Variant.normalizovat(op), sort_keys=True).encode()).hexdigest()[:16]


class Dannye:
    OKNA = OKNA
    PREZHNIE_POPYTKI = {"S5": 62, "S6": 74}

    def __init__(self, sha="sha-1"):
        self.sha, self.zagruzki, self.gate, self.zamok_pri_zagruzke, self.put_zamka = sha, [], 0, [], None

    def sha_koda(self):
        return self.sha

    def zagruzit(self, rezhim="razrabotka", tf="H1", kesh=True, puti=None):
        self.zagruzki.append((rezhim, tf, kesh))
        if rezhim == "proverka":
            if not self.gate:
                raise PermissionError("проверка вне ворот")
            self.zamok_pri_zagruzke.append(RE.chitat_csv(self.put_zamka))
        elif rezhim != "razrabotka":
            raise AssertionError(rezhim)
        dni = DNI if rezhim == "proverka" else DNI[DNI <= GRANICA]
        return {"v": 1, "rezhim": rezhim, "tf": tf, "bumagi": ["A", "B"], "dni": dni, "klyuch": f"kl-{rezhim}-{tf}",
                "stavka": pd.Series(0.05, index=pd.date_range(dni[0], dni[-1], freq="D"))}

    @contextlib.contextmanager
    def vorota(self, strategiya, hash_, put_zamka=None, put_vorot=None):
        est = lambda put: any(r["strategiya"] == strategiya and r["hash"] == hash_ for r in RE.chitat_csv(put))  # noqa: E731
        if not est(put_zamka) or est(put_vorot):
            raise PermissionError("ворота закрыты")
        self.gate, self.put_zamka = self.gate + 1, put_zamka
        try:
            yield
        finally:
            self.gate -= 1

    def stavka(self, rezhim, ryad="osnovnoj", puti=None):
        assert rezhim == "proverka" or ryad == "osnovnoj"
        return pd.Series(0.12 if ryad == "dissertacii" else 0.05, index=pd.date_range("2022-01-01", "2026-02-03", freq="D"))


class Dvizhok:
    def __init__(self):
        self.vyzovy, self.padat, self.sdvig_R = [], False, 0.0

    def poschitat(self, rynok, op, s_poziciyami=False):
        self.vyzovy.append((rynok["rezhim"], op["strategiya"], s_poziciyami))
        if self.padat and rynok["rezhim"] == "proverka":
            raise RuntimeError("счёт упал")
        seed, dni = op.get("top_n") or 1, rynok["dni"]
        den, tk = np.repeat(dni.to_numpy(), 2), np.tile(["A", "B"], len(dni))
        k = np.arange(len(den))
        net = ((k * seed * 7 + (3 if op["strategiya"] == "S6" else 0)) % 9 - 3) / 1000.0
        net = net + np.where((rynok["rezhim"] == "proverka") & (den <= GRANICA.to_datetime64()), self.sdvig_R, 0.0)
        d = pd.DataFrame({"ticker": tk, "den": den, "net": net, "eksp": 0.1, "vhody": (k % 5 == 0).astype("int64"), "oborot": 0.2,
                          "komissiya": 0.0001})
        vh = pd.DatetimeIndex(den[tk == "A"][::100]) + pd.Timedelta(hours=10)
        sd = pd.DataFrame({"ticker": "A", "vhod": vh, "vyhod": vh + pd.Timedelta(hours=2), "storona": "long", "ves": 1.0,
                           "cena_vhoda": 100.0, "cena_vyhoda": 101.0, "barov": 2, "rezultat": 0.01, "prichina": "vremya"})
        poz = None
        if s_poziciyami:
            poz = pd.DataFrame({"ticker": tk, "vremya": pd.DatetimeIndex(den) + pd.Timedelta(hours=10), "poz": 1.0})
        return {"hash": "x", "strategiya": op["strategiya"], "klyuch_rynka": rynok["klyuch"], "sluzhebnoe": {}, "dni": d, "sdelki": sd,
                "pozicii": poz}


class Pokaz:
    """Показатели портфеля из двух бумаг по формулам-заменителям; остальное (отставания, мера, планка, DSR) — настоящий `c_pokazateli`."""
    otstavaniya, mera, mera_pary, planka, dsr, dolya_sovpavshih_znakov = (
        staticmethod(REAL_POK.otstavaniya), staticmethod(REAL_POK.mera), staticmethod(REAL_POK.mera_pary), staticmethod(REAL_POK.planka),
        staticmethod(REAL_POK.dsr), staticmethod(REAL_POK.dolya_sovpavshih_znakov))

    @staticmethod
    def pokazateli(dni, stavka, okno, bumagi):
        x = dni[(dni["den"] >= okno[0]) & (dni["den"] <= okno[1])]
        r = x.groupby("den")["net"].sum() / len(bumagi)
        n, L = len(r), ((okno[1] - okno[0]).days + 1) / 365.25
        exc = r - float(np.mean(stavka)) / 252
        sd = float(exc.std(ddof=1)) if n > 1 else math.nan
        sh = float(exc.mean()) / sd if n > 1 and sd > 1e-12 else (0.0 if n > 1 else math.nan)
        cum = r.cumsum()
        return {"sharpe_ew": sh * math.sqrt(n / L) if n > 1 else math.nan, "sharpe_ew_252": sh * math.sqrt(252), "dohodnost_pct": float(r.sum()) / L * 100,
                "prosadka_pct": -float((cum.cummax() - cum).max()) * 100 if n else math.nan, "dolya_pribylnyh_dnej_pct": float((r > 0).mean()) * 100,
                "ekspoziciya_pct": 10.0, "sdelok_vhodov_v_god": float(x["vhody"].sum()) / len(bumagi) / L, "n_dnej": n, "vhodov": int(x["vhody"].sum()),
                "sharpe_den": sh, "skos": 0.0, "kurtosis": 3.0}


def kartochka(dopusk=None, luchshij=None):
    k = {"v": 1, "kartochka": "C7", "krug": 7, "dopusk": dopusk if dopusk is not None else [["R1_sharpe_ew", ">", -100]],
         "varianty": [{"nomer": 1, "opisanie": {"strategiya": "S5", "top_n": 1}}, {"nomer": 2, "opisanie": {"strategiya": "S5", "top_n": 2}},
                      {"nomer": 3, "opisanie": {"strategiya": "S6", "tf": "M10", "top_n": 3}}]}
    if luchshij:
        k["luchshij"] = luchshij
    return k


def mody(sha="sha-1"):
    return {"dannye": Dannye(sha), "dvizhok": Dvizhok(), "pokaz": Pokaz(), "variant": Variant()}


def zapolnit(papka, kart=None, **kw):
    """Прогон карточки на подменах; возвращает (номера строк, подмены)."""
    m = kw.pop("m", None) or mody()
    return PR.progon(kart or kartochka(), papka=papka, processov=1, **m, **kw), m


# ---------- Т3.6: --run ----------

def test_progon_pishet_stroki_po_oknam(tmp_path):
    nomera, m = zapolnit(tmp_path)
    assert nomera == [1, 2, 3]
    r = RE.chitat(tmp_path)
    assert [x["nomer_v_kartochke"] for x in r] == ["1", "2", "3"] and [x["strategiya"] for x in r] == ["S5", "S5", "S6"]
    for x in r:
        for w in ("R", "R1", "R2"):
            assert int(x[f"{w}_n_dnej"]) == dnej_v_okne(w)       # известный ответ: будни окна по календарю
        assert x["krug"] == "7" and x["kartochka"] == "C7" and x["sha_koda"] == "sha-1" and x["pustoj"] == "0"
        assert x["klyuch_vhodov"] == RE.klyuch_vhodov(f"kl-razrabotka-{'M10' if x['strategiya'] == 'S6' else 'H1'}", "sha-1")
        assert json.loads(x["opisanie"])["strategiya"] == x["strategiya"]
    assert RE.proverit_pechat(tmp_path) == []


def test_progon_rezhim_tolko_razrabotka(tmp_path):
    _, m = zapolnit(tmp_path)
    assert {z[0] for z in m["dannye"].zagruzki} == {"razrabotka"}
    assert m["dannye"].zagruzki == [("razrabotka", "H1", True), ("razrabotka", "M10", True)]   # рынок — один раз на таймфрейм
    assert all(v[0] == "razrabotka" and v[2] is False for v in m["dvizhok"].vyzovy)             # позиции на разработке не нужны


def test_progon_proverka_vne_vorot_ne_prohodit(tmp_path):
    m = mody()
    with pytest.raises(PermissionError):
        m["dannye"].zagruzit("proverka", "H1")                      # подмена ведёт себя как настоящая: вне ворот — отказ
    assert RE.chitat(tmp_path) == [] and not (tmp_path / "reestr.csv").exists()


def test_chislo_processov_ne_bolshe_trekh():
    assert PR.chislo_processov(10) == 3 and PR.chislo_processov(0) == 1 and PR.chislo_processov(-4) == 1
    assert PR.chislo_processov(3, zadach=2) == 2 and PR.chislo_processov(3, zadach=0) == 1 and PR.MAKS_PROCESSOV == 3


def test_progon_propuskaet_paru_s_tekushchim_sha(tmp_path):
    zapolnit(tmp_path)
    nomera, m = zapolnit(tmp_path)                                  # второй прогон: все пары с тем же sha_koda
    assert nomera == [] and m["dannye"].zagruzki == [] and len(RE.chitat(tmp_path)) == 3


def test_progon_novyj_kod_dopisyvaet_povtor_popytka_odna(tmp_path):
    zapolnit(tmp_path)
    nomera, _ = zapolnit(tmp_path, m=mody("sha-2"))
    r = RE.chitat(tmp_path)
    assert nomera == [4, 5, 6] and [x["povtor_stroki"] for x in r] == ["", "", "", "1", "2", "3"]
    assert RE.popytki(r, "S5") == 2 and RE.popytki(r, "S6") == 1  # повтор попыткой не считается


def test_progon_tolko(tmp_path):
    nomera, _ = zapolnit(tmp_path, tolko=[2])
    assert nomera == [1] and RE.chitat(tmp_path)[0]["nomer_v_kartochke"] == "2"
    with pytest.raises(ValueError, match="нет вариантов"):
        zapolnit(tmp_path / "drugoj", tolko=[9])


def test_progon_negodnoe_opisanie_ne_pishet_nichego(tmp_path):
    k = kartochka()
    k["varianty"].append({"nomer": 4, "opisanie": {"strategiya": "S7"}})
    with pytest.raises(ValueError, match="негодное"):
        zapolnit(tmp_path, k)
    assert not (tmp_path / "reestr.csv").exists()                  # канон всех вариантов — до первой записи


def test_progon_dublikat_v_odnoj_kartochke_odna_popytka(tmp_path):
    k = kartochka()
    k["varianty"].append({"nomer": 4, "opisanie": {"strategiya": "S5", "top_n": 1}})   # то же описание, что № 1
    nomera, _ = zapolnit(tmp_path, k)
    assert nomera == [1, 2, 3]


def test_progon_kartochka_po_imeni(tmp_path):
    kd = tmp_path / "kart"
    kd.mkdir()
    (kd / "C7_varianty.json").write_text(json.dumps(kartochka()), encoding="utf-8")
    m = mody()
    assert PR.progon("C7", papka=tmp_path / "cel", processov=1, papka_kart=kd, **m) == [1, 2, 3]


def test_pustoj_variant_otmechen(tmp_path):
    class PustojDvizhok(Dvizhok):
        def poschitat(self, rynok, op, s_poziciyami=False):
            r = super().poschitat(rynok, op, s_poziciyami)
            r["dni"]["vhody"] = 0
            return r
    m = mody()
    m["dvizhok"] = PustojDvizhok()
    zapolnit(tmp_path, m=m)
    assert [x["pustoj"] for x in RE.chitat(tmp_path)] == ["1", "1", "1"]


# ---------- Т3.9: допуск и лучший ----------

R_TEST = {"R1_sharpe_ew": "0.500000", "R_mera": "0.300000", "R_n_dnej": "100"}


def test_dopushchen_vse_usloviya_i_granicy():
    assert PR.dopushchen(R_TEST, [["R1_sharpe_ew", ">", 0.4], ["R_mera", "<", 0.5]])
    assert not PR.dopushchen(R_TEST, [["R1_sharpe_ew", ">", 0.4], ["R_mera", "<", 0.2]])     # одно из условий не выполнено
    assert not PR.dopushchen(R_TEST, [["R1_sharpe_ew", ">", 0.5]]) and PR.dopushchen(R_TEST, [["R1_sharpe_ew", ">=", 0.5]])
    assert not PR.dopushchen(R_TEST, [["R_mera", "<", 0.3]]) and PR.dopushchen(R_TEST, [["R_mera", "<=", 0.3]])
    assert PR.dopushchen(R_TEST, []) is True


def test_dopushchen_pustoe_i_otsutstvuyushchee_ne_dopushcheno():
    assert not PR.dopushchen({"R_mera": ""}, [["R_mera", "<", 9]]) and not PR.dopushchen({}, [["R_mera", "<", 9]])
    assert not PR.dopushchen({"R_mera": "nan"}, [["R_mera", ">", -9]])


def test_dopushchen_v_stroke_reestra(tmp_path):
    zapolnit(tmp_path, kartochka(dopusk=[["R_n_dnej", ">=", dnej_v_okne("R")], ["R_vhodov", ">", 0]]))
    assert [x["dopushchen"] for x in RE.chitat(tmp_path)] == ["1", "1", "1"]
    zapolnit(tmp_path / "b", kartochka(dopusk=[["R_n_dnej", ">", dnej_v_okne("R")]]))
    assert [x["dopushchen"] for x in RE.chitat(tmp_path / "b")] == ["0", "0", "0"]


def _r(nomer, mera, sharpe):
    return {"nomer": str(nomer), "R_mera": mera, "R_sharpe_ew": sharpe}


def test_luchshij_po_umolchaniyu_i_pravilu():
    rows = [_r(1, "0.30", "0.5"), _r(2, "0.20", "0.1"), _r(3, "0.20", "0.4"), _r(4, "0.20", "0.4"), _r(5, "", "9")]
    assert PR.luchshij(rows)["nomer"] == "3"                          # наименьшая мера; равенство — больший Шарп; затем меньший номер
    assert PR.luchshij(rows, {"po": "R_mera", "napravlenie": "min"})["nomer"] == "3"
    assert PR.luchshij(rows, {"po": "R_sharpe_ew", "napravlenie": "max"})["nomer"] == "5"      # столбец отбора — Шарп, мера пуста — неважно
    assert PR.luchshij(rows[:4], {"po": "R_sharpe_ew", "napravlenie": "max"})["nomer"] == "1"
    assert PR.luchshij([_r(7, "", "1")]) is None and PR.luchshij([]) is None


def test_luchshij_sharp_nan_ne_pobezhdaet_ravnuyu_meru():
    assert PR.luchshij([_r(1, "0.2", ""), _r(2, "0.2", "0.1")])["nomer"] == "2"


def test_proverit_kartochku_otkazy():
    for plohaya in ({"v": 2}, {**kartochka(), "dopusk": [["a", "=", 1]]}, {**kartochka(), "luchshij": {"po": "x", "napravlenie": "?"}},
                    {**kartochka(), "varianty": []}, {**kartochka(), "krug": "7"}):
        with pytest.raises(ValueError):
            PR.proverit_kartochku(plohaya)


# ---------- Т3.7: пересчёт реестра без записи ----------

def test_sverit_reestr_chistyj_i_tolko_pechat(tmp_path):
    zapolnit(tmp_path)
    plohie, svereno, tolko = PR.sverit_reestr(tmp_path, papka_kart=tmp_path / "net", **mody())
    assert (plohie, svereno, tolko) == ([], 3, 0)
    plohie, svereno, tolko = PR.sverit_reestr(tmp_path, papka_kart=tmp_path / "net", **mody("sha-2"))
    assert (plohie, svereno, tolko) == ([], 0, 3)                   # код другой — пересчёта нет, только печать


def test_sverit_reestr_lovit_podmenennoe_chislo(tmp_path):
    zapolnit(tmp_path)
    ch = dict(RE.chitat(tmp_path)[0])
    ch["R_sharpe_ew"] = float(ch["R_sharpe_ew"]) + 0.01            # строка с верной печатью, но неверным числом
    RE.dopisat(ch, tmp_path)
    plohie, svereno, _ = PR.sverit_reestr(tmp_path, papka_kart=tmp_path / "net", **mody())
    assert svereno == 4 and len(plohie) == 1 and "строка 4" in plohie[0] and "R_sharpe_ew" in plohie[0]


def test_sverit_reestr_dopusk_po_kartochke(tmp_path):
    kd = tmp_path / "kart"
    kd.mkdir()
    (kd / "C7_varianty.json").write_text(json.dumps(kartochka(dopusk=[["R_n_dnej", ">", 10 ** 9]])), encoding="utf-8")
    zapolnit(tmp_path / "cel", kartochka(dopusk=[["R_n_dnej", ">", 0]]))       # записано допущенным, правило карточки теперь другое
    plohie, _, _ = PR.sverit_reestr(tmp_path / "cel", papka_kart=kd, **mody())
    assert len(plohie) == 3 and all("dopushchen" in p for p in plohie)
