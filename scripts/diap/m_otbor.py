"""M1, часть 2: движок честного отбора параметров S5/S6 (подход A) по кэшу позиций m_kesh.py.

Вариант — словарь/JSON (поля и значения по умолчанию — UMOLCHANIE, значения по умолчанию = исходный код):
okno, pereotbor, ob_ekt, ansambl, kriterij, komissiya_otbora, min_sdelok, setka (+ setka_uslovie), sostav, vesa.
Честность (Д-008, правило 6): для даты переотбора T в окно отбора входят бары t, доходность которых
позиция[t]·ln(C[t+1]/C[t]) известна до T, то есть дата бара t+1 < T: окно [a, b), b = индекс(T) − 1. Позиции периода
после T берутся из рядов кэша (непрерывный ход) с бара T. Запуск: python3 scripts/diap/m_otbor.py --variant '{...}'
[--kesh папка] [--stavka файл] [--v-reestr N]; по умолчанию кэш docs/plany/diap/vyhod/m.
"""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import sys
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

import l2_yadro as Y  # noqa: E402
import l7_ocenka as O  # noqa: E402
import m_yadro as YD  # noqa: E402
from m_chtenie import Kesh, data_v_indeks  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
F_CELI = ROOT / "docs/plany/diap/celi_chestnyj.csv"
F_REESTR = ROOT / "docs/plany/diap/reestr_popytok.csv"
F_STAVKA_KR = ROOT / "docs/issledovaniya/2026-10-30_kluchevaya_stavka_2025_2026.csv"
F_STAVKA_VETKI = ROOT / "docs/plany/diap/stavka_klyuchevaya.csv"
KESH_PO_UMOLCHANIYU =ROOT / "docs/plany/diap/vyhod/m"
UMOLCHANIE = dict(okno="rasshir", pereotbor="god", ob_ekt="po_bumage", ansambl=10, kriterij="sharp",
                  komissiya_otbora=0.0040, min_sdelok=0, setka="polnaya", setka_uslovie=None, sostav="vse",
                  vesa="ravnye_17", nechestnoe_okno=False)
DOPUSTIMO = dict(okno=("rasshir", "poslednie_2_let", "poslednie_3_let", "poslednie_5_let", "fiks_do_2021"),
                 pereotbor=("god", "polgoda", "kvartal"), ob_ekt=("po_bumage", "obshchie"), ansambl=(1, 5, 10, 20),
                 kriterij=("sharp", "dohodnost", "dohodnost_k_prosadke", "dolya_pribylnyh_let"),
                 komissiya_otbora=(0.0005, 0.0010, 0.0020, 0.0040), setka=("polnaya", "uzkaya"),
                 sostav=("vse", "tolko_pribylnye_na_okne"), vesa=("ravnye_17",))
STRAT = (("S5", "S5_PivotPoints"), ("S6", "S6_VWAP"))
POKAZ = ["sharpe_ew", "dohodnost_pct", "ekspoziciya_pct", "sdelok_vhodov_v_god", "prosadka_pct",
         "dolya_pribylnyh_dnej_pct"]
PLANKI = (("П5", 0.05), ("П10", 0.10), ("П20", 0.20), ("П50", 0.50))
MIN_BAROV_OKNA = 30
START_OTBORA, KONEC_OTBORA = pd.Timestamp("2022-01-01"), pd.Timestamp("2026-01-01")
FIKS_DATA = pd.Timestamp("2022-01-01")


def normirovat(v):
    """Полный вариант: умолчания + проверка полей (неизвестное поле или значение вне допустимых — ValueError)."""
    v = {**UMOLCHANIE, **(json.loads(v) if isinstance(v, str) else dict(v))}
    for k in v:
        if k not in UMOLCHANIE and k not in ("imya", "chestnyj"):
            raise ValueError(f"поле варианта {k!r} неизвестно")
    for k, dop in DOPUSTIMO.items():
        if v[k] not in dop:
            raise ValueError(f"{k}={v[k]!r}: допустимо {dop}")
    if v["setka"] == "uzkaya" and not v["setka_uslovie"]:
        raise ValueError("setka=uzkaya требует setka_uslovie")
    v["chestnyj"] = not v["nechestnoe_okno"]  # окно, включающее период после T, — потолок, не результат
    return v


def hash_opisaniya(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def daty_pereotbora(v):
    if v["okno"] == "fiks_do_2021":
        return [FIKS_DATA]
    mes = {"god": 12, "polgoda": 6, "kvartal": 3}[v["pereotbor"]]
    return list(pd.date_range(START_OTBORA, KONEC_OTBORA, freq=pd.DateOffset(months=mes)))


def okno_otbora(daty, T, v, nachalo_sled=None, warmup=200):
    """[a, b) в номерах баров. Честно: b = индекс(T) − 1. nachalo_sled задан — НЕЧЕСТНОЕ окно (до начала следующего
    периода, как в исходном коде: V41:207, 211-212): только для сравнения, пометка chestnyj=нет."""
    iT = data_v_indeks(daty, T)
    b = iT - 1 if nachalo_sled is None else nachalo_sled
    a = warmup
    if v["okno"].startswith("poslednie_"):
        a = max(warmup, data_v_indeks(daty, T - pd.DateOffset(years=int(v["okno"].split("_")[1]))))
    return a, b


class Statistiki:
    """Статистики окна по уникальным рядам, LRU по ключу (стратегия, бумага, a, b, комиссия)."""

    def __init__(self, emkost=12):
        self.d, self.emkost = OrderedDict(), emkost

    def poluchit(self, kesh, s, t, a, b, comm):
        k = (s, t, a, b, comm)
        if k in self.d:
            self.d.move_to_end(k)
            return self.d[k]
        pos, _ = kesh.poz(s, t)
        st = YD.statistiki_okna(np.asarray(pos), kesh.lr(t), kesh.god_id(t), a, b, comm)
        self.d[k] = st
        if len(self.d) > self.emkost:
            self.d.popitem(last=False)
        return st


def _top(score, sec, valid, k):
    cand = np.flatnonzero(valid)
    if not len(cand):
        return []
    order = np.lexsort((cand, -sec[cand], -score[cand]))[:k]
    return [int(c) for c in cand[order]]


def _ocenki_bumagi(kesh, S, s, t, a, b, v, maska):
    """(оценка, вторичный ключ, допустимость, статистики по конфигурациям) одной бумаги в окне [a, b)."""
    _, index = kesh.poz(s, t)
    st_u = S.poluchit(kesh, s, t, a, b, v["komissiya_otbora"])
    sc_u, sec_u = YD.ocenki(st_u, b - a, v["kriterij"])
    valid = maska & (st_u[index, 4] >= v["min_sdelok"])
    return sc_u[index], sec_u[index], valid, st_u[index]


def vybrat_po_bumage(kesh, S, s, t, a, b, v, maska):
    if b - a < MIN_BAROV_OKNA:
        return []
    sc, sec, valid, _ = _ocenki_bumagi(kesh, S, s, t, a, b, v, maska)
    return _top(sc, sec, valid, v["ansambl"])


def vybrat_obshchie(kesh, S, s, okna, v, maska):
    """Одни параметры на все бумаги: лучший средний ранг по бумагам (для доли прибыльных лет — доля прибыльных бумаг,
    вторично средний Шарп). Допустимость — по каждой бумаге; недопустимой конфигурации ранг хуже всех."""
    nc = kesh.chislo_konfig(s)
    acc, acc2, nt = np.zeros(nc), np.zeros(nc), 0
    for t, (a, b) in okna.items():
        if b - a < MIN_BAROV_OKNA:
            continue
        sc, sec, valid, st = _ocenki_bumagi(kesh, S, s, t, a, b, v, maska)
        nt += 1
        if v["kriterij"] == "dolya_pribylnyh_let":
            acc += np.where(valid, st[:, 2] > 0, 0.0)
            acc2 += np.where(valid, YD.ocenki(st, b - a, "sharp")[0], 0.0)
        else:
            r = rankdata(np.where(valid, -sc, np.inf), method="average")
            acc += np.where(valid, r, nc + 1.0)
    if not nt:
        return []
    if v["kriterij"] == "dolya_pribylnyh_let":
        return _top(acc / nt, acc2 / nt, maska, v["ansambl"])
    return _top(-acc / nt, np.zeros(nc), maska, v["ansambl"])


def golos(P):
    """Большинство голосов, как в исходном коде (V41:353-356): (mean|p| > 0,5)·sign(Σp)."""
    P = np.asarray(P, dtype=np.float64)
    return (np.where(np.abs(P).mean(axis=0) > 0.5, 1.0, 0.0) * np.sign(P.sum(axis=0))).astype(np.int8)


def _pribylen(kesh, s, t, cfgs, a, b, comm):
    """Ансамбль cfgs в окне [a, b): сумма чистой доходности при комиссии отбора > 0."""
    pos, index = kesh.poz(s, t)
    e = golos(np.asarray(pos)[[index[c] for c in cfgs], a:b]).astype(np.float64)
    net = e * kesh.lr(t)[a:b] - comm * np.abs(np.diff(e, prepend=0.0))
    return float(net.sum()) > 0.0


def _konec_perioda(iT, k, n):
    return iT[k + 1] if k + 1 < len(iT) else n


def pozicii_strategii(kesh, s, v, S=None, tikery=None, karta=None):
    """{бумага: (номер первого бара, позиции int8)} стратегии s по варианту v (нормализованному)."""
    S = S or Statistiki()
    tikery = tikery or kesh.tikery
    Ts = daty_pereotbora(v)
    maska = kesh.maska_setki(s, v["setka_uslovie"] if v["setka"] == "uzkaya" else None)
    iTs = {t: [data_v_indeks(kesh.daty(t), T) for T in Ts] for t in tikery}
    okna = [{t: okno_otbora(kesh.daty(t), T, v, _konec_perioda(iTs[t], k, len(kesh.daty(t))) if
                            v["nechestnoe_okno"] else None, kesh.warmup) for t in tikery} for k, T in enumerate(Ts)]
    itog = {t: (iTs[t][0], np.zeros(len(kesh.daty(t)) - iTs[t][0], dtype=np.int8)) for t in tikery}
    for k in range(len(Ts)):
        obsh = vybrat_obshchie(kesh, S, s, okna[k], v, maska) if v["ob_ekt"] == "obshchie" else None
        for t in tikery:
            a, b = okna[k][t]
            cfgs = obsh if obsh is not None else vybrat_po_bumage(kesh, S, s, t, a, b, v, maska)
            if cfgs and v["sostav"] == "tolko_pribylnye_na_okne" and not _pribylen(
                    kesh, s, t, cfgs, a, b, v["komissiya_otbora"]):
                cfgs = []
            i0 = iTs[t][k]
            i1 = _konec_perioda(iTs[t], k, len(kesh.daty(t)))
            if cfgs and i1 > i0:
                pos, index = kesh.poz(s, t)
                itog[t][1][i0 - itog[t][0]:i1 - itog[t][0]] = golos(np.asarray(pos)[[index[c] for c in cfgs], i0:i1])
            if karta is not None:
                karta.append((s, t, str(Ts[k].date()), cfgs))
    return itog


def okrug8(x):
    """round(float(x), 8) поэлементно — как V41:1442 (np.round на половинках может отличаться)."""
    return np.array([round(float(v), 8) for v in x])


def tablica_pozicij(kesh, itog, strat_imya, imya_varianta):
    """DataFrame в формате l7 (variant, strategy, ticker, test_year, date, position, daily_gross_return)."""
    chasti = []
    for t, (i0, p) in itog.items():
        daty = pd.to_datetime(kesh.daty(t)[i0:])
        lr = kesh.lr(t)[i0:]
        chasti.append(pd.DataFrame({"variant": imya_varianta, "strategy": strat_imya, "ticker": t,
                                    "test_year": daty.year, "date": daty, "position": p.astype(float),
                                    "daily_gross_return": okrug8(p * lr)}))
    return pd.concat(chasti, ignore_index=True).sort_values(["ticker", "date"]).reset_index(drop=True)


def stavka_klyuchevaya(fajl=None):
    """Ключевая ставка по датам вступления в силу (доля годовых, по дням до 03.02.2026): fastbt/rates/
    key_rate_cbr_vladelec.csv + шаги docs/issledovaniya/2026-10-30_...csv (позднее перекрывает); либо файл --stavka.
    Без --stavka и при наличии docs/plany/diap/stavka_klyuchevaya.csv (ряд ветки, Д-008) — он."""
    fajl = fajl or (str(F_STAVKA_VETKI) if F_STAVKA_VETKI.exists() else None)
    if fajl:
        import a_obshchee as A
        return A.chitat_stavku(fajl)[0]
    a = pd.read_csv(Y.RATE_VLADELEC, comment="#", parse_dates=["data_vstupleniya"])[["data_vstupleniya", "stavka_pct"]]
    b = pd.read_csv(F_STAVKA_KR, comment="#", parse_dates=["data_vstupleniya"])[["data_vstupleniya", "stavka_pct"]]
    f = pd.concat([a, b]).drop_duplicates("data_vstupleniya", keep="last").set_index("data_vstupleniya").sort_index()
    f = f[f.index <= Y.LAST]
    return (f["stavka_pct"] / 100.0).reindex(pd.date_range(f.index[0], Y.LAST)).ffill()


def prochitat_celi(fajl=F_CELI):
    f = pd.read_csv(fajl)
    return {s: [float(f[(f.strategiya == s) & (f.pokazatel == k)]["znachenie"].iloc[0]) for k in POKAZ]
            for s in ("S5", "S6")}


def mera(znach, celi):
    """(отклонения 12 показателей S5 затем S6, мера, планка). Отклонение = |значение − цель| / |цель|."""
    otkl = [abs(z - c) / abs(c) for s in ("S5", "S6") for z, c in zip(znach[s], celi[s])]
    m = max(otkl)
    sh = znach["S5"][0] > 0 and znach["S6"][0] > 0
    planka = next((p for p, lim in PLANKI if m <= lim), "П0" if sh else "нет")
    return otkl, m, planka


def pokazateli(frames, rf, konec=O.P1_END):
    """{S5: [6 показателей], S6: [...]} по таблицам позиций (определения Д-008 п. 2; l7_ocenka.ocenit)."""
    return {s: [float(O.ocenit(frames[s], rf, s, konec)[2][k]) for k in POKAZ] for s, _ in STRAT}


_K = {}


def _rabotnik(a):
    papka, s, t, v = a
    if papka not in _K:
        _K[papka] = Kesh(papka)
    return t, pozicii_strategii(_K[papka], s, v, tikery=[t])[t]


def pozicii_parallel(kesh, s, v, processy=1):
    """pozicii_strategii; при processy > 1, отборе по бумаге и кэше из папки — по бумагам в процессах (spawn)."""
    if processy <= 1 or v["ob_ekt"] == "obshchie" or not kesh.papka:
        return pozicii_strategii(kesh, s, v)
    with mp.get_context("spawn").Pool(processy) as p:
        return dict(p.map(_rabotnik, [(str(kesh.papka), s, t, v) for t in kesh.tikery]))


def vychislit(kesh, v, S=None, processy=1, imya="variant"):
    """Позиции обеих стратегий по варианту → таблицы позиций {S5: DataFrame, S6: DataFrame}."""
    v = normirovat(v)
    if processy > 1:
        return {s: tablica_pozicij(kesh, pozicii_parallel(kesh, s, v, processy), sn, imya) for s, sn in STRAT}
    S = S or Statistiki()
    return {s: tablica_pozicij(kesh, pozicii_strategii(kesh, s, v, S), sn, imya) for s, sn in STRAT}


def zapisat_reestr(v, znach, otkl, m, planka, krug, put=F_REESTR):
    """Дополнение реестра попыток; строка с таким хэшем описания уже есть — не дублирует. Возвращает (записано, число строк)."""
    h = hash_opisaniya(v)
    kol = ["data_vremya", "hash", "opisanie"] + [f"{s}_{k}" for s in ("S5", "S6") for k in POKAZ] + \
          [f"otkl_{s}_{k}" for s in ("S5", "S6") for k in POKAZ] + ["mera", "planka", "chestnyj", "krug"]
    put = Path(put)
    est = put.exists() and put.stat().st_size > 0
    stroki = list(csv.reader(open(put, encoding="utf-8"))) if est else []
    if any(len(r) > 1 and r[1] == h for r in stroki[1:]):
        return False, len(stroki) - 1
    with open(put, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not est:
            w.writerow(kol)
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), h, json.dumps(v, sort_keys=True, ensure_ascii=False)]
                   + [round(x, 6) for s in ("S5", "S6") for x in znach[s]] + [round(x, 6) for x in otkl]
                   + [round(m, 6), planka, "да" if v.get("chestnyj", True) else "нет", krug])
    return True, max(len(stroki) - 1, 0) + 1


def schitat(kesh, v, rf, celi, v_reestr=None, S=None, put_reestr=F_REESTR, imya="variant", processy=1):
    v = normirovat(v)
    fr = vychislit(kesh, v, S, processy, imya=imya)
    z = pokazateli(fr, rf)
    otkl, m, planka = mera(z, celi)
    zap = zapisat_reestr(v, z, otkl, m, planka, v_reestr, put_reestr) if v_reestr is not None else None
    return {"pokazateli": z, "otkloneniya": otkl, "mera": m, "planka": planka, "reestr": zap, "tablicy": fr}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", required=True, help="JSON-строка или путь к JSON-файлу")
    ap.add_argument("--kesh", default=str(KESH_PO_UMOLCHANIYU))
    ap.add_argument("--stavka", default=None)
    ap.add_argument("--v-reestr", type=int, default=None)
    a = ap.parse_args()
    v = Path(a.variant).read_text() if Path(a.variant).exists() else a.variant
    r = schitat(Kesh(a.kesh), v, stavka_klyuchevaya(a.stavka), prochitat_celi(), a.v_reestr)
    for s, z in r["pokazateli"].items():
        print(s, dict(zip(POKAZ, [round(x, 4) for x in z])))
    print(f"мера {r['mera']:.4f}  планка {r['planka']}  реестр {r['reestr']}")


if __name__ == "__main__":
    main()
