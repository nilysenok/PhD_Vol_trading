"""M1, часть 2: движок честного отбора параметров S5/S6 (подход A) по кэшу позиций m_kesh.py.

Вариант — словарь/JSON (поля и значения по умолчанию — UMOLCHANIE, значения по умолчанию = исходный код):
okno, pereotbor, ob_ekt, ansambl, kriterij, komissiya_otbora, min_sdelok, setka (+ setka_uslovie), sostav, vesa.
Честность (Д-008, правило 6): для даты переотбора T в окно отбора входят бары t, доходность которых
позиция[t]·ln(C[t+1]/C[t]) известна до T, то есть дата бара t+1 < T: окно [a, b), b = индекс(T) − 1. Позиции периода
после T берутся из рядов кэша (непрерывный ход) с бара T. Запуск: python3 scripts/diap/m_otbor.py --variant '{...}'
[--kesh папка] [--stavka файл] [--v-reestr N]; по умолчанию кэш docs/plany/diap/vyhod/m.
Реестр попыток (запись, хэш описания) — m_reestr.py; новые рычаги круга 3 — m_obshchij.py.
"""
import argparse
import json
import multiprocessing as mp
import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

import l2_yadro as Y  # noqa: E402
import l7_ocenka as O  # noqa: E402
import m_blok as B  # noqa: E402
import m_obshchij as OB  # noqa: E402
import m_reestr as RE  # noqa: E402
import m_yadro as YD  # noqa: E402
from m_chtenie import Kesh, data_v_indeks  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
F_CELI = ROOT / "docs/plany/diap/celi_chestnyj.csv"
F_REESTR = RE.F_REESTR
F_STAVKA_KR = ROOT / "docs/issledovaniya/2026-10-30_kluchevaya_stavka_2025_2026.csv"
F_STAVKA_VETKI = ROOT / "docs/plany/diap/stavka_klyuchevaya.csv"
KESH_PO_UMOLCHANIYU =ROOT / "docs/plany/diap/vyhod/m"
UMOLCHANIE = dict(okno="rasshir", pereotbor="god", ob_ekt="po_bumage", ansambl=10, kriterij="sharp",
                  komissiya_otbora=0.0040, min_sdelok=0, setka="polnaya", setka_uslovie=None, sostav="vse",
                  vesa="ravnye_17", nechestnoe_okno=False)
# Поля круга 1, которых нет в UMOLCHANIE (их значение по умолчанию не входит в хэш описания — хэши круга 0 прежние):
# strategiya ("S5"/"S6" — вариант для одной стратегии), ansambl_po_raznym_ryadam (True — K лучших с разными рядами на окне).
# Поля круга 2 (карточка K2): vybor_ex / vybor_sig = "blok" (m_blok.py); sostav = "po_srednemu_setki_okna".
# Поля круга 3 (карточка K3): vybor_ex / vybor_sig = "blok_obshchij" (m_obshchij.py: одна точка на все бумаги);
# min_dolya_let — допускаются конфигурации, у которых доля прибыльных лет окна не меньше этого числа.
POLYA_KRUGA1 = ("strategiya", "ansambl_po_raznym_ryadam", "vybor_ex", "vybor_sig", "min_dolya_let")
DOPUSTIMO = dict(okno=("rasshir", "poslednie_2_let", "poslednie_3_let", "poslednie_5_let", "fiks_do_2021"),
                 pereotbor=("god", "polgoda", "kvartal"), ob_ekt=("po_bumage", "obshchie"), ansambl=(1, 5, 10, 20, "vse"),
                 kriterij=("sharp", "dohodnost", "dohodnost_k_prosadke", "dolya_pribylnyh_let", "dolya_pribylnyh_bumag"),
                 komissiya_otbora=(0.0005, 0.0010, 0.0020, 0.0040), setka=("polnaya", "uzkaya"),
                 sostav=("vse", "tolko_pribylnye_na_okne", "po_srednemu_setki_okna"), vesa=("ravnye_17",))
STRAT = (("S5", "S5_PivotPoints"), ("S6", "S6_VWAP"))
POKAZ = RE.POKAZ
PLANKI = (("П5", 0.05), ("П10", 0.10), ("П20", 0.20), ("П50", 0.50))
MIN_BAROV_OKNA = 30
START_OTBORA, KONEC_OTBORA = pd.Timestamp("2022-01-01"), pd.Timestamp("2026-01-01")
FIKS_DATA = pd.Timestamp("2022-01-01")


def normirovat(v):
    """Полный вариант: умолчания + проверка полей (неизвестное поле или значение вне допустимых — ValueError)."""
    v = {**UMOLCHANIE, **(json.loads(v) if isinstance(v, str) else dict(v))}
    for k in v:
        if k not in UMOLCHANIE and k not in ("imya", "chestnyj") + POLYA_KRUGA1:
            raise ValueError(f"поле варианта {k!r} неизвестно")
    for k, dop in DOPUSTIMO.items():
        if v[k] not in dop:
            raise ValueError(f"{k}={v[k]!r}: допустимо {dop}")
    if v["setka"] == "uzkaya" and not v["setka_uslovie"]:
        raise ValueError("setka=uzkaya требует setka_uslovie")
    if v.get("strategiya", "S5") not in ("S5", "S6"):
        raise ValueError(f"strategiya={v['strategiya']!r}: допустимо S5, S6")
    if v["kriterij"] == "dolya_pribylnyh_bumag" and v["ob_ekt"] != "obshchie":
        raise ValueError("kriterij=dolya_pribylnyh_bumag — только для ob_ekt=obshchie")
    if v.get("ansambl_po_raznym_ryadam") and v["ansambl"] == "vse":
        raise ValueError("ansambl_po_raznym_ryadam — только для числового ансамбля")
    for k in ("vybor_ex", "vybor_sig"):
        if k in v and (v[k] not in OB.VYBOR or v["ob_ekt"] != "po_bumage" or v["ansambl"] == "vse"):
            raise ValueError(f"{k}: допустимо только {OB.VYBOR} при ob_ekt=po_bumage и числовом ансамбле")
    if len({v[k] for k in ("vybor_ex", "vybor_sig") if k in v}) > 1:
        raise ValueError("vybor_ex и vybor_sig: оба 'blok' или оба 'blok_obshchij', смешивать нельзя")
    if "min_dolya_let" in v and not (isinstance(v["min_dolya_let"], (int, float)) and 0 < v["min_dolya_let"] <= 1):
        raise ValueError(f"min_dolya_let={v['min_dolya_let']!r}: допустимо число в (0; 1]")
    v["chestnyj"] = not v["nechestnoe_okno"]  # окно, включающее период после T, — потолок, не результат
    return v


hash_opisaniya = RE.hash_opisaniya
# Режим дат: переотбор с `nachalo` по `konec` включительно, одни параметры (okno=fiks_do_2021) — по данным до `fiks`.
REZHIM_TEST = dict(nachalo=START_OTBORA, konec=KONEC_OTBORA, fiks=FIKS_DATA)


def daty_pereotbora(v, rezhim=None):
    r = rezhim or REZHIM_TEST
    if v["okno"] == "fiks_do_2021":
        return [r["fiks"]]
    mes = {"god": 12, "polgoda": 6, "kvartal": 3}[v["pereotbor"]]
    return list(pd.date_range(r["nachalo"], r["konec"], freq=pd.DateOffset(months=mes)))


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
    if v.get("min_dolya_let"):  # доля прибыльных лет окна (годы с ≥ 60 барами) не меньше порога
        valid = valid & (st_u[index, 6] / np.maximum(st_u[index, 7], 1.0) >= v["min_dolya_let"])
    return sc_u[index], sec_u[index], valid, st_u[index]


def _top_raznye(score, sec, valid, k, pos, index, a, b):
    """k лучших среди конфигураций с разными рядами позиций НА ОКНЕ [a, b): конфигурации с одним рядом кэша (index) и с
    одинаковым срезом pos[:, a:b] — одна (остаётся лучшая: выше оценка, затем вторичный ключ, затем меньший номер)."""
    cand = np.flatnonzero(valid)
    seen_u, seen_okno, res = set(), set(), []
    for c in cand[np.lexsort((cand, -sec[cand], -score[cand]))]:
        u = int(index[c])
        if u in seen_u:
            continue
        seen_u.add(u)
        kl = np.asarray(pos[u, a:b]).tobytes()
        if kl in seen_okno:
            continue
        seen_okno.add(kl)
        res.append(int(c))
        if len(res) == k:
            break
    return res


def _top_raznye_obshchie(kesh, s, okna, score, sec, valid, k):
    """Общие параметры, k лучших с разными рядами: конфигурации считаются одной, если на КАЖДОЙ бумаге их ряд кэша один или
    срез позиций на окне отбора [a, b) побайтно одинаков (карточка K2, вариант 213; оставляется лучшая — выше оценка, затем
    вторичный ключ, затем меньший номер). Бумаги с окном короче MIN_BAROV_OKNA в сравнении не участвуют."""
    cand = np.flatnonzero(valid)
    tik = [t for t, (a, b) in okna.items() if b - a >= MIN_BAROV_OKNA]
    pi = {t: kesh.poz(s, t) for t in tik}
    seen_u, seen_okno, res = set(), set(), []
    for c in cand[np.lexsort((cand, -sec[cand], -score[cand]))]:
        u = tuple(int(pi[t][1][c]) for t in tik)
        if u in seen_u:
            continue
        seen_u.add(u)
        kl = b"".join(np.asarray(pi[t][0][pi[t][1][c], okna[t][0]:okna[t][1]]).tobytes() for t in tik)
        if kl in seen_okno:
            continue
        seen_okno.add(kl)
        res.append(int(c))
        if len(res) == k:
            break
    return res


def vybrat_po_bumage(kesh, S, s, t, a, b, v, maska, tochki=None):
    """K лучших конфигураций бумаги в окне [a, b). tochki — точки слоя исполнения / сигнальная точка, выбранные один раз на
    все бумаги (m_obshchij.vybrat_tochki); нужны, если vybor_ex / vybor_sig = "blok_obshchij" (иначе — ошибка вызова)."""
    if v["ansambl"] == "vse":  # без отбора: голосуют все конфигурации сетки варианта
        return [int(c) for c in np.flatnonzero(maska)]
    if b - a < MIN_BAROV_OKNA:
        return []
    sc, sec, valid, _ = _ocenki_bumagi(kesh, S, s, t, a, b, v, maska)
    if OB.obshchij(v):  # одна точка на все 17 бумаг (m_obshchij.py); K лучших — по бумаге внутри неё
        if tochki is None:
            raise ValueError("blok_obshchij: точки не выбраны (m_obshchij.vybrat_tochki)")
        valid = valid & OB.maska_tochek(kesh.razmer(s), tochki)
    elif v.get("vybor_ex") or v.get("vybor_sig"):  # K лучших — только внутри лучшей точки блока (m_blok.py)
        valid = B.suzit_blok(valid, sc, kesh.razmer(s), v.get("vybor_ex"), v.get("vybor_sig"))
    if v.get("ansambl_po_raznym_ryadam"):
        pos, index = kesh.poz(s, t)
        return _top_raznye(sc, sec, valid, v["ansambl"], pos, index, a, b)
    return _top(sc, sec, valid, v["ansambl"])


def vybrat_obshchie(kesh, S, s, okna, v, maska):
    """Одни параметры на все бумаги: лучший средний ранг по бумагам (критерий задаёт ранг). Для доли прибыльных лет —
    средняя по бумагам доля прибыльных лет (вторично средний Шарп). Для dolya_pribylnyh_bumag (толкование 4 карточки K1) —
    доля бумаг с чистой доходностью окна выше нуля, при равенстве лучший средний ранг по Шарпу, затем меньший номер.
    Допустимость — по каждой бумаге; недопустимой конфигурации ранг хуже всех. ansambl="vse" — все конфигурации маски."""
    if v["ansambl"] == "vse":
        return [int(c) for c in np.flatnonzero(maska)]
    nc = kesh.chislo_konfig(s)
    kr = v["kriterij"]

    def top(score, sec):
        if v.get("ansambl_po_raznym_ryadam"):
            return _top_raznye_obshchie(kesh, s, okna, score, sec, maska, v["ansambl"])
        return _top(score, sec, maska, v["ansambl"])
    vo = {**v, "kriterij": "sharp"} if kr == "dolya_pribylnyh_bumag" else v
    acc, acc2, nt = np.zeros(nc), np.zeros(nc), 0
    for t, (a, b) in okna.items():
        if b - a < MIN_BAROV_OKNA:
            continue
        sc, sec, valid, st = _ocenki_bumagi(kesh, S, s, t, a, b, vo, maska)
        nt += 1
        if kr == "dolya_pribylnyh_let":
            acc += np.where(valid, st[:, 2] > 0, 0.0)
            acc2 += np.where(valid, YD.ocenki(st, b - a, "sharp")[0], 0.0)
            continue
        r = rankdata(np.where(valid, -sc, np.inf), method="average")
        acc2 += np.where(valid, r, nc + 1.0)
        if kr == "dolya_pribylnyh_bumag":
            acc += np.where(valid, st[:, 2] > 0, 0.0)
    if not nt:
        return []
    if kr == "dolya_pribylnyh_let":
        return top(acc / nt, acc2 / nt)
    if kr == "dolya_pribylnyh_bumag":
        return top(acc / nt, -acc2 / nt)
    return top(-acc2 / nt, np.zeros(nc))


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


def _sostav_torguyut(kesh, S, s, okna_k, v, maska):
    """sostav = po_srednemu_setki_okna: бумаги (среди ВСЕХ бумаг кэша) со средним по сетке Шарпом окна строго выше медианы;
    бумага с окном короче MIN_BAROV_OKNA в медиану не входит и не торгуется."""
    srednie = {}
    for t, (a, b) in okna_k.items():
        if b - a >= MIN_BAROV_OKNA:
            srednie[t] = B.srednij_sharp_setki(S.poluchit(kesh, s, t, a, b, v["komissiya_otbora"]), kesh.poz(s, t)[1],
                                               b - a, maska)
    return B.vyshe_mediany(srednie)


def pozicii_strategii(kesh, s, v, S=None, tikery=None, karta=None, rezhim=None):
    """{бумага: (номер первого бара, позиции int8)} стратегии s по варианту v (нормализованному); rezhim — даты переотбора
    (по умолчанию REZHIM_TEST). Состав по среднему сетки и точки blok_obshchij считаются по всем бумагам кэша, торгуются
    бумаги из tikery."""
    S = S or Statistiki()
    tikery = tikery or kesh.tikery
    po_srednemu = v["sostav"] == "po_srednemu_setki_okna"
    obshchij = OB.obshchij(v)
    vse = kesh.tikery if (po_srednemu or obshchij) else tikery
    Ts = daty_pereotbora(v, rezhim)
    maska = kesh.maska_setki(s, v["setka_uslovie"] if v["setka"] == "uzkaya" else None)
    iTs = {t: [data_v_indeks(kesh.daty(t), T) for T in Ts] for t in vse}
    okna = [{t: okno_otbora(kesh.daty(t), T, v, _konec_perioda(iTs[t], k, len(kesh.daty(t))) if
                            v["nechestnoe_okno"] else None, kesh.warmup) for t in vse} for k, T in enumerate(Ts)]
    itog = {t: (iTs[t][0], np.zeros(len(kesh.daty(t)) - iTs[t][0], dtype=np.int8)) for t in tikery}
    for k in range(len(Ts)):
        obsh = vybrat_obshchie(kesh, S, s, okna[k], v, maska) if v["ob_ekt"] == "obshchie" else None
        torguyut = _sostav_torguyut(kesh, S, s, okna[k], v, maska) if po_srednemu else None
        tochki = OB.vybrat_tochki(kesh, S, s, okna[k], v, maska, MIN_BAROV_OKNA) if obshchij else None
        for t in tikery:
            a, b = okna[k][t]
            if torguyut is not None and t not in torguyut:
                cfgs = []
            else:
                cfgs = obsh if obsh is not None else vybrat_po_bumage(kesh, S, s, t, a, b, v, maska, tochki)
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


def planka_po_mere(m, sharpe_vyshe_nulya):
    """Планка по мере: П5…П50 — мера не выше предела (граница включена: «≤»); иначе П0, если Шарп выше нуля (строго), иначе «нет»."""
    return next((p for p, lim in PLANKI if m <= lim), "П0" if sharpe_vyshe_nulya else "нет")


def mera(znach, celi):
    """(отклонения 12 показателей S5 затем S6, мера, планка). Отклонение = |значение − цель| / |цель|."""
    otkl = [abs(z - c) / abs(c) for s in ("S5", "S6") for z, c in zip(znach[s], celi[s])]
    m = max(otkl)
    return otkl, m, planka_po_mere(m, znach["S5"][0] > 0 and znach["S6"][0] > 0)


def mera_strategii(znach_s, celi_s):
    """(6 отклонений, мера стратегии = наибольшее из них, планка стратегии: П50…П5 по мере, П0 — Шарп стратегии выше нуля)."""
    otkl = [abs(z - c) / abs(c) for z, c in zip(znach_s, celi_s)]
    m = max(otkl)
    return otkl, m, planka_po_mere(m, znach_s[0] > 0)


def pokazateli(frames, rf, konec=O.P1_END):
    """{S5: [6 показателей], S6: [...]} по таблицам позиций (определения Д-008 п. 2; l7_ocenka.ocenit); только для стратегий в frames."""
    return {s: [float(O.ocenit(frames[s], rf, s, konec)[2][k]) for k in POKAZ] for s, _ in STRAT if s in frames}


_K = {}


def _rabotnik(a):
    papka, s, t, v = a
    if papka not in _K:
        _K[papka] = Kesh(papka)
    return t, pozicii_strategii(_K[papka], s, v, tikery=[t])[t]


def pozicii_parallel(kesh, s, v, processy=1):
    """pozicii_strategii; при processy > 1, отборе по бумаге и кэше из папки — по бумагам в процессах (spawn). Общие параметры,
    состав по среднему сетки и blok_obshchij считаются по всем бумагам сразу — в одном процессе."""
    vse_bumagi = v["ob_ekt"] == "obshchie" or v["sostav"] == "po_srednemu_setki_okna" or OB.obshchij(v)
    if processy <= 1 or vse_bumagi or not kesh.papka:
        return pozicii_strategii(kesh, s, v)
    with mp.get_context("spawn").Pool(processy) as p:
        return dict(p.map(_rabotnik, [(str(kesh.papka), s, t, v) for t in kesh.tikery]))


def strategii_varianta(v):
    """[(S5, имя), (S6, имя)] или одна из них, если вариант задан для одной стратегии (поле strategiya)."""
    return [(s, sn) for s, sn in STRAT if v.get("strategiya") in (None, s)]


def vychislit(kesh, v, S=None, processy=1, imya="variant"):
    """Позиции стратегий варианта → таблицы позиций {S5: DataFrame, S6: DataFrame} (одна, если задано strategiya)."""
    v = normirovat(v)
    if processy > 1:
        return {s: tablica_pozicij(kesh, pozicii_parallel(kesh, s, v, processy), sn, imya)
                for s, sn in strategii_varianta(v)}
    S = S or Statistiki()
    return {s: tablica_pozicij(kesh, pozicii_strategii(kesh, s, v, S), sn, imya) for s, sn in strategii_varianta(v)}


def schitat(kesh, v, rf, celi, v_reestr=None, S=None, put_reestr=F_REESTR, imya="variant", processy=1):
    v = normirovat(v)
    if v_reestr is not None:
        RE.razreshit_zapis(RE.rezhim_kesha(kesh), put_reestr)  # режим «годы до теста» в реестр не пишет: отказ до расчёта
    fr = vychislit(kesh, v, S, processy, imya=imya)
    z = pokazateli(fr, rf)
    if v.get("strategiya"):
        otkl, m, planka = mera_strategii(z[v["strategiya"]], celi[v["strategiya"]])
    else:
        otkl, m, planka = mera(z, celi)
    zap = (RE.zapisat_reestr(v, z, otkl, m, planka, v_reestr, put_reestr, rezhim=RE.rezhim_kesha(kesh))
           if v_reestr is not None else None)
    return {"pokazateli": z, "otkloneniya": otkl, "mera": m, "planka": planka, "reestr": zap, "tablicy": fr}


KOLONKI_REESTRA, DOBAVLENNYE = RE.KOLONKI_REESTRA, RE.DOBAVLENNYE
migrirovat_reestr, zapisat_reestr, ZapisVRezhimeValidacii = RE.migrirovat_reestr, RE.zapisat_reestr, RE.ZapisVRezhimeValidacii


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
