"""Ц6: числа пакета «для лучшего варианта» — таблица 17 бумаг, Шарп по годам, устойчивость на проверке V по сохранённым файлам открытия.

Бары не читаются: вход — `dni.parquet`, `sdelki.csv`, `opisanie.json` из `cel/vorota/<№>/`; разработка R пересчитывается движком в режиме
`razrabotka` (≤ 30.12.2021). Показатели — только через `c_pokazateli` (одно определение, Д7). Файл не входит в маску `c_*.py` (`sha_koda`)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_pokazateli as PK  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_stress as ST  # noqa: E402

SEED = 20261206           # зерно бутстрапа (записывается в md)
POVTOROV = 2000
SREDNYAYA_DLINA_BLOKA = 10
KOL_BUMAG = ("dohodnost_pct", "prosadka_pct", "dolya_pribylnyh_dnej_pct", "ekspoziciya_pct", "sdelok_vhodov_v_god", "summa_net")
SVERKA_KLYUCHI = ("sharpe_ew", "dohodnost_pct", "prosadka_pct", "dolya_pribylnyh_dnej_pct", "ekspoziciya_pct", "sdelok_vhodov_v_god")
GODY_R, GODY_V = tuple(range(2015, 2022)), (2022, 2023, 2024, 2025)
NULEVYE = ("net", "eksp", "vhody", "oborot", "komissiya")


def zagruzit_otkrytie(nomer_otk, papka):
    """(dni, sdelki, opisanie) сохранённого открытия `vorota/<№>/` (дни ≥ 03.01.2022, сделки с входом ≥ 2022)."""
    d = Path(papka) / "vorota" / str(nomer_otk)
    dni = pd.read_parquet(d / "dni.parquet")
    dni["den"] = pd.to_datetime(dni["den"])
    sdelki = pd.read_csv(d / "sdelki.csv", parse_dates=["vhod", "vyhod"])
    return dni, sdelki, json.loads((d / "opisanie.json").read_text(encoding="utf-8"))


def dni_razrabotki(op, dannye=None, dvizhok=None, puti=None):
    """Дневная таблица варианта на разработке (режим `razrabotka`, бары ≤ 30.12.2021; прогрев с 2014 года)."""
    if dannye is None:
        import c_dannye as dannye
    if dvizhok is None:
        import c_dvizhok as dvizhok
    rynok = dannye.zagruzit("razrabotka", op["tf"], kesh=True, puti=puti)
    return dvizhok.poschitat(rynok, op)["dni"], list(rynok["bumagi"])


def tablica_bumag(dni, okno, bumagi):
    """(по бумагам, среднее по 17): шесть столбцов `KOL_BUMAG` плюс `vhodov`, `dnej_v_pozicii`; среднее — по всем 17."""
    pb = PK.po_bumagam(dni, okno, bumagi)
    return pb, pb.mean()


def sverka_srednego(sred, pok, tochnost=1e-6):
    """({ключ: (среднее таблицы, число из `pok`, расхождение)}, все ≤ допуска): пять средних строки «среднее по 17» против `pok` —
    словаря показателей или строки csv (`pok[ключ]`, пусто — расхождение ∞)."""
    itog = {}
    for k in SVERKA_KLYUCHI[1:]:
        x, y = float(sred[k]), RE.chislo(pok.get(k))
        itog[k] = (x, y, abs(x - y) if not math.isnan(y) else math.inf)
    return itog, all(v[2] <= tochnost + 1e-9 for v in itog.values())


def sharpe_po_godam(dni, stavka, okno, bumagi, gody):
    """Строки по календарным годам: срез общего ряда портфеля окна (раздел 4 контракта; L года = дней среза/365,25).
    `[{god, a, b, n_dnej, sharpe_ew, dohodnost_pct, vhodov}]`; доходность — Σ r за срез в % (для полного года — за год)."""
    rp = PK.ryad_portfelya(dni, stavka, okno, bumagi)
    out = []
    for g in gody:
        a, b = max(pd.Timestamp(g, 1, 1), pd.Timestamp(okno[0])), min(pd.Timestamp(g, 12, 31), pd.Timestamp(okno[1]))
        s = PK.srez_goda(rp, a, b)  # одно определение среза (ДОП3 раздел 5): здесь формулы нет
        vh = int(dni[(dni["den"] >= a) & (dni["den"] <= b)]["vhody"].sum())
        out.append({"god": g, "a": a, "b": b, **s, "vhodov": vh})
    return out


def _bez_odnoj(dni, stavka, okno, bumagi, t):
    """Ряд бумаги `t` обнулён, делитель остаётся 17 (бумага остаётся в списке)."""
    d = dni.copy()
    d.loc[d["ticker"] == t, list(NULEVYE)] = 0.0
    return PK.pokazateli(d, stavka, okno, bumagi)


def bez_bumag(dni, stavka, okno, bumagi, strategiya):
    """[(бумага, Шарп, мера, доходность %)] — без каждой бумаги по очереди (делитель 17)."""
    out = []
    for t in bumagi:
        pok = _bez_odnoj(dni, stavka, okno, bumagi, t)
        out.append((t, pok["sharpe_ew"], PK.mera(strategiya, pok), pok["dohodnost_pct"]))
    return out


def _sharpy_vyborok(idx, excess, total, mnozhitel):
    e, t = excess[idx], total[idx]
    sd = t.std(axis=1, ddof=1)
    return np.where(sd > PK.EPS_STD, e.mean(axis=1) * mnozhitel / np.where(sd > PK.EPS_STD, sd, 1.0), 0.0)


def _indeksy_bloka(rng, povtorov, n, srednyaya):
    """Стационарный блочный бутстрап (Политис–Романо): блок обрывается с вероятностью 1/srednyaya, следующий начинается в случайном дне."""
    novyj = rng.random((povtorov, n)) < 1.0 / srednyaya
    novyj[:, 0] = True
    start = rng.integers(0, n, size=(povtorov, n))
    poz = np.arange(n)
    posl = np.maximum.accumulate(np.where(novyj, poz, 0), axis=1)
    return (np.take_along_axis(start, posl, axis=1) + (poz - posl)) % n


def butstrap(total, excess, L, seed, povtorov=POVTOROV, srednyaya=SREDNYAYA_DLINA_BLOKA):
    """Бутстрап дневного ряда портфеля: {"prostoj"|"blochnyj": {dolya_0, dolya_05, dolya_1, p5, p50, p95}}. Шкала Шарпа — √(n/L) исходного ряда.
    `seed` обязателен: одно зерно — тот же результат (простой и блочный берут независимые потоки seed и seed+1)."""
    total, excess = np.asarray(total, dtype=float), np.asarray(excess, dtype=float)
    n, mn = len(total), math.sqrt(len(total) / L)
    rng_p, rng_b = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    idx = {"prostoj": rng_p.integers(0, n, size=(povtorov, n)), "blochnyj": _indeksy_bloka(rng_b, povtorov, n, srednyaya)}
    itog = {}
    for imya, ix in idx.items():
        s = _sharpy_vyborok(ix, excess, total, mn)
        p = np.percentile(s, [5, 50, 95])
        itog[imya] = {"dolya_0": float((s > 0).mean()), "dolya_05": float((s > 0.5).mean()), "dolya_1": float((s > 1.0).mean()),
                      "p5": float(p[0]), "p50": float(p[1]), "p95": float(p[2])}
    return itog


def _bez_sdelok(dni, sdelki, ix, stavka, okno, bumagi):
    """Шарп ряда без сделок `ix`: результат сделки снят в день её выхода (открытая — в последний день ряда бумаги)."""
    d = dni.set_index(["ticker", "den"]).sort_index()
    s = sdelki.iloc[list(ix)]
    posl = dni.groupby("ticker")["den"].max()
    den = s["vyhod"].dt.normalize().where(s["vyhod"].notna(), s["ticker"].map(posl))
    snyat = pd.DataFrame({"ticker": s["ticker"].to_numpy(), "den": den.to_numpy(), "x": s["rezultat"].to_numpy()}).groupby(["ticker", "den"])["x"].sum()
    d.loc[snyat.index, "net"] = d.loc[snyat.index, "net"].to_numpy() - snyat.to_numpy()
    return PK.pokazateli(d.reset_index(), stavka, okno, bumagi)["sharpe_ew"]


def vklad_sdelok(sdelki, dni, stavka, okno, bumagi):
    """Вклад лучших сделок: доли 1 % и 5 % лучших в сумме результатов; Шарп без лучшей сделки, без лучших 1 % и без лучших 5 %; сверка Σ результатов
    с Σ net. `k1` и `k5` — одно определение «лучших» (`c_stress.bez_luchshih_sdelok`, ДОП4 раздел 6: k = max(1, round(доля·N)))."""
    rez = sdelki["rezultat"].to_numpy(dtype=float)
    n, summa = len(rez), float(rez.sum())
    k1, (d5, k5) = ST.bez_luchshih_sdelok(dni, sdelki, okno)[1], ST.bez_luchshih_sdelok(dni, sdelki, okno, dolya=0.05)
    por = np.argsort(-rez, kind="stable")
    dolya = lambda k: float(rez[por[:k]].sum() / summa) if summa > 0 else math.nan  # noqa: E731
    return {"sdelok": n, "k1": k1, "k5": k5, "summa_rezultatov": summa, "summa_net": float(dni["net"].sum()),
            "dolya_1": dolya(k1), "dolya_5": dolya(k5),
            "sharpe_bez_luchshej": _bez_sdelok(dni, sdelki, por[:1], stavka, okno, bumagi),
            "sharpe_bez_1": _bez_sdelok(dni, sdelki, por[:k1], stavka, okno, bumagi),
            "sharpe_bez_5": PK.pokazateli(d5, stavka, okno, bumagi)["sharpe_ew"]}  # тот же ряд, что в строке «Шарп без 5% сд.» отчёта (c_stress)


def spravochno(dni, stavka, okno, bumagi, sharpe_diss):
    """Справочно: Шарп основного ряда ставки, ряда диссертации (из `vorota.csv`) и без вычета ставки (среднее и std по `r`)."""
    rp = PK.ryad_portfelya(dni, stavka, okno, bumagi)
    L = ((pd.Timestamp(okno[1]) - pd.Timestamp(okno[0])).days + 1) / PK.GODOV_DNEJ
    r = rp["r"].to_numpy()
    return {"sharpe_osnovnoj": PK.pokazateli(dni, stavka, okno, bumagi)["sharpe_ew"], "sharpe_diss": sharpe_diss,
            "sharpe_bez_stavki": PK._sharpe(r, r, math.sqrt(len(r) / L))}


def ryad_dlya_butstrapa(dni, stavka, okno, bumagi):
    """(total, excess, L) дневного ряда портфеля окна."""
    rp = PK.ryad_portfelya(dni, stavka, okno, bumagi)
    return rp["total"].to_numpy(), rp["excess"].to_numpy(), ((pd.Timestamp(okno[1]) - pd.Timestamp(okno[0])).days + 1) / PK.GODOV_DNEJ
