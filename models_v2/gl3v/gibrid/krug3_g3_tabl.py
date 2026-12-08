"""Таблицы листа Г круга 3 (К05): REZ, ZNACH, SLOI, VYHODNYE, VKLAD_*, BEZ_DAT и реестры попыток и открытий (только таблицы, счёт — `krug3_g3`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import krug2_pul_tabl as PT, metr, potolki as POT, pravila_p as PP, znach as Z
from .krug1 import CELI, PERIODY, ZERNA, m17_per

POMETKA = "отбор по full на уровне семейств"
IMENA_D = [f"{p}_D" for p in PP.IMENA]
VARIANTY = ["A2", "G3", "G3_bez_V", "E_bez_D", "D_posle_smesi"] + IMENA_D + ["G3_P2exp_ur"]  # 14; A2_D — ступень «Д» лестницы
LESTNICA = (("A2", "A2"), ("D", "A2_D"), ("E", "G3_bez_V"), ("V", "G3"))
YACHEJKI = {1: "vyh_d1_tp0", 2: "vyh_d0_tp1", 3: "vyh_d1_tp1"}
DATY_CELI = ("2022-02-24", "2022-02-25")


def kol(h: int, komponenta: str):
    """Столбец (или три зерна LightGBM h5 — число записки) компоненты."""
    return ZERNA if (komponenta == "lgbm" and h == 5) else f"f_{komponenta}"


def luchshie(komp) -> dict:
    return {per: min((x for x in komp if x["period"] == per), key=lambda x: x["m17"]) for per in PERIODY}


def _srez(Pf, Pt, per):
    return Pt if per == "T2019" else Pf


def rez(h, Pf, Pt, komp) -> list:
    """Строки REZ: вариант × срез; к цели, к основе A2 (круг 1), к лучшей базовой компоненте среза."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        a2 = m17_per(P, "f_A2", per)
        for imya in VARIANTY:
            m = m17_per(P, f"f_{imya}", per)
            rows.append(dict(h=h, period=per, pravilo=imya, m17=m, cel=cel, ot_celi=m - cel, ot_celi_pct=100 * (m / cel - 1), osnova="A2", m17_osnovy=a2,
                             ot_osnovy=m - a2, ot_osnovy_pct=100 * (m / a2 - 1), luchshaya=b["komponenta"], m17_luchshej=b["m17"], ot_luchshej=m - b["m17"],
                             ot_luchshej_pct=100 * (m / b["m17"] - 1)))
    return rows


def znach(h, Pf, Pt) -> list:
    """Г3, Г3 без В и основа A2 против HAR-J (У-08) на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    rows = []
    for imya in ("G3", "G3_bez_V", "A2"):
        c = f"f_{imya}"
        rows += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf, c, h)), dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf, c, h, bez_2022=True)),
                 dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt, c, h, god=(2019, 2019)))]
    return rows


def sloi(h, Pf, Pt, komp) -> list:
    """Лестница A2 → Д → Э → В: М17 ступени, приращение к предыдущей, к основе, к цели, к лучшей компоненте; справочно — D1 поверх A2 круга 2."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        a2, prev = m17_per(P, "f_A2", per), None
        for sloj, imya in LESTNICA + (("D1_A2_krug2_spravochno", "D1_A2"),):
            m = m17_per(P, f"f_{imya}", per)
            pr = np.nan if sloj == "A2" else (m - a2 if imya == "D1_A2" else m - prev)  # справочная ступень — к A2, остальные — к предыдущей
            rows.append(dict(h=h, period=per, sloj=sloj, ryad=imya, m17=m, prirashchenie=pr, ot_osnovy_pct=100 * (m / a2 - 1), cel=cel,
                             ot_celi_pct=100 * (m / cel - 1), m17_luchshej=b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1)))
            prev = m if imya != "D1_A2" else prev
    return rows


def m17_podvyborki(P, col, maska):
    """М17 на строках маски (определение Д7 — среднее по бумагам среднего QLIKE бумаги): (М17, число бумаг, число строк)."""
    L = metr.poteri(P, col)
    m = maska & L.notna()
    q = L[m].groupby(P.loc[m, "ticker"]).mean()
    return (float(q.mean()) if len(q) else np.nan), int(len(q)), int(m.sum())


def vyhodnye(h, Pf, Pt) -> pd.DataFrame:
    """Множители ячеек слоя В по месяцам (full) и М17 на строках выходных сессий до (Э) и после (Г3) слоя В."""
    rows = []
    for c, nm in YACHEJKI.items():
        x = Pf[Pf["v_yach"] == c]
        for mes, y in x.groupby(x["date"].dt.strftime("%Y-%m")):
            y = y.sort_values("date")
            rows.append(dict(h=h, razdel="mnozhitel", period="full", yachejka=nm, mesyac=mes, n_strok=len(y), n_izvestnyh=int(y["v_n"].max()),
                             mnozhitel_sred=float(y["v_mnozh"].mean()), mnozhitel_posl=float(y["v_mnozh"].iloc[-1])))
    for per, P, gody in (("full", Pf, (2025, 0)), ("T2019", Pt[Pt["date"].dt.year == 2019], (2019,))):
        god = P["date"].dt.year
        podv = [("vyhodnoj", P["v_yach"] > 0), ("ostalnye", P["v_yach"] == 0)] + [(nm, P["v_yach"] == c) for c, nm in YACHEJKI.items()]
        for nm, mk in podv:
            for g in gody:
                a, nb, ns = m17_podvyborki(P, "f_G3_bez_V", mk & ((god == g) if g else True))
                b = m17_podvyborki(P, "f_G3", mk & ((god == g) if g else True))[0]
                if ns:
                    rows.append(dict(h=h, razdel="m17", period=per, podvyborka=nm, god=g, n_strok=ns, n_bumag=nb, m17_do=a, m17_posle=b, razn=b - a, razn_pct=100 * (b / a - 1)))
    return pd.DataFrame(rows)


def vklad_god_mes(h, Pf) -> pd.DataFrame:
    """Вклад в М17 по годам и месяцам (месяц 0 — год): базовые компоненты, A2 и ступени лестницы; разность к A2."""
    v = POT.vklad(Pf, ["f_harj", "f_lgbm", "f_xgb", "f_A2", "f_A2_D", "f_G3_bez_V", "f_G3"])
    v["ryad"] = v["ryad"].str[2:]
    a2 = v[v["ryad"] == "A2"].set_index(["god", "mes"])["vklad"]
    v["razn_k_A2"] = v["vklad"] - a2.reindex(pd.MultiIndex.from_frame(v[["god", "mes"]])).to_numpy()
    return v.assign(h=h)[["h", "ryad", "god", "mes", "vklad", "dolya", "dolya_strok", "razn_k_A2"]]


def vklad_dat_h(h, Pf, komp) -> pd.DataFrame:
    """30 дат прогноза с наибольшим вкладом в М17 full: Г3, A2 и лучшая базовая компонента full."""
    b = luchshie(komp)["full"]["komponenta"]
    return pd.concat([PT.vklad_dat(Pf, kol(h, c) if c == b else f"f_{c}", 30).assign(ryad=r, h=h) for r, c in (("G3", "G3"), ("A2", "A2"), (b, b))])[["h", "ryad", "rang", "data", "vklad", "dolya"]]


def bez_dat(h, Pf, komp) -> list:
    """М17 Г3, A2 и лучшей базовой компоненты (full) без строк с датой цели 24 и 25.02.2022 — справочно, «не кандидат»; доля расстояния до цели, которую держат эти строки."""
    b, cel = luchshie(komp)["full"]["komponenta"], CELI[("full", h)]
    m = Pf["tp"].isin([pd.Timestamp(d) for d in DATY_CELI])
    rows = []
    for nm, col in (("G3", "f_G3"), ("A2", "f_A2"), (b, kol(h, b))):
        x, y = metr.m17(Pf, col), metr.m17(Pf[~m], col)
        rows.append(dict(h=h, ryad=nm, m17=x, m17_bez=y, strok_udaleno=int(m.sum()), razn=x - y, cel=cel, ot_celi=x - cel, dolya_rasstoyaniya=(x - y) / (x - cel),
                         pometka="справочно, не кандидат"))
    return rows


def sverka_m17(h, Pf, Pt) -> list:
    """М17 основы, D1 поверх A2 и сырых правил пула (без Д) на трёх срезах — для сверки с кругами 1 и 2."""
    rows = []
    for per in PERIODY:
        P = _srez(Pf, Pt, per)
        rows += [dict(h=h, period=per, rjad=r, m17=m17_per(P, c, per)) for r, c in [("A2", "f_A2"), ("D1_A2", "f_D1_A2")] + [(p, f"f_raw_{p}") for p in PP.IMENA[1:]]]
    return rows


def popytki(rez_df: pd.DataFrame) -> pd.DataFrame:
    """Попытки листа: все варианты, кроме основы A2 (она в круге 1); нумерация локальная; пометка — на всех числах."""
    r = rez_df[rez_df["pravilo"] != "A2"]
    d = pd.DataFrame(dict(nomer=np.arange(1, len(r) + 1), krug=3, kartochka="K05", pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(),
                          m17=r["m17"].to_numpy(), pometka=POMETKA))
    return d


def otkrytiya(pop: pd.DataFrame, reg_dir) -> pd.DataFrame:
    """Нарастающий счёт открытий листа с итога круга 1 (как лист П): пара «правило × срез» — full и T2019, число — пара × горизонт; full_bez2022 — срез."""
    k1pop, k1otk = pd.read_csv(reg_dir / "POPYTKI.csv"), pd.read_csv(reg_dir / "OTKRYTIYA.csv")
    k1 = k1pop[(k1pop["krug"] == 1) & k1pop["period"].isin(["full", "T2019"])]
    seen, last = set(zip(k1["pravilo"], k1["period"])), k1otk[k1otk["krug"] == 1].iloc[-1]
    n = {"full": int(last["nakop_pary_full"]), "T2019": int(last["nakop_pary_T2019"])}
    ch = {"full": int(last["nakop_chisla_full"]), "T2019": int(last["nakop_chisla_T2019"])}
    rows = []
    for r in pop[pop["period"].isin(["full", "T2019"])].sort_values(["period", "gorizont"], kind="stable").itertuples():
        if (r.pravilo, r.period) not in seen:
            seen.add((r.pravilo, r.period))
            n[r.period] += 1
        ch[r.period] += 1
        rows.append(dict(nomer=len(rows) + 1, krug=3, pravilo=r.pravilo, vid="основное" if r.pravilo == "G3" else "просмотр", period=r.period, gorizont=r.gorizont,
                         nakop_pary_full=n["full"], nakop_pary_T2019=n["T2019"], nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"], pometka=POMETKA))
    return pd.DataFrame(rows)


def tablicy(out_t) -> str:
    """Шесть чисел Г3 (цель / факт / отклонение / статус), к основе и к лучшей компоненте — из записанного `REZ.csv`."""
    r = pd.read_csv(out_t / "REZ.csv")
    g = r[r["pravilo"] == "G3"]
    s = ["Число       Цель   Факт     Откл.    К осн.   К лучш.  Статус"]
    for per in ("full", "T2019"):
        for h in (1, 5, 22):
            x = g[(g["h"] == h) & (g["period"] == per)].iloc[0]
            s.append(f"h{h:<2} {per:<6} {x['cel']:.3f}  {x['m17']:.6f} {x['ot_celi_pct']:+6.1f} % {x['ot_osnovy_pct']:+6.2f} % {x['ot_luchshej_pct']:+6.2f} %  "
                     f"{'взята' if x['m17'] <= x['cel'] else 'не взята'}")
    return "\n".join(s)
