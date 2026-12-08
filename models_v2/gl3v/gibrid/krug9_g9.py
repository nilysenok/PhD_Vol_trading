"""Круг 9 (К12): Г9 = Лп(Г7п) — поправка на разброс ошибок по ошибкам итоговой цепочки Г7п; просмотры Лб (по бумагам) и Л+ (односторонняя); контроль каждого; Г9п — цепочка принятого варианта либо Г7п.

`python3 -m models_v2.gl3v.gibrid.krug9_g9` — считает и пишет `docs/plany/gibrid/krug_9/*.csv` и `data/regen/gl3v_gibrid/krug_9/*.parquet`; панели — `panel_r7`.
`--check` — пересчитывает и сверяет с записанным (ничего не пишет); Г7п сверяет с рядами и REZ круга 7 (до 1e-9), проверяет утечку на настоящих рядах; rc 0 — всё совпало.
`--tablicy` печатает шесть чисел Г9, Г9п, Г7п и планки из записанных таблиц. Варианты — `pravila_lp`; основа — Г7п = `krug7_g7.cepochka7` (ДК, В4) поверх Э+ круга 8 (`pravila_ea`).
Пометка всех чисел: «отбор по full и тесту 2019 на уровне семейств».
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import krug1 as K1, krug3_g3 as K3, krug5_g5 as G5, krug6_g6 as G6, krug7_g7 as G7, krug8_g8 as G8, krug9_tabl as T, pravila_ea as EA, pravila_l as PL, pravila_lp as LP, pravila_p as PP, puti
from .krug1 import GOR, _ravny

OUT_T, OUT_D = T.OUT_T, puti.REPO / "data/regen/gl3v_gibrid/krug_9"
K7_T, K7_D = G7.OUT_T, G7.OUT_D
TOL = 1e-9
TOCHKI_UTECHKI = ("2022-01-14", "2025-09-13")  # январь 2022 и суббота 2025 года (сессия выходного дня: vyh_d = vyh_tp = 1)
TOCHKI_SLOI = TOCHKI_UTECHKI + ("2020-03-13", "2018-07-02")
OKNA_UTECHKI = {"2022-01-14": ("2021-04-01", "2022-03-31"), "2025-09-13": ("2025-01-01", "2025-09-30")}


def oshibki_f(f_itog, E):
    """Прогноз, по которому считаются ошибки ln(rv/f): итоговый Г7п (после слоёв выходных сессий) — карточка К12; мутация (б) — прогноз до слоёв (ансамбль Э)."""
    return f_itog


def varianty(date, tp, rv, f, tid) -> dict:
    """Множители Лп, Лб, Л+ на строки и контроль (сдвиг 250 дат) каждого: ошибки — по `f`; контроль берётся сдвигом уже посчитанных множителей по датам."""
    p, b = LP.mnozhiteli_lp(date, tp, rv, f), LP.mnozhiteli_lb(date, tp, rv, f, tid)
    dj, T_ = p["dj"], len(p["m_date"])
    kp = np.roll(p["m_date"], PL.SDVIG_KONTROL)
    return dict(Lp=p, Lb=b, m=dict(Lp=p["m"], Lb=b["m"], Lplus=LP.ogranichit_snizu(p["m_date"])[dj]),
                k=dict(Lp=kp[dj], Lb=np.roll(b["M"], PL.SDVIG_KONTROL, axis=0)[dj, tid], Lplus=LP.ogranichit_snizu(kp)[dj]), T=T_)


def schitat_h(h: int, df: pd.DataFrame, cols) -> dict:
    """Все варианты К12 на строках `df` одного горизонта (отсортирован по бумаге и дате): прогнозы, множители (`m_*`), σ² и σ̄² Лп для таблиц. Г7п — `G7_DK_V4` круга 7 (Э+ без О)."""
    c = G6.kontekst(df)
    r = EA.pravila(G5.dd_df(df, cols), df, cols, bool((c["gap"] == 1).any()))
    E, E0 = EA.ansambli(r, 0, 0)
    f7 = G7.cepochka7(E, E0, c, 1, 1)[0]
    tid, date, tp, rv = c["a"]
    v = varianty(date, tp, rv, oshibki_f(f7, E), tid)
    F = {"G7p": f7, "G9": f7 * v["m"]["Lp"], "G9_Lb": f7 * v["m"]["Lb"], "G9_Lplus": f7 * v["m"]["Lplus"]}
    F |= {f"{T.IMENA[k]}_k": f7 * m for k, m in v["k"].items()}
    dj = v["Lp"]["dj"]
    ex = {f"m_{T.IMENA[k]}": m for k, m in v["m"].items()} | dict(l_s2=v["Lp"]["s2"][dj], l_sb2=v["Lp"]["sb2"][dj], l_nk=v["Lp"]["nk"][dj])
    return dict(F=F, ekstra=ex, cols=list(cols))


def zadacha(zad: tuple):
    """Задача процесса-исполнителя: ('p', h, период) — все варианты; ('y', h) — период по 03.02.2026."""
    if zad[0] == "y":
        from . import krug9_y2026 as Y
        return Y.schitat_h(zad[1])
    _, h, per = zad
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), per)
    return dict(P=G8.panel(df, schitat_h(h, df, cols)))


def schitat_vse() -> dict:
    zad = [("p", h, per) for h in (22, 5, 1) for per in ("full", "T2019")] + [("y", h) for h in (22, 5, 1)]
    with ProcessPoolExecutor(max_workers=3) as ex:
        res = dict(zip(zad, ex.map(zadacha, zad)))
    R = {per: {h: res[("p", h, per)] for h in GOR} for per in ("full", "T2019")}
    y = {h: res[("y", h)] for h in GOR}
    full, t19 = ({h: G7.pan7(p, h) for h in GOR} for p in ("full", "T2019"))
    komp = {h: K1.komponenty(h, full[h], t19[h]) for h in GOR}
    tab, ryady, itog = T.tablicy_vse(R, komp, K1.REG)
    tab["PERIOD_2026"], tab["SOSTAV_2026"] = T.period_2026(R, y, itog["g9p"])
    tab["POPYTKI_k9"], tab["OTKRYTIYA_k9"] = T.popytki_otkrytiya(tab, K1.REG, itog["g9p"])
    ryady |= T.ryady_2026(y, itog["g9p"])
    return dict(tab=tab, ryady=ryady, R=R, y=y, itog=itog)


def zapis_ili_sverka(S: dict, check: bool) -> bool:
    OUT_T.mkdir(parents=True, exist_ok=True)
    OUT_D.mkdir(parents=True, exist_ok=True)
    ok = True
    for k, v in S["tab"].items():
        f = OUT_T / f"{k}.csv"
        if check:
            same = f.exists() and _ravny(v, pd.read_csv(f))
            ok &= same
            print(f"{k}.csv: {len(v)} строк — {'совпал' if same else 'РАСХОДИТСЯ'}")
        else:
            v.to_csv(f, index=False)
    for k, v in S["ryady"].items():
        f = OUT_D / f"{k}.parquet"
        if check:
            ok &= f.exists() and _ravny(v, pd.read_parquet(f))
        else:
            v.to_parquet(f, index=False)
    return ok


def sverka_g7p(S: dict) -> dict:
    """Г7п (`f_G7p`) против рядов `G7p_*.parquet` и REZ круга 7: макс. относительное |Δ| f и макс. |Δ| М17 — full, T2019 и год 2026 (ряды Y2026); число расхождений строк — бесконечность."""
    d, dm, k7 = 0.0, 0.0, pd.read_csv(K7_T / "REZ.csv")
    for per in ("full", "T2019", "Y2026"):
        for h in GOR:
            P = S["y"][h]["P"] if per == "Y2026" else S["R"][per][h]["P"]
            P = P[P["date"].dt.year == {"T2019": 2019, "Y2026": 2026}[per]] if per != "full" else P
            old = pd.read_parquet(K7_D / f"G7p_{per}_h{h}.parquet")
            if len(old) != len(P) or not (old["ticker"].to_numpy() == P["ticker"].to_numpy()).all() or not (old["date"].to_numpy() == P["date"].to_numpy()).all():
                return dict(f=float("inf"), m17=float("inf"))
            d = max(d, float(np.abs(P["f_G7p"].to_numpy() / old["f"].to_numpy() - 1).max()))
            if per != "Y2026":
                e = k7[(k7["pravilo"] == "G7p") & (k7["h"] == h) & (k7["period"] == per)]["m17"].iloc[0]
                dm = max(dm, abs(K1.m17_per(S["R"][per][h]["P"], "f_G7p", per) - e))
    return dict(f=d, m17=dm)


def utechka(df: pd.DataFrame, cols, daty, h: int = 1) -> float:
    """Макс. |Δ| прогнозов всех вариантов (кроме контроля — его множитель по замыслу циклический) на строках с датой ≤ d при подмене rv со строк tp > d и признаков, рядов пула со строк date > d: должно быть 0."""
    a, out = schitat_h(h, df, cols)["F"], 0.0
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        b = schitat_h(h, G5.podmena(df, cols, d), cols)["F"]
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out = max(out, max(float(np.abs(a[k][ok] - b[k][ok]).max()) for k in a if not k.endswith("_k")))
    return out


def utechka_lp(df: pd.DataFrame, daty) -> float:
    """Лп, Лб, Л+ на всей истории (f — геометрическое среднее трёх компонент вместо Г7п): макс. |Δ| множителя на строках с датой ≤ d при подмене rv со строк tp > d и рядов со строк date > d."""
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    def seria(x):
        f = np.exp(np.log(x[list(PP.BAZA)].to_numpy(float)).mean(axis=1))
        return varianty(x["date"].to_numpy("datetime64[ns]"), x["tp"].to_numpy("datetime64[ns]"), x["rv"].to_numpy(float), f, pd.Categorical(x["ticker"]).codes)["m"]

    base, out = seria(df), 0.0
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        b = seria(G5.podmena(df, list(PP.BAZA), d))
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out = max(out, *(float(np.abs(base[k][ok] - b[k][ok]).max()) for k in base))
    return out


def utechka_real() -> dict:
    """Настоящие ряды: цепочка h1 и h22 (все варианты) в окнах вокруг января 2022 и сентября 2025 (сессия выходного дня 13.09.2025); множители на всей истории h1 (четыре даты); активность поправки на проверяемых датах."""
    out = {}
    for h in (1, 22):
        df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), "full")
        for d, (a, b) in OKNA_UTECHKI.items():
            sl = df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True)
            out[f"cepochka_h{h}_{d[:4]}"] = utechka(sl, cols, (d,), h)
            if h == 1:
                F = schitat_h(1, sl, cols)["F"]
                ok = (sl["date"] == pd.Timestamp(d)).to_numpy()
                out[f"aktiven_{d[:4]}"] = float(all(np.abs(F[k][ok] / F["G7p"][ok] - 1).max() > 1e-6 for k in ("G9", "G9_Lb")))  # 1.0 — множители Лп и Лб на проверяемой дате не единица
        if h == 1:
            out["lp_lb_lplus"] = utechka_lp(df[["ticker", "date", "tp", "rv", "vyh_d", "vyh_tp", "div_s_gap_tp", "div_s_g2", *PP.BAZA]], TOCHKI_SLOI)
    return out


def main(argv: list) -> int:
    if argv[1:] == ["--tablicy"]:
        print(T.shest_chisel(OUT_T))
        return 0
    check = argv[1:] == ["--check"]
    if argv[1:] not in ([], ["--check"]):
        print(__doc__)
        return 2
    S = schitat_vse()
    ok = zapis_ili_sverka(S, check)
    d7 = sverka_g7p(S)
    print(f"Г7п против рядов и REZ круга 7 (G7p_*.parquet, 9 срезов; М17 — 6): макс. отн. |Δ| f = {d7['f']:.2e}; макс. |Δ| М17 = {d7['m17']:.2e}")
    ok &= d7["f"] < TOL and d7["m17"] < TOL
    if check:
        u = utechka_real()
        print("утечка (подмена rv с tp > d, признаков и рядов пула с date > d): " + "; ".join(f"{k} {v:.1e}" for k, v in u.items()))
        ok &= all(v == 0.0 for k, v in u.items() if not k.startswith("aktiven")) and all(v == 1.0 for k, v in u.items() if k.startswith("aktiven"))
    print("ИТОГ:", "ВСЁ СОВПАЛО" if ok else "ЕСТЬ РАСХОЖДЕНИЯ")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
