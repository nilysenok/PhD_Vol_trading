"""Таблицы круга 7 (К10): REZ, SLOI (лестница, слои отдельно, принятие), ZNACH, KOEF_DK, APRIOR_V4, VKLAD_GOD_MES, PERIOD_2026, SOSTAV_2026, реестры и ряды Г7 и Г7п."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import metr, potolki as POT, pravila_dk as DK, puti, znach as Z
from .krug1 import CELI, GOR, PERIODY, m17_per
from .krug3_g3_tabl import luchshie

OUT_T = puti.REPO / "docs/plany/gibrid/krug_7"
POMETKA = "отбор по full и тесту 2019 на уровне семейств"
POMETKA_P = "состав по правилу принятия (full и тест 2019)"
SPRAV = "справочно"
SOSTAVY = {"G6p": (0, 0, 0), "G7_O": (1, 0, 0), "G7_DK": (0, 1, 0), "G7_V4": (0, 0, 1), "G7_O_DK": (1, 1, 0), "G7_O_V4": (1, 0, 1), "G7_DK_V4": (0, 1, 1), "G7": (1, 1, 1)}  # (О, ДК, В4)
SPRAV_VARIANTY = ("G7_DKc1", "G7_V4smes")  # ДК без коэффициента (c ≡ 1: отделяет эффект коэффициента от эффекта формы «Э⁰ + g²»); В4 «смесь» — буквальное чтение карточки (стягивание дважды)
SPRAV_POMETKA = {"G7_DKc1": "форма ДК без коэффициента (c = 1)", "G7_V4smes": "В4 по буквальному чтению: (1 − w)·a + w·m_В2"}
VARIANTY = tuple(SOSTAVY) + SPRAV_VARIANTY
SLOI = {"O": ("О", "G7_O"), "DK": ("ДК", "G7_DK"), "V4": ("В4", "G7_V4")}
LESTNICA = (("G6p", "G6p"), ("+O", "G7_O"), ("+DK", "G7_O_DK"), ("+V4", "G7"))
PLANKI_1 = {1: 0.300, 5: 0.600, 22: 0.700}
EPS_PUSTOJ = 1e-12


def _srez(Pf, Pt, per):
    return Pt if per == "T2019" else Pf


def rez(h, Pf, Pt, komp, varianty=VARIANTY) -> list:
    """Строки REZ: вариант × срез; к цели, к Г6п, к лучшей базовой компоненте среза."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g = m17_per(P, "f_G6p", per)
        for imya in varianty:
            m = m17_per(P, f"f_{imya}", per)
            rows.append(dict(h=h, period=per, pravilo=imya, m17=m, cel=cel, ot_celi=m - cel, ot_celi_pct=100 * (m / cel - 1), m17_g6p=g, ot_g6p=m - g, ot_g6p_pct=100 * (m / g - 1),
                             luchshaya=b["komponenta"], m17_luchshej=b["m17"], ot_luchshej=m - b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1)))
    return rows


def izmenil(Pf) -> dict:
    """Слой отдельно поверх Г6п не пуст на full этого горизонта: ряд отличается от Г6п больше чем на 1e-12 (относительно)."""
    return {L: bool(np.abs(Pf[f"f_{v}"].to_numpy() / Pf["f_G6p"].to_numpy() - 1).max() > EPS_PUSTOJ) for L, (_, v) in SLOI.items()}


def kontrol_itog(dk_k: pd.DataFrame, porog: float = DK.PORIG_KONTROL) -> dict:
    """Итог контроля ДК на конец истории: ĉ и c последнего месяца, число строк контроля, «близок к 0» (ĉ ≤ порога); нет строк контроля — не пройден."""
    x = dk_k.iloc[-1]
    ch = float(x["c_hat"]) if x["n_izvestnyh"] > 0 else float("nan")
    return dict(c_hat=ch, c=float(x["c"]), n_izvestnyh=int(x["n_izvestnyh"]), blizok_k_nulyu=bool(np.isfinite(ch) and ch <= porog))


def prinyatie(rez_df: pd.DataFrame, izm: dict, ctl: dict) -> dict:
    """Правило К10: слой (отдельно поверх Г6п) ниже на full на всех горизонтах, где он не пуст (`izm[(L, h)]`), и не выше на тесте 2019 (допуск 1e-12); для ДК — контроль: ĉ контроля близок к 0 на горизонтах, где ДК не пуст (`ctl[h]` — kontrol_itog)."""
    def m(v, h, per):
        return float(rez_df[(rez_df["pravilo"] == v) & (rez_df["h"] == h) & (rez_df["period"] == per)]["m17"].iloc[0])
    out = {}
    for L, (_, v) in SLOI.items():
        hs = [h for h in GOR if izm[(L, h)]]
        a = bool(hs) and all(m(v, h, "full") < m("G6p", h, "full") for h in hs)
        b = all(m(v, h, "T2019") <= m("G6p", h, "T2019") + 1e-12 for h in GOR)
        c = True if L != "DK" else bool(hs) and all(ctl[h]["blizok_k_nulyu"] for h in hs)
        out[L] = dict(prinyat=bool(a and b and c), full_nizhe=bool(a), t2019_ne_vyshe=bool(b), kontrol_blizok_k_nulyu=bool(c), ne_pust_na=hs)
    return out


def imya_g7p(pr: dict) -> str:
    """Имя варианта Г7п — цепочка из принятых слоёв (О, ДК, В4); ни одного — Г6п."""
    s = tuple(int(pr[L]["prinyat"]) for L in ("O", "DK", "V4"))
    return next(k for k, v in SOSTAVY.items() if v == s)


def sloi(h, Pf, Pt, komp, pr, izm) -> list:
    """Лестница Г6п → О → ДК → В4 (приращение к предыдущей ступени); слои отдельно поверх Г6п (приращение к Г6п, пустота, принятие)."""
    best, rows = luchshie(komp), []
    for per in PERIODY:
        P, b, cel = _srez(Pf, Pt, per), best[per], CELI.get((per, h), np.nan)
        g, m_ = m17_per(P, "f_G6p", per), lambda v: m17_per(P, f"f_{v}", per)  # noqa: E731
        spec = [("lestnitsa", s, v, None if i == 0 else m_(v) - m_(LESTNICA[i - 1][1]), "—", "—") for i, (s, v) in enumerate(LESTNICA)]
        spec += [("otdelno", s, v, m_(v) - g, ("принят" if pr[L]["prinyat"] else "не принят"), ("нет" if izm[(L, h)] else "да")) for L, (s, v) in SLOI.items()]
        spec += [("spravochno", "ДК c=1", "G7_DKc1", m_("G7_DKc1") - g, "—", "—"), ("spravochno", "В4 смесь", "G7_V4smes", m_("G7_V4smes") - g, "—", "—")]
        for razdel, sloj, v, pri, prin, pust in spec:
            m = m_(v)
            rows.append(dict(h=h, period=per, razdel=razdel, sloj=sloj, ryad=v, m17=m, prirashchenie=np.nan if pri is None else pri, ot_g6p_pct=100 * (m / g - 1), cel=cel, ot_celi_pct=100 * (m / cel - 1),
                             m17_luchshej=b["m17"], ot_luchshej_pct=100 * (m / b["m17"] - 1), prinyat=prin, pust_na_full=pust))
    return rows


def znach(h, Pf, Pt) -> list:
    """Г7, Г7п и Г6п против HAR-J (У-08) на full, full без 2022 и тесте 2019 (до поправки Холма)."""
    rows = []
    for imya in ("G7", "G7p", "G6p"):
        c = f"f_{imya}"
        rows += [dict(pravilo=imya, period="full", h=h, **Z.protiv_harj(Pf, c, h)), dict(pravilo=imya, period="full_bez2022", h=h, **Z.protiv_harj(Pf, c, h, bez_2022=True)),
                 dict(pravilo=imya, period="T2019", h=h, **Z.protiv_harj(Pt, c, h, god=(2019, 2019)))]
    return rows


def koef_dk(h, dk, dk_k) -> pd.DataFrame:
    """c во времени (на первый торговый день месяца): настоящий коэффициент и контроль (сдвиг цели на 3 торговых дня от гэпа); итог — последняя строка каждого."""
    a = dk.assign(razdel="nastoyashchij", n_strok_kontrol=np.nan)
    b = dk_k.assign(razdel="kontrol")
    d = pd.concat([a, b], ignore_index=True)
    d["d0"] = d["d0"].dt.strftime("%Y-%m-%d")
    return d.assign(h=h)[["h", "razdel", "d0", "n_izvestnyh", "c_hat", "c", "n_strok_kontrol"]]


def aprior_v4(h, Pf) -> pd.DataFrame:
    """Априор В4 и множитель по ячейкам выходных сессий и месяцам (full): число строк, априор из рабочих суббот, n рабочих суббот, n строк ячейки, множитель В2 (Г6п), множитель В4."""
    d = Pf[Pf["v_yach"] > 0].assign(mesyac=lambda x: x["date"].dt.strftime("%Y-%m"))
    g = d.groupby(["v_yach", "mesyac"])
    t = g.agg(n_strok=("v_m", "size"), a_sred=("v_a", "mean"), n_subbot=("v_nsub", "max"), n_yach=("v_nyach", "max"), m_v2_sred=("v_mv2", "mean"), m_v4_sred=("v_m", "mean")).reset_index()
    return t.rename(columns={"v_yach": "yacheyka"}).assign(h=h)[["h", "yacheyka", "mesyac", "n_strok", "a_sred", "n_subbot", "n_yach", "m_v2_sred", "m_v4_sred"]]


def vklad(h, Pf) -> pd.DataFrame:
    """Вклад в М17 по годам и месяцам (месяц 0 — год): Г6п, слои отдельно, Г7; разность к Г6п."""
    v = POT.vklad(Pf, ["f_G6p", "f_G7_O", "f_G7_DK", "f_G7_V4", "f_G7"])
    v["ryad"] = v["ryad"].str[2:]
    g = v[v["ryad"] == "G6p"].set_index(["god", "mes"])["vklad"]
    v["razn_k_G6p"] = v["vklad"] - g.reindex(pd.MultiIndex.from_frame(v[["god", "mes"]])).to_numpy()
    return v.assign(h=h)[["h", "ryad", "god", "mes", "vklad", "dolya", "dolya_strok", "razn_k_G6p"]]


def ryady(R: dict, g7p: str) -> dict:
    """Ряды Г7 и Г7п: full (все строки) и T2019 (год 2019) × три горизонта: ticker, date, tp, f, rv, loss."""
    out = {}
    for imya, col in (("G7", "f_G7"), ("G7p", f"f_{g7p}")):
        for per in ("full", "T2019"):
            for h in GOR:
                P = R[per][h]["P"]
                P = P[P["date"].dt.year == 2019] if per == "T2019" else P
                d = P[["ticker", "date", "tp"]].assign(f=P[col].to_numpy(), rv=P["rv"].to_numpy())
                d["loss"] = metr.qlike(d["f"], d["rv"])
                out[f"{imya}_{per}_h{h}"] = d.reset_index(drop=True)
    return out


def ryady_2026(y: dict, g7p: str) -> dict:
    """Ряды Г7 и Г7п на строках 2026 года (пул 2026 года, без О): ticker, date, tp, f, rv, loss."""
    out = {}
    for imya, col in (("G7", "f_G7"), ("G7p", f"f_{y[1]['imya']}")):
        for h in GOR:
            P = y[h]["P"]
            P = P[P["date"].dt.year == 2026]
            d = P[["ticker", "date", "tp"]].assign(f=P[col].to_numpy(), rv=P["rv"].to_numpy())
            d["loss"] = metr.qlike(d["f"], d["rv"])
            out[f"{imya}_Y2026_h{h}"] = d.reset_index(drop=True)
    return out


SREZY_2026 = (("2017_2025", (2017, 2025)), ("2017_2026", (2017, 2026)), ("2026_yan_fev", (2026, 2026)))


def period_2026(R: dict, y: dict, g7p: str, full: dict) -> tuple:
    """PERIOD_2026: Г6п, Г7п и три компоненты в трёх срезах с пулом 2026 года; рядом — полный пул на 2017–2025 и тест 2019 (пул полный); цена урезания; SOSTAV_2026 — ряды пула."""
    rows = []
    for h in GOR:
        Pf, Pt, Y = R["full"][h]["P"], R["T2019"][h]["P"], y[h]["P"]
        g7y = f"f_{y[h]['imya']}"
        for pul, P, sr, cols in (("polnyj", Pf, SREZY_2026[:1], {"G6p": "f_G6p", "G7p": f"f_{g7p}", "harj": "f_harj", "lgbm": "f_lgbm", "xgb": "f_xgb"}),
                                 ("urezannyj", Y, SREZY_2026, {"G6p": "f_G6p", "G7p": g7y, "harj": "f_harj", "lgbm": "f_lgbm", "xgb": "f_xgb"})):
            for srez, god in sr:
                Q = P[(P["date"].dt.year >= god[0]) & (P["date"].dt.year <= god[1])]
                cel = CELI[("full", h)] if srez != "2026_yan_fev" else np.nan
                for ryad, col in cols.items():
                    m = metr.m17(Q, col, god)
                    rows.append(dict(h=h, pul=pul, srez=srez, ryad=ryad, m17=m, n_strok=int(len(Q)), cel=cel, ot_celi_pct=100 * (m / cel - 1)))
        for ryad, col in (("G6p", "f_G6p"), ("G7p", f"f_{g7p}"), ("harj", "f_harj"), ("lgbm", "f_lgbm"), ("xgb", "f_xgb")):
            cel = CELI[("T2019", h)]
            m = metr.m17(Pt, col, (2019, 2019))
            rows.append(dict(h=h, pul="polnyj", srez="t2019", ryad=ryad, m17=m, n_strok=int((Pt["date"].dt.year == 2019).sum()), cel=cel, ot_celi_pct=100 * (m / cel - 1)))
    d = pd.DataFrame(rows)
    pol = d[(d["pul"] == "polnyj") & (d["srez"] == "2017_2025")].set_index(["h", "ryad"])["m17"]
    d["ot_polnogo_pct"] = [100 * (r.m17 / pol[(r.h, r.ryad)] - 1) if (r.pul == "urezannyj" and r.srez == "2017_2025") else np.nan for r in d.itertuples()]
    sost = pd.DataFrame([dict(h=h, n_ryadov=len(y[h]["cols"]), ryady=" ".join(c[2:] for c in y[h]["cols"]), cepochka=y[h]["imya"]) for h in GOR])
    return d, sost


def popytki_otkrytiya(tab: dict, reg_dir) -> tuple:
    """Попытки и открытия листа: варианты REZ (кроме повтора Г6п и алиаса Г7п — числа Г6п уже в круге 6), справочный вариант и урезанный пул 2026 года со своими пометками; срезы вне full и T2019 в счёте не участвуют."""
    r = tab["REZ"][~tab["REZ"]["pravilo"].isin(["G6p", "G7p"])]
    pom = np.where(r["pravilo"].isin(SPRAV_VARIANTY), SPRAV + "; " + r["pravilo"].map(SPRAV_POMETKA).fillna("").to_numpy(), POMETKA)
    a = pd.DataFrame(dict(pravilo=r["pravilo"].to_numpy(), gorizont=r["h"].to_numpy(), period=r["period"].to_numpy(), m17=r["m17"].to_numpy(), pometka=pom))
    q = tab["PERIOD_2026"]
    q = q[(q["pul"] == "urezannyj") & q["ryad"].isin(["G6p", "G7p"])]
    b = pd.DataFrame(dict(pravilo=(q["ryad"] + "_urez_pul").to_numpy(), gorizont=q["h"].to_numpy(), period=np.where(q["srez"] == "2017_2025", "full", q["srez"]), m17=q["m17"].to_numpy(),
                          pometka=SPRAV + "; урезанный пул 2026"))
    p = pd.concat([a, b], ignore_index=True)
    p.insert(0, "nomer", np.arange(1, len(p) + 1))
    p.insert(1, "krug", 7)
    p.insert(2, "kartochka", "K10")
    return p, otkrytiya(p, reg_dir)


def otkrytiya(pop: pd.DataFrame, reg_dir) -> pd.DataFrame:
    """Нарастающий счёт открытий листа с итога круга 1 (как лист круга 6): пара «правило × срез» — full и T2019, число — пара × горизонт; прочие срезы не считаются."""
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
        vid = "основное" if r.pravilo == "G7" else ("справочно" if r.pometka.startswith(SPRAV) else "просмотр")
        rows.append(dict(nomer=len(rows) + 1, krug=7, pravilo=r.pravilo, vid=vid, period=r.period, gorizont=r.gorizont, nakop_pary_full=n["full"], nakop_pary_T2019=n["T2019"],
                         nakop_chisla_full=ch["full"], nakop_chisla_T2019=ch["T2019"], pometka=r.pometka))
    return pd.DataFrame(rows)


def tablicy_vse(R: dict, komp: dict, reg_dir) -> tuple:
    """Таблицы и ряды круга 7 по результатам задач `krug7_g7.zadacha`; Г7п — цепочка принятых слоёв (алиас `f_G7p` в панелях). PERIOD_2026, реестры — отдельно (нужны ряды 2026 года)."""
    Pf, Pt = ({h: R[k][h]["P"] for h in GOR} for k in ("full", "T2019"))
    izm = {(L, h): v for h in GOR for L, v in izmenil(Pf[h]).items()}
    ctl = {h: kontrol_itog(R["full"][h]["dk_k"]) for h in GOR}
    rez_df = pd.DataFrame([x for h in GOR for x in rez(h, Pf[h], Pt[h], komp[h])])
    pr = prinyatie(rez_df, izm, ctl)
    g7p = imya_g7p(pr)
    for h in GOR:
        Pf[h]["f_G7p"], Pt[h]["f_G7p"] = Pf[h][f"f_{g7p}"], Pt[h][f"f_{g7p}"]
    rez_df = pd.DataFrame([x for h in GOR for x in rez(h, Pf[h], Pt[h], komp[h], VARIANTY + ("G7p",))])
    tab = {"REZ": rez_df, "SLOI": pd.DataFrame([x for h in GOR for x in sloi(h, Pf[h], Pt[h], komp[h], pr, izm)]), "ZNACH": pd.DataFrame(Z.s_holm([x for h in GOR for x in znach(h, Pf[h], Pt[h])])),
           "KOEF_DK": pd.concat([koef_dk(h, R["full"][h]["dk"], R["full"][h]["dk_k"]) for h in GOR], ignore_index=True), "APRIOR_V4": pd.concat([aprior_v4(h, Pf[h]) for h in GOR], ignore_index=True),
           "VKLAD_GOD_MES": pd.concat([vklad(h, Pf[h]) for h in GOR], ignore_index=True)}
    return tab, ryady(R, g7p), dict(pr=pr, g7p=g7p, ctl=ctl)


def _status(x) -> str:
    return ("взята" if x["m17"] <= x["cel"] else "не взята") if x["cel"] == x["cel"] else "цели нет"


def shest_chisel(out_t) -> str:
    """Шесть чисел Г7 и Г7п (цель / факт / отклонение / к Г6п / к лучшей / статус), без 2022 и планки 0–3 — из записанных `REZ.csv` и `ZNACH.csv`."""
    r, z, s = pd.read_csv(out_t / "REZ.csv"), pd.read_csv(out_t / "ZNACH.csv"), []
    for imya in ("G7", "G7p"):
        g = r[r["pravilo"] == imya]
        s += [f"{imya}: Число        Цель   Факт     Откл.   К Г6п    К лучш.  Статус"]
        for per in ("full", "T2019", "full_bez2022"):
            for h in GOR:
                x = g[(g["h"] == h) & (g["period"] == per)].iloc[0]
                cel = f"{x['cel']:.3f}" if x["cel"] == x["cel"] else "  —  "
                s.append(f"h{h:<2} {per:<12} {cel}  {x['m17']:.6f} {x['ot_celi_pct'] if x['cel'] == x['cel'] else float('nan'):+6.1f} % {x['ot_g6p_pct']:+6.2f} % {x['ot_luchshej_pct']:+6.2f} %  {_status(x)}")
        f, t = g[g["period"] == "full"].set_index("h"), g[g["period"] == "T2019"].set_index("h")
        p = z[(z["pravilo"] == imya) & (z["period"] == "full")].set_index("h")
        p0 = all(f.loc[h, "ot_luchshej"] <= 0 and t.loc[h, "ot_luchshej"] <= 0 for h in GOR)
        p1 = all(f.loc[h, "m17"] <= PLANKI_1[h] for h in GOR)
        p2, p2h = all(p.loc[h, "p2"] < 0.01 for h in GOR), all(p.loc[h, "p2_holm3"] < 0.01 for h in GOR)
        p3 = sum(x["m17"] <= x["cel"] for per in (f, t) for _, x in per.iterrows())
        s.append(f"{imya}: планка 0 {'да' if p0 else 'нет'}; 1 {'да' if p1 else 'нет'}; 2 {'да' if p2 else 'нет'} (Холм 3: {'да' if p2h else 'нет'}); 3: {p3} из 6")
    return "\n".join(s)
