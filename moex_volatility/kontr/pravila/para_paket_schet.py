"""K65 (К-071): счёт пакета пары S1 BG11 / S2 BI03 по готовым `{e: Rezultat}` движка — без чтения данных (чтение и запись просмотров — `para_paket.py`).
Определения — общие функции движка: шесть показателей `pokazateli.shest`, мера и цели `mera`/`para_smesh.ocenka_pary`, «без бумаги» и бутстрап — функции `vorota_ustoj_schet`, срезы `srezy`.
Исполнение пары — e = 1 (`otkrytie_t1`): у членов сборки заданы свои исполнения, e сборки на ряды не влияет.
"""
import contextlib
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import mera, para_smesh as pm, pokazateli, sborka_schet as ss, srezy, vorota_ustoj_schet as sc

E = 1
SREZY = (srezy.OSNOVNOJ, srezy.DO_2025)
POKAZ = mera.KLYUCHI_MERY
STOLBCY = ["imya", "srez"] + [f"{s}_{k}" for s in ("S1", "S2") for k in POKAZ] + ["sdelok_S1", "sdelok_S2", "mera", "planka", "ne_vypolneny"]
GODY = [(str(g), pd.Timestamp(g, 1, 1), pd.Timestamp(g, 12, 31)) for g in (2022, 2023, 2024, 2025)] + [("2026_01_02", *srezy.GRANICY[srezy.JAN_FEV_2026])]
MIN = 60 * 10 ** 9
SUTKI = 86400 * 10 ** 9


def stroka_pary(imya, srez, rs1, rs2):
    """Строка пары по двум `RezStr` (S1 первого, S2 второго): четыре показателя и сделки обеих, мера, планка, какие из восьми целей не выполнены."""
    a, b = ({k: float(rs.shest[k]) for k in POKAZ} for rs in (rs1, rs2))
    o = pm.ocenka_pary(a, pokazateli.chislo_sdelok(rs1.sdelki, rs1.n_chlenov), b, pokazateli.chislo_sdelok(rs2.sdelki, rs2.n_chlenov))
    ne = ";".join(f"{s}_{k}" for s in ("S1", "S2") for k in POKAZ if o[f"otst_{s}_{k}"] > mera.EPS)
    return {"imya": imya, "srez": srez, **{k: o[k] for k in STOLBCY[2:-1]}, "ne_vypolneny": ne}


def srezy_rez(rez):
    """{срез: Rezultat} открытого периода (osnovnoj, 2022_2025) из `{e: Rezultat}` расчёта."""
    return {s: srezy.srez(rez[E], s) for s in SREZY}


def stroki_rez(imya, rez):
    """Строки пары по срезам открытого периода для одного расчёта."""
    return [stroka_pary(imya, s, r.S1, r.S2) for s, r in srezy_rez(rez).items()]


def bez_bumagi(rez, stavka_fn, bumagi):
    """Строки «без бумаги» (портфель из остальных, веса 1/(n−1)): по срезам × бумагам; S1 и S2 — как у `vorota_ustoj_schet.bez_bumagi` (`_portfel_bez`, `pokazateli.shest`)."""
    out = []
    for s, r in srezy_rez(rez).items():
        for t in bumagi:
            rs = {}
            for sid in sc.SID:
                x = getattr(r, sid)
                port, met, _ = sc._portfel_bez(x, t, r.let, stavka_fn)
                ostal = [v for u, v in x.sdelki_tik.items() if u != t]
                rs[sid] = SimpleNamespace(shest=pokazateli.shest(port, met, r.let), sdelki=np.vstack(ostal), n_chlenov=x.n_chlenov)
            out.append(stroka_pary(f"bez_{t}", s, rs["S1"], rs["S2"]))
    return out


def butstrap(rez, zerno=sc.ZERNO, n=sc.N_BOOT, blok=sc.BLOK):
    """По срезам: интервал 95 % Шарпа S1 и S2 и доли повторов — с Шарпом > 0, не ниже цели (S1 2,00; S2 1,98), оба сразу. Повторы — `vorota_ustoj_schet.butstrap_sharpe` (блок 21, 5000, зерно 20261204)."""
    out = []
    for s, r in srezy_rez(rez).items():
        sh = {sid: sc.butstrap_sharpe(getattr(r, sid).port["excess_ret"].values, getattr(r, sid).port["total_ret"].values, len(getattr(r, sid).port) / r.let,
                                      zerno, n, blok) for sid in sc.SID}
        par = r.S1.port.index.equals(r.S2.port.index)
        row = {"srez": s}
        for sid in sc.SID:
            cel = mera.CELI[sid]["sharpe_izbytochnyj"]
            row.update({f"{sid}_sharpe": getattr(r, sid).shest["sharpe_izbytochnyj"], f"{sid}_se": float(sh[sid].std(ddof=1)),
                        f"{sid}_p2_5": float(np.quantile(sh[sid], 0.025)), f"{sid}_p97_5": float(np.quantile(sh[sid], 0.975)),
                        f"{sid}_dolya_gt0": float((sh[sid] > 0).mean()), f"{sid}_dolya_ne_nizhe_celi": float((sh[sid] >= cel).mean())})
        nan = float("nan")
        row.update({"oba_dolya_gt0": float(((sh["S1"] > 0) & (sh["S2"] > 0)).mean()) if par else nan,
                    "oba_dolya_ne_nizhe_celi": float(((sh["S1"] >= mera.CELI["S1"]["sharpe_izbytochnyj"]) & (sh["S2"] >= mera.CELI["S2"]["sharpe_izbytochnyj"])).mean()) if par else nan,
                    "dnej": len(r.S1.port), "povtorov": n, "blok": blok, "zerno": zerno})
        out.append(row)
    return out


def gody(rez):
    """Шарп, доходность (годовая шкала и за отрезок, %), просадка S1 и S2 по годам 2022–2025 и 01.01–03.02.2026 («не для выбора»); период без дней пропускается."""
    r, out = rez[E], []
    for imya, a, b in GODY:
        if not ((r.S1.port.index >= a) & (r.S1.port.index <= b)).any():
            continue
        let, row = pokazateli.let_perioda(a, b), {"period": imya}
        for sid in sc.SID:
            x = srezy._srez_strategii(getattr(r, sid), a, b, let)
            row.update({f"{sid}_sharpe_izbytochnyj": x.shest["sharpe_izbytochnyj"], f"{sid}_dohodnost_pct": x.shest["dohodnost_pct"],
                        f"{sid}_prosadka_pct": x.shest["prosadka_pct"],
                        f"{sid}_dohodnost_otrezok_pct": float(np.mean([v["net"].sum() for v in x.ryady.values()])) * 100, f"{sid}_dnej": len(x.port)})
        out.append(row)
    return out


def ryady(rez, period):
    """Дневные ряды портфелей S1 и S2 (`total_ret` — как их считает движок; рядом торговая и избыточная доходность и ставка дня = total − excess); объединение дат."""
    r = rez[E]
    cols = {f"{sid}{suf}": getattr(r, sid).port[k] for sid in sc.SID for suf, k in (("", "total_ret"), ("_torg", "trading_ret"), ("_izb", "excess_ret"))}
    df = pd.DataFrame(cols)
    df["stavka_dnya"] = r.S1.port["total_ret"] - r.S1.port["excess_ret"]
    df.insert(0, "period", period)
    df.index.name = "data"
    return df.reset_index()


@contextlib.contextmanager
def zahvat(sink):
    """На время контекста `sborka_schet._bary_chlena` дописывает в `sink` (ist, сторона, член, {e: (ряды, сделки, дни входа)}) каждого члена сборки — без повторного счёта."""
    orig, glub = ss._bary_chlena, [0]

    def obertka(ist, c, sid, es, *a, **kw):
        glub[0] += 1
        try:
            x = orig(ist, c, sid, es, *a, **kw)
        finally:
            glub[0] -= 1
        if glub[0] == 0:
            sink.append((ist, sid, c, x))
        return x
    ss._bary_chlena = obertka
    try:
        yield
    finally:
        ss._bary_chlena = orig


def sdelki(imya, period, sink):
    """Строки сделок членов (`zahvat`): бар и день входа, время начала бара входа (10-минутный член), сторона, результат в долях капитала бумаги. Цен и выхода движок в сделке не хранит."""
    out = []
    for ist, sid, c, x in sink:
        p = getattr(c.variant, c.strategiya)
        ry, sd, dv = x[E]
        for t in sd:
            if not len(sd[t]):
                continue
            tt = ist.ryad(p.tf_vhoda, p.sessii, t, False, c.variant.den).t
            bar = sd[t][:, 0].astype(int)
            dni = ry[t]["dni"]
            i = np.minimum(np.searchsorted(dni, dv[t]), len(dni) - 1)
            poz = np.where(dni[i] == dv[t], ry[t]["poz"][i], np.nan)
            for k in range(len(bar)):
                g, kom = c.ves * sd[t][k, 2], c.ves * sd[t][k, 3]
                out.append({"stroka": imya, "period": period, "strategiya": sid, "chlen": c.metka(), "ispolnenie_chlena": c.ispolnenie, "bumaga": t,
                            "storona": "dlinnaya" if sd[t][k, 1] > 0 else "korotkaya", "data_vhoda": str(dv[t][k]),
                            "vremya_vhoda": f"{(tt[bar[k]] % SUTKI) // MIN // 60:02d}:{(tt[bar[k]] % SUTKI) // MIN % 60:02d}" if p.tf_vhoda == "10m" else "",
                            "bar_vhoda": int(bar[k]), "ves_chlena": c.ves, "gross_doli": g, "kom_doli": kom, "rezultat_doli": g - kom, "poz_dnya_vhoda": float(poz[k])})
    return out
