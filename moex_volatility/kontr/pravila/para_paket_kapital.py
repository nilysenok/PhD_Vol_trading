"""K66 (К-071 п. 2): строки «капитал» `kapital_{10,50,100}_{10,25}` по подробным сделкам (`para_paket_sdelki.py`); общий пересчёт ряда по изменённым сделкам — `perestroit` (его же берёт `para_paket_zaem.py`).
Прочтения (класс B): капитал K млн руб. поровну на 17 бумаг, объём сделки V = K·10⁶ / 17 · итоговый вес (`ves_itogo`: вес члена сборки × `ves.mnozhitel` × множитель после убыточных дней; у дневного члена вес члена × позиция);
коэффициент исполнения f = min(1, доля · O / V), O — рублёвый оборот первого 10-минутного бара основной сессии дня входа по бумаге (закрытие без поправки × объём, `dolya_oborota.oborot_pervogo_bara`);
O не определён либо 0 — f = 0 (сделки нет, как у K53). Результат, комиссия и позиция сделки умножаются на f (по дням сделки, до сложения членов); сделки, открытые до начала периода, не масштабируются (f = 1: вход вне периода).
Ряд бумаги — прежняя `sborka_schet.slozhit_bumagu`, портфель и шесть показателей — `pokazateli`; при f = 1 у всех сделок ряд и строка побитно равны основным (ряды членов не копируются заново, а берутся готовыми).
"""
import dataclasses

import numpy as np

from . import para_paket_schet as psc, para_smesh as pm, pokazateli, pokazateli_schet as ps, sborka_schet as ss, srezy

E = psc.E
KAPITALY, DOLI = (10, 50, 100), (10, 25)


def imena():
    return [f"kapital_{k}_{x}" for k in KAPITALY for x in DOLI]


def okno_srezov(srez):
    """(первый, последний) календарный день среза либо None (вся разработка)."""
    return None if srez == pm.RAZR else tuple(np.datetime64(x, "D") for x in srezy.GRANICY[srez])


def v_okne(x, okno):
    return x["do_perioda"] == 0 and (okno is None or okno[0] <= x["d64"] <= okno[1])


def _dobavit(d, x, k):
    """Прибавить k · вклад сделки по дням (net, комиссия, доход, |позиция|, знаковая позиция) к рядам члена `d`; q — как у `dnevnoj` (день с позицией, ставшей нулевой, — EPS)."""
    i = np.searchsorted(d["dni"], x["dni"])
    if len(i) and not (d["dni"][i] == x["dni"]).all():
        raise ValueError("день сделки не найден в рядах члена")
    for kl, j in (("net", 0), ("kom", 1), ("gro", 2), ("poz", 3), ("znak", 4)):
        d[kl][i] += k * x["vals"][:, j]
    d["q"][i] = np.where((d["q"][i] > 0) & (d["poz"][i] <= 1e-12), pokazateli.EPS_POZ, d["poz"][i])


def _plata(d, x, plata):
    """Вычесть плату (в долях капитала члена) из net дня выхода сделки."""
    i = np.searchsorted(d["dni"], x["dx64"])
    if i >= len(d["dni"]) or d["dni"][i] != x["dx64"]:
        raise ValueError("день выхода сделки не найден в рядах члена")
    d["net"][i] -= plata


def perestroit(rez, chleny, stavka_fn, f_fn=None, plata_fn=None):
    """Результат `rez[E]` (Rezultat) с изменёнными сделками: f_fn(сделка) — коэффициент исполнения (нет — 1), plata_fn(сделка) — плата в долях капитала бумаги из net дня выхода (нет — 0).
    Ряды бумаги — `slozhit_bumagu` по готовым рядам членов с прибавкой вкладов сделок; портфель, показатели и срезы — общие функции движка. Возвращает Rezultat."""
    r, nov = rez[E], {}
    for sid in ("S1", "S2"):
        rs, ms = getattr(r, sid), [m for m in chleny if m["sid"] == sid]
        ry, sd, dv = {}, {}, {}
        for t in rs.bumagi:
            chl, st, dd = [], [], []
            for m in ms:
                dm = {k: v.copy() for k, v in m["ry"][t].items()}
                tr = m["sdelki"][t]
                fs = [1.0 if x["do_perioda"] or f_fn is None else f_fn(x) for x in tr]
                for x, f in zip(tr, fs):
                    if f != 1.0:
                        _dobavit(dm, x, f - 1.0)
                    if plata_fn is not None and (pl := plata_fn(x)):
                        _plata(dm, x, pl / m["ves"])
                chl.append((m["ves"], dm))
                fin, vh = m["x"][1][t], [f for x, f in zip(tr, fs) if not x["do_perioda"]]
                if len(vh) != len(fin):
                    raise ValueError("число сделок входа в периоде не совпало с итоговым массивом")
                keep = np.array([f > 0 for f in vh], dtype=bool)
                f1 = np.array(vh, float).reshape(-1, 1)
                z = fin * np.hstack([np.ones((len(fin), 2)), f1, f1])
                st.append(np.column_stack([z[keep], np.full(int(keep.sum()), m["ves"])]))
                dd.append(m["x"][2][t][keep])
            ry[t], sd[t], dv[t] = ss.slozhit_bumagu(chl), np.vstack(st), np.concatenate(dd)
        port, met = pokazateli.portfel_ryadov(ry, rs.bumagi, stavka_fn, r.let)
        nov[sid] = ps.RezStr(port, met, pokazateli.shest(port, met, r.let), np.vstack(list(sd.values())), sd, rs.bumagi, ry, rs.n_chlenov, dv, rs.chleny)
    return dataclasses.replace(r, **nov)


def koeff(x, K, dolya):
    """f сделки `x` при капитале K млн руб. и доле оборота первого бара `dolya` %."""
    V = x["V"]
    if not (V == V and V > 0):
        return 0.0
    return min(1.0, dolya / 100.0 * V / (K * 1e6 / 17 * x["ves"]))


def statistika(chleny, f_fn, K, okno):
    """Столбцы рядом со строкой: по S1, S2 и по членам — число сделок среза, доля сделок с f < 1, средний f, доля объёма, оставшаяся неисполненной."""
    out, res = {}, {}
    for m in chleny:
        for kl in (m["sid"], f"{m['sid']}_{m['c'].variant.id}"):
            out.setdefault(kl, []).extend(x for sp in m["sdelki"].values() for x in sp if v_okne(x, okno))
    for kl in sorted(out):
        xs = out[kl]
        f = np.array([f_fn(x) for x in xs], float)
        vol = np.array([K * 1e6 / 17 * x["ves"] for x in xs], float)
        res.update({f"n_sdelok_{kl}": len(xs), f"dolya_f_menshe_1_{kl}": float((f < 1).mean()) if len(xs) else float("nan"),
                    f"sredn_f_{kl}": float(f.mean()) if len(xs) else float("nan"),
                    f"ob_neispoln_{kl}": float(((1 - f) * vol).sum() / vol.sum()) if len(xs) and vol.sum() > 0 else float("nan")})
    return res


def stroki_rez(imya, new, chleny, f_fn, K, per):
    """Строки одного расчёта по срезам периода `per` (`osnovnoj` → `osnovnoj`, `2022_2025`; разработка → `razrabotka`) — формат `psc.STOLBCY` + столбцы статистики."""
    if per == pm.RAZR:
        return [{**psc.stroka_pary(imya, pm.RAZR, new.S1, new.S2), **statistika(chleny, f_fn, K, None)}]
    return [{**psc.stroka_pary(imya, s, r.S1, r.S2), **statistika(chleny, f_fn, K, okno_srezov(s))} for s, r in psc.srezy_rez({E: new}).items()]


def stroki(rez, ots, st):
    """Все строки капитала: rez {период: {e: Rezultat}}, ots {период: члены с подробными сделками}, st {период: ставка}."""
    out = []
    for K in KAPITALY:
        for dl in DOLI:
            f_fn = lambda x, K=K, dl=dl: koeff(x, K, dl)
            for per in (srezy.OSNOVNOJ, pm.RAZR):
                new = perestroit(rez[per], ots[per], st[per], f_fn)
                out += stroki_rez(f"kapital_{K}_{dl}", new, ots[per], f_fn, K, per)
    return out
