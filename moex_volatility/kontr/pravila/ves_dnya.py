"""K56: общий счёт блока `razryv_otkr` при весе по дню — `ves.na_den`, `ves.posle` (K59: и `ves.tormoz`, `ves_tormoz.py`) (вес сделки зависит от других сделок стратегии, поэтому счёт идёт в три прохода).

1. Сделки всех бумаг по исполнению e — как у `vnutridnevnye.baru` (после всех отборов блока, включая `zapas_do_celi`).
2. Вес по дню: `na_den` — по числу сделок дня n (все бумаги); `posle` — по исходам прошлых торговых дней (результат каждой сделки на единицу веса — тем же `vnutridnevnye.raschet`).
   Вес — шестой элемент сделки; уже стоявший там размер (если есть) умножается на него. День — календарные сутки времени первого бара входа.
3. Позиции, доход, комиссия и сделки — `vnutridnevnye.raschet` по сделкам с весом (тот же код, что у `ves.po_sile`, `ves.storony`); срез сделок по периоду — как у `vnutridnevnye.baru`.
"""
from . import ves_na_den as vnd, ves_posle as vpo, ves_tormoz as vtz, vnutridnevnye as vn


def nuzhen(p):
    """True — у набора правил есть `ves.na_den`, `ves.posle` или `ves.tormoz` (K59; счёт в три прохода)."""
    return p.ves is not None and (p.ves.na_den is not None or p.ves.posle is not None or p.ves.tormoz is not None)


def den_sdelki(vh, s):
    """Календарные сутки входа сделки s (целое число суток)."""
    return int(vh.t[s[0]] // vn.SUTKI)


def chislo_po_dnyam(ryady, sdelki):
    """{день: число сделок стратегии} по всем бумагам: ryady — {тикер: ряд}, sdelki — {тикер: список сделок}."""
    out = {}
    for t, sd in sdelki.items():
        for s in sd:
            k = den_sdelki(ryady[t], s)
            out[k] = out.get(k, 0) + 1
    return out


def ishody_po_dnyam(ryady, sdelki, comm):
    """{день: сумма результатов сделок дня после комиссии на единицу веса}: доход и комиссия — из `vnutridnevnye.raschet` одной сделки с весом 1."""
    out = {}
    for t, sd in sdelki.items():
        for s in sd:
            x = vn.raschet(ryady[t], [s[:6]], comm)[3][0]      # K57: шестой элемент — множитель `ves.po_sigme` входит в исход дня (без него — `s[:5]`, вес 1)
            k = den_sdelki(ryady[t], s)
            out[k] = out.get(k, 0.0) + (float(x[2]) - float(x[3]))
    return out


def vesa(p, ryady, sdelki, comm, pa_pb=None):
    """{день: вес сделки} по правилам `ves.na_den`, `ves.posle` и `ves.tormoz` (K59: тормоз умножает базовый вес дня `na_den` / `posle`, без них база — 1; ему нужны границы периода pa_pb)."""
    if p.ves.na_den is not None:
        baza = vnd.vesa(p.ves.na_den, chislo_po_dnyam(ryady, sdelki))
    else:
        baza = {} if p.ves.posle is None else vpo.vesa(p.ves.posle, ishody_po_dnyam(ryady, sdelki, comm))
    if p.ves.tormoz is None:
        return baza
    po_dnyam = {}
    for t, sd in sdelki.items():
        for s in sd:
            po_dnyam.setdefault(den_sdelki(ryady[t], s), []).append((t, s))
    return vtz.vesa(p.ves.tormoz, p.ves.mnozhitel, ryady, po_dnyam, comm, baza, pa_pb)


def baru(ist, p, es, bumagi, comm, razgon, div, den, pa_pb, schet):
    """(pos, gro, kom, sdel) как у `vnutridnevnye.baru`; schet(vh, d, dop, e, razgon) → список сделок бумаги."""
    ryady, sd = {}, {e: {} for e in es}
    for t in bumagi:
        vh = ist.ryad(p.tf_vhoda, p.sessii, t, div, den)
        d, dop = vn.Dni(vh), vn.dopusk(ist, vh, t, p, div, den)
        ryady[t] = vh
        for e in es:
            sd[e][t] = schet(vh, d, dop, e, razgon)
    pos, gro, kom, sdel = ({e: {} for e in es} for _ in range(4))
    for e in es:
        ves = vesa(p, ryady, sd[e], comm, pa_pb)
        for t in bumagi:
            vh, (a, b) = ryady[t], pa_pb[t]
            x = vn.raschet(vh, [(*s[:5], (s[5] if len(s) > 5 else 1.0) * ves[den_sdelki(vh, s)], *s[6:]) for s in sd[e][t]], comm)
            pos[e][t], gro[e][t], kom[e][t] = x[0], x[1], x[2]
            sdel[e][t] = [x[3][(x[3][:, 0] >= a) & (x[3][:, 0] < b)] if len(x[3]) else x[3]]
    return pos, gro, kom, sdel
