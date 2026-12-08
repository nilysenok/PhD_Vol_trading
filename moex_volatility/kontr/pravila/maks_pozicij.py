"""K41: поле `maks_pozicij` набора правил (дневные варианты) — не больше m одновременно открытых сделок стратегии по 17 бумагам.

Контракт — `KARTOCHKA_27.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K41».
Второй проход по готовым сделкам всех бумаг (`primenit`): сначала каждая бумага считается независимо (автомат), потом дни идут по порядку; сделка с днём решения D (закрытие дня сигнала;
вход «закрытие t» — в тот же день, «следующий бар» — на следующем баре) допускается, если допущенных сделок, открытых на закрытии D−1, плюс допущенных в день D раньше меньше m; претенденты дня
упорядочены по силе (|z| на баре решения, больше — раньше; равные — по имени бумаги). Отклонённая сделка убирается целиком: позиция, доход (с дивидендами), комиссия, строка сделки.
"""
import numpy as np

INF = 1 << 60
RUKAVOV = 17            # граница при `ves.mnozhitel` (см. `ves.py`)

DOPUSTIMO = {
    "maks_pozicij": "null или целое ≥ 1 (K41; дневные варианты: без блоков, ansambl и vhod_limit, tf_vhoda = 1d) — не больше стольких одновременно открытых сделок стратегии по 17 бумагам; "
                    "претенденты дня — по |z| на баре решения (больше — раньше, равные — по имени бумаги), отклонённая сделка пропускается целиком от входа до выхода",
}


def proverit(p, imya, v):
    """Ошибки загрузки `maks_pozicij` (контракт 27). v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    m = p.maks_pozicij
    if m is None:
        return
    d = f"{imya}.maks_pozicij"
    v(not isinstance(m, bool) and m >= 1, f"{d}: {m!r} (нужно целое ≥ 1)")
    bloki = [b for b in ("rang", "razryv_div", "nochnoj", "razryv_otkr", "impuls", "lozhnyj_proboj", "polosa_chas", "polosa_den") if getattr(p, b) is not None]
    v(not bloki, f"{d}: только для дневных вариантов, не определено с блоками {', '.join(bloki)}")
    v(p.ansambl is None and p.vhod_limit is None, f"{d}: не определено вместе с ansambl и vhod_limit")
    v(p.tf_vhoda == "1d", f"{d}: только tf_vhoda = 1d")


def sily(nab, tr, e):
    """Сила сигнала каждой сделки массива tr (k, 4): |z| набора `nab` на баре решения (бар входа при e = 0, бар перед ним при e = 1); NaN — 0."""
    if not len(tr):
        return np.zeros(0)
    z = np.abs(nab.zz[np.maximum(tr[:, 0].astype(np.int64) - e, 0)])
    return np.where(np.isnan(z), 0.0, z)


def konec(pos, ent):
    """Бар выхода каждой сделки: первый бар ≥ входа с нулевой позицией на конец бара, но не позже входа следующей сделки; len(pos) — позиция открыта до конца ряда."""
    nul = np.r_[np.flatnonzero(pos == 0), len(pos)]
    return np.minimum(nul[np.searchsorted(nul, ent)], np.r_[ent[1:], len(pos)])


def _doli(g0, k0, tr, ent, x, nxt_ent_j):
    """[(бар, доля дохода, доля комиссии)] каждой сделки по исходным рядам g0, k0. Бары [вход, выход) целиком принадлежат сделке (позиция одна), кроме бара входа, общего с выходом
    предыдущей сделки (за вычетом её доли); бар выхода общий со входом следующей сделки — остаток итога сделки (tr[:, 2], tr[:, 3]) за вычетом её прежних долей."""
    n, out, pk = len(g0), [], (-1, 0.0, 0.0)
    for j, (ie, xj) in enumerate(zip(ent, x)):
        bars, sg, sk = [], 0.0, 0.0
        for b in range(ie, min(xj + (1 if xj < nxt_ent_j[j] else 0), n)):
            g, k = g0[b], k0[b]
            if b == ie and pk[0] == ie:
                g, k = g - pk[1], k - pk[2]
            bars.append((b, g, k))
            sg, sk = sg + g, sk + k
        if xj < n and xj == nxt_ent_j[j]:
            bars.append((xj, tr[j, 2] - sg, tr[j, 3] - sk))
        out.append(bars)
        pk = (xj, bars[-1][1], bars[-1][2]) if bars and bars[-1][0] == xj else (-1, 0.0, 0.0)
    return out


def primenit(m, e, bumagi, pos, gro, kom, tr, sila, daty, pa_pb):
    """Отбор по `maks_pozicij` = m для исполнения e. pos, gro, kom, tr (k, 4), sila (k,) — {тикер: …} полных рядов и всех сделок бумаги; daty — {тикер: номер дня (целое) по барам}; pa_pb — {тикер: (pa, pb)}.
    Возвращает (pos, gro, kom, tr) — новые словари (входные массивы не меняются), в tr — только сделки с входом в [pa, pb)."""
    kand, spany = [], {}
    for t in bumagi:
        ent, n = tr[t][:, 0].astype(np.int64), len(pos[t])
        x = konec(pos[t], ent) if len(ent) else ent
        spany[t] = (ent, x)
        for j in range(len(ent)):
            y = int(daty[t][x[j] - e]) if x[j] < n else INF            # день решения о выходе: выход на закрытии (e = 0) либо на открытии следующего бара (e = 1) — решение накануне
            kand.append((int(daty[t][max(ent[j] - e, 0)]), -float(sila[t][j]), t, j, y))
    otkl, otkr = {t: np.zeros(len(tr[t]), dtype=bool) for t in bumagi}, []
    kand.sort(key=lambda c: c[:3])
    i = 0
    while i < len(kand):
        d, k = kand[i][0], i
        while k < len(kand) and kand[k][0] == d:
            k += 1
        otkr = [y for y in otkr if y >= d]                                # открыты на закрытии D−1: допущены раньше, решение о выходе не раньше D
        for _, _, t, j, y in kand[i:k]:
            if len(otkr) < m:
                otkr.append(y)
            else:
                otkl[t][j] = True
        i = k
    out = ({}, {}, {}, {})
    for t in bumagi:
        ent, x = spany[t]
        p, g, k = pos[t].copy(), gro[t].copy(), kom[t].copy()
        if otkl[t].any():
            doli = _doli(gro[t], kom[t], tr[t], ent, x, np.r_[ent[1:], len(p)])
            for j in np.flatnonzero(otkl[t]):
                p[ent[j]:x[j]] = 0.0
                for b, dg, dk in doli[j]:
                    g[b] -= dg
                    k[b] -= dk
        a = tr[t][~otkl[t]]
        a = a[(a[:, 0] >= pa_pb[t][0]) & (a[:, 0] < pa_pb[t][1])] if len(a) else a
        for o, x_ in zip(out, (p, g, k, a)):
            o[t] = x_
    return out
