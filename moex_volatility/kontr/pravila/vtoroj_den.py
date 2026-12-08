"""K49: поле `razryv_otkr.vtoroj_den` — вход второго дня.

Контракт — `KARTOCHKA_33.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K49».
День D: сделка блока открыта, цель U за день не достигнута и закрытие C(D) осталось за целью (длинная: C(D) < U; короткая: C(D) > U) — условие по данным дня D целиком.
Тогда в следующий торговый день бумаги D+1 открывается сделка в ту же сторону: вход — по правилу исполнения варианта на первом баре дня, цель — тот же U (первый бар открылся не хуже U — сделки нет),
выход — закрытие D+1. Цепочки нет. Если в D+1 у бумаги своя сделка блока — исполняется она, сделки второго дня нет. В `maks_signalov` дня D+1 сделка второго дня не считается.
Допуски бара (`trend`, `rynok`, `filtr_dlinnyh`), запрет коротких (`zapret_korotkih`, по дню D+1), `razgon` и минимум баров дня — как у обычного входа.
"""
import numpy as np

from . import vnutridnevnye as vn, zapret_korotkih as zk

VIDY = ("dobavit", "tolko")
DOPUSTIMO = {
    "razryv_otkr.vtoroj_den": "null | dobavit | tolko (K49; требует cel; несовместимо с vyhod_vremya, uderzhanie_dnej, ves.po_sile, limit, podtverzhdenie, stop, otn_10, obem_otkr, vchera, vchera_sigma, sila = diapazon, vchera_z, vchera_polosa) — "
                              "сделка блока дня D открыта, цель U не достигнута и C(D) за целью: в D+1 вход в ту же сторону на первом баре (по правилу исполнения варианта; открытие не хуже U — сделки нет), цель U, выход — закрытие D+1; "
                              "цепочки нет; своя сделка блока в D+1 — исполняется она; dobavit — сделки блока и второго дня, tolko — только второго дня",
}
SILY_NET = ("diapazon", "vchera_z", "vchera_polosa")


def proverit(r, d, v):
    """Ошибки загрузки `vtoroj_den` блока r (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    if r.vtoroj_den is None:
        return
    v(r.vtoroj_den in VIDY, f"{d}.vtoroj_den: {r.vtoroj_den!r} (dobavit, tolko либо null)")
    v(r.cel is not None, f"{d}.vtoroj_den: нужна цель cel")
    v(r.vyhod_vremya is None and r.uderzhanie_dnej is None, f"{d}.vtoroj_den: при vyhod_vremya, uderzhanie_dnej не определено")
    v(r.limit is None and r.podtverzhdenie is None and r.stop is None and r.otn_10 is None and r.obem_otkr is None and r.vchera is None and r.vchera_sigma is None,
      f"{d}.vtoroj_den: при limit, podtverzhdenie, stop, otn_10, obem_otkr, vchera, vchera_sigma не определено")
    v(r.sila not in SILY_NET, f"{d}.vtoroj_den: при sila = {r.sila!r} не определено")


def ne_dostignuta(vh, d, k, ie, s, U, urovni):
    """Цель U за день k (сделка входит на баре ie) не достигнута и закрытие дня за целью — по барам дня k целиком."""
    l = int(d.kon[k])
    return s * (vh.c[l] - U) < 0 and urovni(vh, ie, l, s, U, None, 0) is None


def vtoroj(vh, d, dop, e, razgon, k, s, U, zk_ok, urovni):
    """Сделка второго дня (кортеж как у `razryv_otkr.sdelki`) по дню k = D; None — сделки нет."""
    j = k + 1
    f, l = int(d.nach[j]), int(d.kon[j])
    if d.baru[j] < vn.MIN_BAROV or f < razgon or not dop[0 if s > 0 else 1][f] or (s < 0 and zk_ok is not None and not zk_ok[j]):
        return None
    if s * (vh.o[f] - U) >= 0:                                       # первый бар дня открылся не хуже цели — сделки нет
        return None
    ie = f if e == 0 else f + 1
    hit = urovni(vh, ie, l, s, U, None, 0)
    ix, px = (l, vh.c[l]) if hit is None else hit
    return (ie, vh.o[ie], ix, px, s)


def vtorye(vh, d, dop, e, razgon, r, kand, bloki, urovni):
    """Сделки второго дня. kand — список (день, бар входа, сторона, U) сделок блока; bloki — сделки блока (дни D+1 со своей сделкой пропускаются)."""
    svoi = {int(np.searchsorted(d.nach, t[0], side="right")) - 1 for t in bloki}
    zk_ok = zk.maska(vh, d) if r.zapret_korotkih else None
    out = []
    for k, ie, s, U in kand:
        if k + 1 >= d.n or k + 1 in svoi or not ne_dostignuta(vh, d, k, ie, s, U, urovni):
            continue
        t = vtoroj(vh, d, dop, e, razgon, k, s, U, zk_ok, urovni)
        if t is not None:
            out.append(t)
    return out
