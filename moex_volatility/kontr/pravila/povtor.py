"""K50: поле `razryv_otkr.povtor` — повторный вход в ту же сторону после выхода сделки блока по цели.

Контракт — `KARTOCHKA_34.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K50».
После выхода по цели в баре j дня D: с бара j+1 условие возврата — закрытие бара k за ценой открытия дня O (длинная: close(k) ≤ O; короткая: close(k) ≥ O) — проверяется по закрытию бара k;
вход — по правилу исполнения варианта (e = 0: по закрытию бара k; e = 1: по открытию бара k+1), если после бара входа остаётся не меньше `ZAPAS` баров до конца основной сессии.
Цель — тот же U, с бара после бара входа; выход — цель либо закрытие дня. Повторная сделка, закрытая по цели, порождает следующую; всего повторов за день на бумагу не больше n.
"""
ZAPAS = 6
DOPUSTIMO = {
    "razryv_otkr.povtor": "null | 1 | 2 (K50; требует cel; несовместимо с maks_signalov_storony, cel_storon, vyhod_vremya, otn_10, obem_otkr, vtoroj_den, uderzhanie_dnej, limit, podtverzhdenie, stop, sila = diapazon, ves.po_sile) — "
                          "после выхода сделки блока по цели в баре j: с бара j+1 закрытие бара k за ценой открытия дня O (длинная: ≤ O, короткая: ≥ O) и после бара входа не меньше 6 баров до конца сессии — "
                          "повторный вход в ту же сторону (по закрытию бара k либо по открытию бара k+1), цель тот же U с бара после входа, иначе выход по закрытию дня; всего повторов в день на бумагу не больше значения; "
                          "каждая — отдельная сделка с комиссией; в maks_signalov не считается",
}


def proverit(r, d, v):
    """Ошибки загрузки `povtor` блока r (общие — `odin_storony.proverit`); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    if r.povtor is None:
        return
    v(type(r.povtor) is int and r.povtor in (1, 2), f"{d}.povtor: {r.povtor!r} (1, 2 либо null)")
    v(r.cel is not None, f"{d}.povtor: нужна цель cel")
    v(r.vyhod_vremya is None and r.otn_10 is None and r.obem_otkr is None, f"{d}.povtor: при vyhod_vremya, otn_10, obem_otkr не определено")


def vhod(vh, O, l, s, j, e):
    """(бар входа, цена входа) первого повторного входа стороны s в барах после бара j дня с последним баром l; None — нет. O — открытие дня."""
    for b in range(j + 1, l + 1):
        ie = b if e == 0 else b + 1
        if l - ie < ZAPAS:
            return None
        if s * (vh.c[b] - O) <= 0:
            return ie, (vh.c[b] if e == 0 else vh.o[ie])
    return None


def povtory(vh, f, l, s, U, hit, e, n, urovni):
    """Повторные сделки (кортежи как у `razryv_otkr.sdelki`) после сделки блока; f — первый бар дня, l — последний, U — цель, hit — (бар, цена) выхода сделки блока по цели
    либо None (выход по закрытию дня — повторов нет), n — наибольшее число повторов, urovni(vh, ie, x, s, U, W, sdvig_U) — `razryv_otkr.urovni`."""
    if hit is None:
        return []
    j, out, O = hit[0], [], vh.o[f]
    while len(out) < n:
        x = vhod(vh, O, l, s, j, e)
        if x is None:
            break
        hit = urovni(vh, x[0], l, s, U, None, 1)
        out.append((x[0], x[1], *((l, vh.c[l]) if hit is None else hit), s))
        if hit is None:
            break
        j = hit[0]
    return out
