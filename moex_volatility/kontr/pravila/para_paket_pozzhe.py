"""K65 (К-071): исполнение «вход на `bary` баров позже» для члена разрыва на открытии (`razryv_otkr`) — отдельный параметр исполнения в новом модуле; поведение по умолчанию не меняется.

Контекст `vhod_pozzhe(bary)` на время счёта подменяет `razryv_otkr.sdelki` функцией `sdelki_so_sdvigom`; вне контекста и при отсутствии контекста движок прежний.
Прочтение (класс B): сигнал, день и вес сделки — как у основного исполнения; бар входа = бар входа основного исполнения (e = 0: первый бар дня, e = 1: второй) + `bary`, цена входа — открытие этого бара;
сделки без бара входа в дне нет; выход — по тем же правилам (цель `cel` от открытия первого бара и закрытия предыдущего дня, время выхода, закрытие дня), но от нового бара входа; отбор `zapas_do_celi` — от цены нового входа.
Поддержаны только поля блока, которые есть у BF02 (иначе `ValueError`): sila, okno, porog, cel, vyhod_vremya, maks_signalov, ili, porog_storon, zapret_korotkih, zapas_do_celi.
При `bary = 0` результат побитно равен `razryv_otkr.sdelki` (тест).
"""
import contextlib
import dataclasses

import numpy as np

from . import razryv_otkr as ro, vnutridnevnye as vn, zapas_do_celi as zdc

POLYA = {"sila", "okno", "porog", "cel", "vyhod_vremya", "maks_signalov", "ili", "porog_storon", "zapret_korotkih", "zapas_do_celi"}
SDELKI = ro.sdelki          # исходная функция движка; подмена снимается при выходе из контекста


def _proverit(r):
    lishnie = [f.name for f in dataclasses.fields(r) if f.name not in POLYA and getattr(r, f.name) is not None]
    if lishnie:
        raise ValueError(f"vhod_pozzhe: поля блока {lishnie} не поддержаны")


def sdelki_so_sdvigom(vh, d, dop, p, e, razgon, ind=None, chislo=None, comm=None, tab=None, bary=1):
    """Сделки одной бумаги как `razryv_otkr.sdelki`, но со входом на `bary` баров позже. Кандидаты — сделки движка без отбора `zapas_do_celi`; дальше — пересчёт входа, выхода и отбора."""
    r = p.razryv_otkr
    _proverit(r)
    kand = SDELKI(vh, d, dop, dataclasses.replace(p, razryv_otkr=dataclasses.replace(r, zapas_do_celi=None)), e, razgon, ind, chislo, comm, tab)
    out = []
    for ie0, _, _, _, s, *ostalnoe in kand:
        k = int(np.searchsorted(d.nach, ie0, side="right")) - 1
        f, l, ie = int(d.nach[k]), int(d.kon[k]), ie0 + bary
        if ie > l:
            continue
        U = None if r.cel is None else vh.o[f] + r.cel * (d.cl[k - 1] - vh.o[f])
        x = l if r.vyhod_vremya is None else vn.bar_vremeni(d, k, vn.vremya(r.vyhod_vremya))
        x = max(f if x is None else x, ie)
        if r.zapas_do_celi is not None and not zdc.otkryvat(r.zapas_do_celi, vh.o[ie], U, s):
            continue
        ix, px = x, vh.c[x]
        hit = ro.urovni(vh, ie, x, s, U, None, 0)
        if hit is not None:
            ix, px = hit
        out.append((ie, vh.o[ie], ix, px, s, *ostalnoe))
    return out


@contextlib.contextmanager
def vhod_pozzhe(bary):
    """На время контекста сделки блока `razryv_otkr` — со входом на `bary` баров позже (0 — основное исполнение через тот же пересчёт)."""
    if int(bary) < 0:
        raise ValueError("bary >= 0")
    ro.sdelki = lambda *a, **kw: sdelki_so_sdvigom(*a, **kw, bary=int(bary))
    try:
        yield
    finally:
        ro.sdelki = SDELKI
