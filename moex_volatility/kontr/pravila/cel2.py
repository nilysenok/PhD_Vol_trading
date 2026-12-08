"""K56: поле `razryv_otkr.cel2` — выход в два приёма: доля `dolya` позиции закрывается на цели `cel` блока (уровень U1), остаток — на дальней цели `cel2.cel` (уровень U2) либо на закрытии дня.

Контракт — `KARTOCHKA_39.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K56».
U1 = O + cel·(C(D−1) − O), U2 = O + x·(C(D−1) − O), x = `cel2.cel` > cel. Обе части — по правилу уровня (`razryv_otkr.urovni`: бар открылся не хуже уровня — по открытию, иначе по уровню).
Остаток ищет U2 с бара достижения U1 включительно (U2 дальше U1: оба уровня могут сработать в одном баре — обе части в этом баре). Сделка одна: части — две записи с общим входом, у второй
седьмой элемент True («продолжение»): `vnutridnevnye.raschet` складывает её доход и комиссию в строку сделки; комиссия частей = комиссия целой сделки (доли `dolya` и 1 − `dolya`).
"""
import math
from dataclasses import dataclass

from . import obshchee_k53 as ob

DOPUSTIMO = {
    "razryv_otkr.cel2.dolya": "число (0, 1) (K56; блок cel2 — оба ключа обязательны; нужен cel блока; при sila = z | polosa_doh | atr | z_mad | polosa_mad, porog_storon, zapret_korotkih, ili, zapas_do_celi, "
                              "ves.mnozhitel, maks_signalov, vyhod_vremya; прочие необязательные поля блока, ves.po_sile, ves.storony, ves.na_den, ves.posle, dolya_oborota — ошибка загрузки) — доля позиции, "
                              "закрываемая при достижении уровня cel; остаток (1 − dolya) — при достижении cel2.cel либо на закрытии дня (цель не достигнута — вся позиция на закрытии дня, как без поля)",
    "razryv_otkr.cel2.cel": "число > cel блока (K56) — доля разрыва для дальнего уровня U2 = O + x·(C(D−1) − O) (правило уровня то же); значение больше 1 допустимо",
}


@dataclass(frozen=True)
class Cel2:
    dolya: float            # без умолчаний: пропущенный ключ — ошибка загрузки
    cel: float


def proverit(p, r, d, v):
    """Ошибки загрузки `cel2` блока r набора правил p (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    c = r.cel2
    if c is None:
        return
    v(math.isfinite(c.dolya) and 0 < c.dolya < 1, f"{d}.cel2.dolya: {c.dolya!r} вне (0, 1)")
    v(math.isfinite(c.cel), f"{d}.cel2.cel: {c.cel!r}")
    v(r.cel is not None, f"{d}.cel2: нужна цель cel блока")
    v(r.cel is None or not math.isfinite(c.cel) or c.cel > r.cel, f"{d}.cel2.cel: {c.cel!r} не больше cel = {r.cel!r}")
    ob.obshchie(p, r, d, v, "cel2")
    ves = p.ves
    v(r.dolya_oborota is None and (ves is None or (ves.na_den is None and ves.posle is None)), f"{d}.cel2: при dolya_oborota, ves.na_den, ves.posle не определено")


def uroven2(o, cp, c):
    """Дальний уровень U2 = O + x·(C(D−1) − O)."""
    return o + c.cel * (cp - o)


def razbit(vh, ie, pe, x, s, hit, U2, dolya, urovni):
    """Записи сделки для `vnutridnevnye.raschet`: hit — (бар, цена) первого срабатывания U1 в барах ie…x либо None (вся позиция — на закрытии бара x, как без поля).
    Часть 1 — доля dolya по U1; часть 2 — остаток (1 − dolya) по U2 с бара достижения U1 либо на закрытии бара x (седьмой элемент True — продолжение сделки)."""
    if hit is None:
        return [(ie, pe, x, vh.c[x], s)]
    b2, p2 = urovni(vh, hit[0], x, s, U2, None, 0) or (x, vh.c[x])
    return [(ie, pe, hit[0], hit[1], s, dolya), (ie, pe, b2, p2, s, 1.0 - dolya, True)]
