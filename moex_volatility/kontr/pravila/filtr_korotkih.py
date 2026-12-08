"""K60: поле `razryv_otkr.filtr_korotkih` — фильтр коротких сделок по тренду бумаги или рынка (зеркало `filtr_dlinnyh` K48).

Контракт — `KARTOCHKA_43.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K60».
Тот же код, что у `filtr_dlinnyh`: `storony.filtr` (параметры `f`, `nizhe`). `nizhe`: короткая сделка только если C(D−1) строго ниже средней закрытий D−`okno` … D−1; `vyshe` — строго выше.
Длинные сделки не затрагиваются; вместе с `filtr_dlinnyh` допустим. Отбор — допуск баров (`vnutridnevnye.dopusk`), после `maks_signalov` и `zapas_do_celi`.
"""
from dataclasses import dataclass

from . import obshchee_k53 as ob53, storony as st

ZNAKI = ("nizhe", "vyshe")
DOPUSTIMO = {
    "razryv_otkr.filtr_korotkih.vid": "rynok | trend (K60; только при sila = z | polosa_doh | atr | z_mad | polosa_mad; блок filtr_korotkih — три ключа обязательны; совместимо с filtr_dlinnyh, porog_storon, zapret_korotkih, ili, zapas_do_celi, "
                                      "maks_signalov, ves.mnozhitel, ves.posle, ves.tormoz, otrasl_odin, vchera_obem, sklonnost, bez_bumag; podtverzhdenie, stop, otn_10, obem_otkr, vchera, vchera_sigma, limit и прочие необязательные поля блока — ошибка загрузки) — "
                                      "тот же ряд, что у filtr_dlinnyh: trend — сама бумага, rynok — индекс; короткая сделка разрешена по знаку (znak) относительно средней закрытий D−okno … D−1; длинные без фильтра",
    "razryv_otkr.filtr_korotkih.okno": "целое 5..250 (K60) — окно средней фильтра, дней",
    "razryv_otkr.filtr_korotkih.znak": "nizhe | vyshe (K60) — nizhe: короткая сделка только если C(D−1) строго ниже средней; vyshe: только если строго выше; равенство и нехватка окна — сделки нет",
}


@dataclass(frozen=True)
class FiltrKorotkih:
    vid: str                # без умолчаний: пропущенный ключ — ошибка загрузки
    okno: int
    znak: str


def proverit(p, r, d, v):
    """Ошибки загрузки `filtr_korotkih` блока r набора правил p (d — путь для сообщений); v(условие, сообщение) бросает VariantOshibka. null — ничего не проверяется."""
    f = r.filtr_korotkih
    if f is None:
        return
    v(f.vid in st.VIDY, f"{d}.filtr_korotkih.vid: {f.vid!r} (rynok либо trend)")
    v(not isinstance(f.okno, bool) and 5 <= f.okno <= 250, f"{d}.filtr_korotkih.okno: {f.okno!r} вне 5..250")
    v(f.znak in ZNAKI, f"{d}.filtr_korotkih.znak: {f.znak!r} (nizhe либо vyshe)")
    v(r.sila in ob53.SILY_DOPUSK, f"{d}: filtr_korotkih при sila = {r.sila!r} не определено (допустимы {', '.join(ob53.SILY_DOPUSK)})")
    zanyato = [k for k in ob53.CUZHIE if k != "filtr_dlinnyh" and getattr(r, k) is not None]      # `filtr_dlinnyh` — допустимо
    v(not zanyato, f"{d}: filtr_korotkih при {', '.join(zanyato)} не определено")
    v(p.ves is None or (p.ves.po_sile is None and p.ves.storony is None), f"{d}: filtr_korotkih при ves.po_sile, ves.storony не определено")


def maska(ist, vh, p, den):
    """По барам ряда `vh`: короткая сделка разрешена (тот же код, что `filtr_dlinnyh`)."""
    f = p.razryv_otkr.filtr_korotkih
    return st.filtr(ist, vh, p, den, f, nizhe=f.znak == "nizhe")
