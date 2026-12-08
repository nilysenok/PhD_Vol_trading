"""K57: поле `ves.po_sigme` — размер сделки по собственной изменчивости бумаги относительно медианы по составу.

Контракт — `KARTOCHKA_40.md`, «Определение новых полей»; принятые прочтения — `DVIZHOK.md`, «Дополнение K57».
σ_i(D) — стандартное отклонение (ddof = 1) дневных доходностей бумаги i за `okno` дней до D (тот же расчёт, что у `sila = z`: `vnutridnevnye.sigma_dnej`; день D не входит).
m(D) — медиана σ_j(D) по всем бумагам состава (из 17, имеющимся у источника) с барами в день D и определённой σ, включая саму бумагу.
Множитель сделки: `obratno` — min(c, m / σ_i); `pryamo` — min(c, σ_i / m). Он — шестой элемент сделки (`vnutridnevnye.raschet`), `ves.mnozhitel` и `ves.posle` применяются поверх.
σ_i не определена (или m не определена) — множитель 1.
"""
import math
from dataclasses import dataclass

import numpy as np

from . import obshchee_k53 as ob, vnutridnevnye as vn
from .shirota import BUMAGI

ZNAKI = ("obratno", "pryamo")
DOPUSTIMO = {
    "ves.po_sigme.okno": "целое 5..250 (K57; блок po_sigme — три ключа обязательны; только при блоке razryv_otkr с maks_signalov; совместимо с ves.mnozhitel, ves.posle, porog_storon, zapret_korotkih, ili, "
                         "zapas_do_celi, maks_signalov; несовместимо с ves.po_sile, ves.storony, ves.na_den, razryv_otkr.cel2, dolya_oborota и прочими необязательными полями блока) — окно σ бумаги, дней до D "
                         "(день D не входит; тот же расчёт, что у sila = z)",
    "ves.po_sigme.znak": "obratno | pryamo (K57) — obratno: множитель сделки min(predel, m / σ_i), pryamo: min(predel, σ_i / m); m — медиана σ по всем бумагам состава с определённой σ в день D, включая саму; "
                         "σ или m не определена — множитель 1",
    "ves.po_sigme.predel": "число > 0 (K57) — предел множителя c; вес сделки = mnozhitel · множитель (· koef posle); mnozhitel · c · max(1, koef posle) · maks_signalov ≤ 17",
}


@dataclass(frozen=True)
class PoSigme:
    okno: int               # без умолчаний: пропущенный ключ — ошибка загрузки
    znak: str
    predel: float


def proverit(p, imya, v, m, rukavov):
    """Ошибки загрузки `ves.po_sigme` ≠ null (вызов из `ves.proverit`; m — `maks_signalov` набора правил, rukavov — 17); v(условие, сообщение) бросает VariantOshibka."""
    r, d, b = p.ves, f"{imya}.ves.po_sigme", p.razryv_otkr
    ps = r.po_sigme
    v(not isinstance(ps.okno, bool) and 5 <= ps.okno <= 250, f"{d}.okno: {ps.okno!r} вне 5..250")
    v(ps.znak in ZNAKI, f"{d}.znak: {ps.znak!r} (obratno либо pryamo)")
    v(math.isfinite(ps.predel) and ps.predel > 0, f"{d}.predel: {ps.predel!r} (нужно число > 0)")
    v(math.isfinite(r.mnozhitel) and r.mnozhitel >= 1, f"{imya}.ves.mnozhitel: {r.mnozhitel!r} (при po_sigme нужно число ≥ 1)")
    v(r.po_sile is None and r.storony is None and r.na_den is None, f"{d}: при ves.po_sile, ves.storony, ves.na_den не определено")
    v(b is not None, f"{d}: только при блоке razryv_otkr")
    if b is None:
        return
    ob.obshchie(p, b, d, v, "ves.po_sigme")
    v(b.cel2 is None and b.dolya_oborota is None, f"{d}: при razryv_otkr.cel2, dolya_oborota не определено")
    v(m is not None, f"{d}: нужен razryv_otkr.maks_signalov")
    if m is not None and math.isfinite(ps.predel) and math.isfinite(r.mnozhitel):
        itog = r.mnozhitel * ps.predel * (max(1.0, r.posle.koef) if r.posle is not None and math.isfinite(r.posle.koef) else 1.0) * m
        v(itog <= rukavov * (1 + 1e-12), f"{d}: mnozhitel · predel · maks_signalov = {itog:g} > {rukavov} (сумма позиций больше 100 % капитала)")


def tablica(ist, p, div, den):
    """(сутки по возрастанию, σ бумаг (дни × бумаги; NaN — нет бара или σ не определена)) по бумагам из 17, имеющимся у источника; σ — `vnutridnevnye.sigma_dnej`, окно `po_sigme.okno`."""
    return tablica_okna(ist, p, div, den, p.ves.po_sigme.okno)


def tablica_okna(ist, p, div, den, okno):
    """K58: та же таблица σ при заданном окне — её же берёт `klass_sigma` (окно 20, как у `sila = z`): один код расчёта σ состава."""
    imeyutsya = set(ist.tikery(p.tf_vhoda, den))
    ryady = [ist.ryad(p.tf_vhoda, p.sessii, t, div, den) for t in BUMAGI if t in imeyutsya]
    dn = []
    for vh in ryady:
        d = vn.Dni(vh)
        dn.append((vh.t[d.nach] // vn.SUTKI, vn.sigma_dnej(d.cl, okno)) if d.n else (np.zeros(0, dtype=np.int64), np.zeros(0)))
    sutki = np.unique(np.concatenate([x[0] for x in dn])) if dn else np.zeros(0, dtype=np.int64)
    z = np.full((len(sutki), len(dn)), np.nan)
    for i, (dni, s) in enumerate(dn):
        z[np.searchsorted(sutki, dni), i] = s
    return sutki, z


def mnozhitel(ps, s, stroka):
    """Множитель по σ бумаги s и σ всех бумаг дня (строка таблицы): m — медиана определённых σ (включая s)."""
    zs = stroka[np.isfinite(stroka)]
    if not math.isfinite(s) or len(zs) == 0:
        return 1.0
    m = float(np.median(zs))
    return min(ps.predel, m / s if ps.znak == "obratno" else s / m)


def s_vesom(vh, d, p, tab, sdelki):
    """Сделки с шестым элементом — множителем по σ дня входа; ves.po_sigme = null — тот же список. tab — результат `tablica` (None при `po_sigme` ≠ null — ошибка)."""
    ps = None if p.ves is None else p.ves.po_sigme
    if ps is None or not sdelki:
        return sdelki
    if tab is None:
        raise ValueError("ves.po_sigme требует таблицу σ бумаг (ves_po_sigme.tablica)")
    sutki, z = tab
    sig, out = vn.sigma_dnej(d.cl, ps.okno), []
    for t in sdelki:
        k = int(np.searchsorted(d.nach, t[0], side="right")) - 1
        stroka = z[int(np.searchsorted(sutki, vh.t[d.nach[k]] // vn.SUTKI))]
        out.append((*t[:5], (t[5] if len(t) > 5 else 1.0) * mnozhitel(ps, float(sig[k]), stroka)))
    return out
