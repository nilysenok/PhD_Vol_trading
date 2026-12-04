"""K8: новые виды выбора круга 2 (W04–W10) для клетки (стратегия, бумага, год, исполнение). Определения — KRUG_2_opredeleniya.md.

Результат, как у `krug_vybor.vybor`: {'top10': [(k, оценка)], 'rezerv': bool | None}; для W04 / W06 в `top10` — все комбинации выбранного сигнала.
Окно — `krug_okno.pravilo_okno` (одно место); всё, что считается по Шарпу окна, берёт `krug_okno.sharpe_vektor` (округлён до 9 знаков).
Ничьи — меньший индекс комбинации.
"""
import numpy as np

from . import dvizhok, krug_okno as ko

POROG_EKSP = 5.0         # «фильтр экспозиции»: экспозиция окна > 5 %
EPS = ko.EPS_GOD         # сумма / просадка «не нулевые», если по модулю > 1e-12 (шум вычитания последней строки)
_KESH = {}


def ekspoziciya_okna(kub, sid, t, god, okno, e, ks=None, blok=4096):
    """Экспозиция окна, % — доля строк окна [a0, E) с q ≠ 0, по позициям куба без расчёта net; равна `krug_okno.prosadka_i_ekspoziciya` (тест)."""
    a0, E = ko.okno_strok(kub, t, god, okno)
    P = kub.poz(sid, t)
    ks = None if ks is None else np.asarray(ks, int)
    out = np.zeros(P.shape[0] if ks is None else len(ks))
    for i in range(0, len(out), blok):
        p = np.asarray(P[i:i + blok, :E] if ks is None else P[ks[i:i + blok], :E])
        pp = np.zeros_like(p)
        pp[:, 1:] = p[:, :-1]
        q = p if e == 0 else (np.where(p != 0, p, pp) if e == 1 else pp)
        out[i:i + blok] = np.count_nonzero(q[:, a0:], axis=1) / (E - a0) * 100
    return out


def _luchshie(score, n=10):
    return np.argsort(-score, kind="stable")[:n]


def _blok_signala(sid, K):
    nsig = len(dvizhok.seti(sid)[0])
    return nsig, K // nsig


def plato(kub, sid, t, god, okno, e, ic, kriterij):
    """W04 (kriterij 'vse'): сигнал с наибольшим средним Шарпом окна по всем комбинациям, голосуют все его комбинации; W05 ('top10'): 10 лучших внутри."""
    sh = ko.sharpe_vektor(kub, sid, t, god, okno, e, ic)
    nsig, m = _blok_signala(sid, len(sh))
    sr = np.round(sh.reshape(nsig, m).mean(axis=1), 9)
    i = int(np.argmax(sr))
    blok = np.arange(i * m, (i + 1) * m)
    if kriterij == "vse":
        return {"top10": [(int(k), float(sr[i])) for k in blok], "rezerv": None}
    return {"top10": [(int(blok[j]), float(sh[blok[j]])) for j in _luchshie(sh[blok])], "rezerv": None}


def _obshchee(kub, sid, bumagi, god, okno, e, ic):
    """(sh (бумаг, K), rang (бумаг, K) int64): Шарп окна каждой бумаги и ранг комбинации внутри бумаги (1 = лучший; ничья — меньший индекс); память на один блок."""
    klyuch = (str(getattr(kub, "papka", id(kub))), sid, tuple(bumagi), god, okno, e, ic, id(ko.pravilo_okna), id(dvizhok.seti))
    if _KESH.get("k") != klyuch:
        sh = np.stack([ko.sharpe_vektor(kub, sid, t, god, okno, e, ic) for t in bumagi])
        rang = np.empty(sh.shape, np.int64)
        np.put_along_axis(rang, np.argsort(-sh, axis=1, kind="stable"), np.broadcast_to(np.arange(1, sh.shape[1] + 1), sh.shape), axis=1)
        _KESH.clear()
        _KESH.update(k=klyuch, v=(sh, rang))
    return _KESH["v"]


def plato_obshchij(kub, sid, bumagi, god, okno, e, ic):
    """W06: один сигнал на все бумаги — наибольший средний Шарп окна по бумагам и комбинациям; голосуют все комбинации сигнала."""
    sh, _ = _obshchee(kub, sid, bumagi, god, okno, e, ic)
    nsig, m = _blok_signala(sid, sh.shape[1])
    sr = np.round(sh.reshape(len(bumagi), nsig, m).mean(axis=(0, 2)), 9)
    i = int(np.argmax(sr))
    return {"top10": [(int(k), float(sr[i])) for k in range(i * m, (i + 1) * m)], "rezerv": None}


def pervye(adm, *klyuchi, n=10):
    """n индексов: сначала допущенные (adm), затем остальные — в порядке ключей (по возрастанию; ничья — меньший индекс). Возвращает (индексы, rezerv = допущенных меньше n)."""
    k = np.arange(len(adm))
    order = np.lexsort((k, *reversed(klyuchi)))
    top = np.concatenate([order[adm[order]], order[~adm[order]]])[:n]
    return top, int(adm.sum()) < n


def obshchie_dop(kub, sid, bumagi, god, okno, e, ic):
    """W07: как V13 (сумма рангов по бумагам), но допущены комбинации со средней по бумагам экспозицией окна > 5 %."""
    sh, rang = _obshchee(kub, sid, bumagi, god, okno, e, ic)
    ex = np.mean([ekspoziciya_okna(kub, sid, t, god, okno, e) for t in bumagi], axis=0)
    rs = rang.sum(axis=0)
    top, rezerv = pervye(ex > POROG_EKSP, rs)
    return {"top10": [(int(k), float(rs[k]) / len(bumagi)) for k in top], "rezerv": bool(rezerv)}


def szhatie(kub, sid, t, bumagi, god, okno, e, ic):
    """W08: оценка = (ранг внутри бумаги + средний ранг по бумагам) / 2 (в целых: nb·r + Σr); допущены комбинации с экспозицией окна бумаги > 5 %."""
    sh, rang = _obshchee(kub, sid, bumagi, god, okno, e, ic)
    nb = len(bumagi)
    ocenka = nb * rang[list(bumagi).index(t)] + rang.sum(axis=0)
    top, rezerv = pervye(ekspoziciya_okna(kub, sid, t, god, okno, e) > POROG_EKSP, ocenka)
    return {"top10": [(int(k), float(ocenka[k]) / (2 * nb)) for k in top], "rezerv": bool(rezerv)}


def kalmar(kub, sid, t, god, okno, e, ic):
    """W09: чистая сумма окна / |наибольшая просадка окна|; ярусы: (1) допущенные с суммой > 0 и просадкой (по Кальмару), (2) допущенные без них, (3) остальные (по Шарпу)."""
    sh = ko.sharpe_vektor(kub, sid, t, god, okno, e, ic)
    s = ko.summy_okna(kub, sid, t, god, okno, e, ic)[1]
    ex = ekspoziciya_okna(kub, sid, t, god, okno, e)
    kand = np.flatnonzero((ex > POROG_EKSP) & (s > EPS))
    dd, _ = ko.prosadka_i_ekspoziciya(kub, sid, t, god, okno, e, ic, kand)
    est = dd < -EPS
    kal = np.full(len(sh), -np.inf)
    kal[kand[est]] = np.round(s[kand[est]] / -dd[est], 9)
    yarus = np.where(np.isfinite(kal), 0, np.where(ex > POROG_EKSP, 1, 2))
    order = np.lexsort((np.arange(len(sh)), np.where(yarus == 0, 0.0, -sh), -np.where(yarus == 0, kal, 0.0), yarus))[:10]
    return {"top10": [(int(k), float(kal[k]) if np.isfinite(kal[k]) else float(sh[k])) for k in order], "rezerv": bool(est.sum() < 10)}


def min_prosadka(kub, sid, t, god, okno, e, ic):
    """W10: среди комбинаций с Шарпом окна > 0 и экспозицией > 5 % — 10 с наименьшей |просадкой окна|; не хватает — добор лучшими по Шарпу."""
    sh = ko.sharpe_vektor(kub, sid, t, god, okno, e, ic)
    kand = np.flatnonzero(sh > 0)
    dd, ex = ko.prosadka_i_ekspoziciya(kub, sid, t, god, okno, e, ic, kand)
    adm = np.zeros(len(sh), bool)
    adm[kand[ex > POROG_EKSP]] = True
    pr = np.zeros(len(sh))
    pr[kand] = -dd
    top, rezerv = pervye(adm, np.where(adm, pr, 0.0), np.where(adm, 0.0, -sh))     # допущенные — по |просадке|; остальные — по убыванию Шарпа
    return {"top10": [(int(k), float(pr[k]) if adm[k] else float(sh[k])) for k in top], "rezerv": bool(rezerv)}


def vybor(kub, klyuch, sid, t, god, e, bumagi=None):
    """Выбор клетки для новых видов (`krug_vybor.vybor` передаёт сюда poisk из `POISKI_KRUGA_2`)."""
    okno, poisk, kriterij, ic, filtr = klyuch
    if poisk == "plato":
        return plato(kub, sid, t, god, okno, e, ic, kriterij)
    if poisk == "plato_obsh":
        return plato_obshchij(kub, sid, bumagi, god, okno, e, ic)
    if poisk == "obsh_dop":
        return obshchie_dop(kub, sid, bumagi, god, okno, e, ic)
    if poisk == "szhatie":
        return szhatie(kub, sid, t, bumagi, god, okno, e, ic)
    if poisk == "kalmar":
        return kalmar(kub, sid, t, god, okno, e, ic)
    if poisk == "minprosadka":
        return min_prosadka(kub, sid, t, god, okno, e, ic)
    if poisk == "sluchajnye":
        from . import krug2_sluchajnyj
        return {"top10": [(k, float("nan")) for k in krug2_sluchajnyj.nabor(sid, t, god, 0)], "rezerv": None}
    raise ValueError(f"поиск {poisk}")


POISKI_KRUGA_2 = ("plato", "plato_obsh", "obsh_dop", "szhatie", "kalmar", "minprosadka", "sluchajnye")
