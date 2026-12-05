"""M6a: «общий уровень блока» (карточка K3, поле vybor_ex / vybor_sig = "blok_obshchij"). Точка слоя исполнения (и/или сигнальная
точка) выбирается ОДНА на все бумаги: на окне отбора каждой бумаги [a, b) считается средний Шарп окна по всем конфигурациям
(маска сетки варианта) каждой точки слоя исполнения (комиссия отбора варианта), затем эти средние усредняются по бумагам с
окном не короче min_barov; берётся точка с наибольшим средним (равенство — меньший номер). vybor_sig — сигнальная точка внутри
выбранной точки исполнения (если vybor_ex не задан — по всем точкам исполнения). K лучших конфигураций — по каждой бумаге
отдельно внутри выбранных точек (m_otbor.vybrat_po_bumage). Окна берутся только до b = индекс(T) − 1: честность та же, что у
остального отбора. Номер конфигурации: (i_sig·n_rm + i_rm)·n_ex + i_ex (m_chtenie.Kesh)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import m_yadro as YD  # noqa: E402

VYBOR = ("blok", "blok_obshchij")


def obshchij(v):
    """Вариант использует «общий уровень блока» (хотя бы одно из полей vybor_ex / vybor_sig)."""
    return "blok_obshchij" in (v.get("vybor_ex"), v.get("vybor_sig"))


def _sredn(x3, m3, osi):
    """Среднее x3 по осям osi среди конфигураций маски m3; точка без конфигураций маски — −∞ (не выбирается)."""
    n = m3.sum(axis=osi)
    return np.where(n > 0, x3.sum(axis=osi) / np.maximum(n, 1), -np.inf)


def _sharpe_po_tochkam(kesh, S, s, okna_k, v, maska, min_barov):
    """[(n_sig, n_rm, n_ex) Шарп окна каждой конфигурации маски (вне маски 0)] по бумагам с окном не короче min_barov."""
    n_sig, n_rm, n_ex = kesh.razmer(s)
    res = []
    for t, (a, b) in okna_k.items():
        if b - a < min_barov:
            continue
        _, index = kesh.poz(s, t)
        st = S.poluchit(kesh, s, t, a, b, v["komissiya_otbora"])
        sh = YD.ocenki(st, b - a, "sharp")[0][index]
        res.append(np.where(maska, sh, 0.0).reshape(n_sig, n_rm, n_ex))
    return res


def vybrat_tochki(kesh, S, s, okna_k, v, maska, min_barov=30):
    """{"ex": номер точки слоя исполнения | None, "sig": номер сигнальной точки | None} на одну дату переотбора; okna_k — окна
    [a, b) всех бумаг кэша. Нет бумаги с окном не короче min_barov — обе None (позиций ни у кого не будет)."""
    shs = _sharpe_po_tochkam(kesh, S, s, okna_k, v, maska, min_barov)
    itog = {"ex": None, "sig": None}
    if not shs:
        return itog
    m3 = maska.reshape(shs[0].shape)
    if v.get("vybor_ex") == "blok_obshchij":
        itog["ex"] = int(np.argmax(np.mean([_sredn(x, m3, (0, 1)) for x in shs], axis=0)))
    if v.get("vybor_sig") == "blok_obshchij":
        ex = itog["ex"]
        if ex is None:
            sred = [_sredn(x, m3, (1, 2)) for x in shs]
        else:
            sred = [_sredn(x[:, :, ex], m3[:, :, ex], 1) for x in shs]
        itog["sig"] = int(np.argmax(np.mean(sred, axis=0)))
    return itog


def maska_tochek(razmer, tochki):
    """bool по конфигурациям: лежит в выбранной точке слоя исполнения и в выбранной сигнальной точке (None — без ограничения)."""
    n_sig, n_rm, n_ex = razmer
    c = np.arange(n_sig * n_rm * n_ex)
    m = np.ones(len(c), dtype=bool)
    if tochki.get("ex") is not None:
        m &= c % n_ex == tochki["ex"]
    if tochki.get("sig") is not None:
        m &= c // (n_rm * n_ex) == tochki["sig"]
    return m
