"""Ц11в: всё, что считается после ядра (C_KONTRAKT_DOP3.md, раздел 2): `vyhod_okno`, `predel_nochi`, `vtoroe`, `stop_pct`.

Порядок: (1) хвост `vyhod_okno` у каждого правила; (2) `predel_nochi`; (3) сочетание `vtoroe` (razmer · max(ves_pervogo · poz1, poz2));
(3а) `chast_vyhod` (`c_chast`); (4) `stop_pct`; (4а) `ves_atr` (`c_ves_atr`); (5) предел убытка дня `predel_ubytka_dnya_pct`
(`c_predel_dnya`, ДОП4 раздел 4); (6) плечо Σ|poz|/17 ≤ 1 по итогу;
(7) сделки из итоговой позиции. Шаги только уменьшают позицию либо растягивают выход.
Позиция `poz[t]` — позиция с открытия бара t (уже после сдвига на бар); `kod[t]` — код причины выхода на баре РЕШЕНИЯ (индекс PRICHINY),
выход исполняется на баре t+1. Модули соседей берутся через `importlib` (как в `c_dvizhok`).
"""
from __future__ import annotations

import heapq
import importlib

import numpy as np

POLYA = ("vyhod_okno", "stop_pct", "predel_nochi", "predel_ubytka_dnya_pct")  # последнее — Ц13г, ДОП4 раздел 4
POLYA_C12 = ("ves_atr", "chast_vyhod")  # Ц17е, ДОП5 разделы 3 и 5: шаги 4а и 3а
POLYA_C23 = ("vyhod_rost",)  # Ц32а, ДОП7: шаг 1б (после хвоста `vyhod_okno`, до `predel_nochi`), только базовое правило
POLYA_C65 = ("vyhod_plyus",)  # Ц65а, ДОП9: шаг 1в (после `vyhod_rost`, до `predel_nochi`), только базовое правило
VREMYA, STOP = 1, 2  # индексы c_ispolnenie.PRICHINY
BOL = 1 << 60


def _mod(imya: str):
    return importlib.import_module(imya)


def nuzhen(op: dict) -> bool:
    """Нужен ли счёт после ядра: есть `vtoroe` или непустое поле раздела 2 (None в канон не пишется)."""
    return "vtoroe" in op or any(op.get(p) is not None for p in POLYA + POLYA_C12 + POLYA_C23 + POLYA_C65)


def otrezki(poz):
    """Начала и концы (последний ненулевой бар) отрезков ненулевой позиции."""
    nz = poz != 0.0
    pred = np.concatenate([[False], nz[:-1]])
    sled = np.concatenate([nz[1:], [False]])
    return np.flatnonzero(nz & ~pred), np.flatnonzero(nz & ~sled)


def _minuty(b):
    vr = b["vremya"]
    return (vr.dt.hour * 60 + vr.dt.minute).to_numpy()


def hvost(b, poz, kod, okno, tf):
    """Шаг 1: выход с причиной `vremya` на баре с началом в [a, b) растягивается равными долями по открытию баров окна
    (poz = q·(1 − (⌊(мин − a)/бар⌋ + 1)/n)); цена выхода — среднее открытий, комиссия — на каждом баре хвоста.
    Код `vremya` переезжает на последний ненулевой бар хвоста. Выход вне окна — как в ядре."""
    minuty = _mod("c_variant").minuty
    a, kon, bar = minuty(okno[0]), minuty(okno[1]), 60 if tf == "H1" else 10
    n = (kon - a) // bar
    mn, den = _minuty(b), b["den"].to_numpy()
    yadro, poz, kod = poz, poz.copy(), kod.copy()
    for L in otrezki(yadro)[1]:
        e = L + 1
        if e >= len(yadro) or kod[L] != VREMYA or not a <= mn[e] < kon:
            continue
        q, j, posl = yadro[L], e, L
        while j < len(yadro) and den[j] == den[e] and mn[j] < kon and yadro[j] == 0.0:
            poz[j] = q * (1.0 - ((mn[j] - a) // bar + 1) / n)
            posl = j if poz[j] != 0.0 else posl
            j += 1
        kod[L], kod[posl] = 0, VREMYA
    return poz, kod


def stop(b, poz, kod, p):
    """Шаг 4: стоп по бумаге на итоговой позиции. Отрезок — подряд ненулевые бары, цена входа — open первого бара; первое закрытие
    не лучше `вход·(1 ∓ p/100)` → позиция 0 с бара t+1 до конца отрезка (без повторного входа), причина `stop` на баре t."""
    poz, kod = poz.copy(), kod.copy()
    o, c = b["open"].to_numpy(np.float64), b["close"].to_numpy(np.float64)
    for s, L in zip(*otrezki(poz)):
        storona = np.sign(poz[s])
        uroven = o[s] * (1.0 - storona * p / 100.0)
        srab = np.flatnonzero(storona * (c[s:L + 1] - uroven) <= 0.0)
        if len(srab) and s + srab[0] < L:
            t = s + srab[0]
            poz[t + 1:L + 1] = 0.0
            kod[L], kod[t] = 0, STOP
    return poz, kod


def _sila(sob_t, s):
    """Сила отрезка — `sila` правила на последнем баре с событием входа раньше начала отрезка s."""
    idx = np.flatnonzero(np.asarray(sob_t["napr"])[:s])
    return float(sob_t["sila"][idx[-1]]) if len(idx) else 0.0


def predel(rynok, pravila, n):
    """Шаг 2: не больше `n` бумаг в ночных отрезках (оба правила вместе). По сетке времени: сначала освобождаются бумаги, чьи отрезки
    кончились, затем отрезки, начинающиеся в этот момент, — по убыванию силы (равенство — алфавит); бумага, уже занятая другим
    отрезком, места не берёт; непринятый отрезок обнуляется целиком. `pravila` меняются на месте."""
    nachala = []
    for k, pr in enumerate(pravila):
        for t in rynok["bumagi"]:
            isetki = rynok["bary"][t]["i_setki"].to_numpy()
            for s, L in zip(*otrezki(pr["poz"][t])):
                konec = isetki[L + 1] if L + 1 < len(isetki) else BOL
                nachala.append((int(isetki[s]), -_sila(pr["sob"][t], s), t, k, int(s), int(L), int(konec)))
    zanyato, koncy = {}, []
    for moment, _, t, k, s, L, konec in sorted(nachala, key=lambda e: e[:4]):
        while koncy and koncy[0][0] <= moment:
            _, tk = heapq.heappop(koncy)
            zanyato[tk] -= 1
            if zanyato[tk] == 0:
                del zanyato[tk]
        if t in zanyato or len(zanyato) < n:
            zanyato[t] = zanyato.get(t, 0) + 1
            heapq.heappush(koncy, (konec, t))
        else:
            pravila[k]["poz"][t][s:L + 1] = 0.0
            pravila[k]["kod"][t][L] = 0


def _jadro_op(op, **zamena):
    """Описание для ядра: без `stop_pct`, `predel_nochi`, `vtoroe`, полей круга 12 (`otbor_bumag` — запретом; `ves_atr`, `chast_vyhod` —
    шагами после ядра); «1/N» без `top_n` — размер 1 (масштаб — после предела)."""
    snyaty = ("predel_ubytka_dnya_pct", "otbor_bumag", *POLYA_C12, *POLYA_C23, *POLYA_C65)
    d = dict({k: v for k, v in op.items() if k not in snyaty}, stop_pct=None, predel_nochi=None, vtoroe=None, **zamena)
    if d.get("top_n") is None:
        d["ves"] = "1/17"
    return _mod("c_variant").normalizovat(d)


def _pravilo(rynok, op_k, s_sobytiyami, zapret=None):
    """Обычный прогон ядра одного правила: позиции, коды причин выхода по барам решения, события (для силы).
    `zapret` — запрет входа `otbor_bumag` (день K × бумага): одна и та же маска у обоих правил."""
    D, isp = _mod("c_dvizhok"), _mod("c_ispolnenie")
    raschet = D._Raschet(rynok, op_k, zapret)
    poz, sd = raschet.schitat()
    kod = {t: isp.kody_iz_sdelok(rynok["bary"][t], sd[sd["ticker"] == t]) for t in rynok["bumagi"]}
    return {"op": op_k, "poz": poz, "kod": kod, "sob": raschet.sobytiya_baza() if s_sobytiyami else None}


def _pravila(rynok, op, zapret=None):
    var, predel_n = _mod("c_variant"), op.get("predel_nochi") is not None
    vt = op.get("vtoroe")
    op1 = _jadro_op(op, razmer=1.0) if vt else _jadro_op(op)
    pravila = [_pravilo(rynok, op1, predel_n, zapret)]
    if vt:  # второе правило: умолчания контракта; `sila_po` общий (ДОП3, раздел 2)
        op2 = var.normalizovat({"strategiya": op["strategiya"], "tf": op["tf"], **vt["opisanie"],
                                "sila_po": op.get("sila_po", "otkl")})
        pravila.append(_pravilo(rynok, op2, predel_n, zapret))
    return pravila


def schitat(rynok: dict, op: dict, zapret=None):
    """Счёт варианта с `vtoroe` и/или полями после ядра → (poz по бумагам, журнал сделок). `op` — канон `normalizovat`.
    `zapret` — запрет входа `otbor_bumag` (день K × бумага, True — снят): идёт в ядро обоих правил (ДОП5 раздел 2)."""
    D, isp = _mod("c_dvizhok"), _mod("c_ispolnenie")
    pravila, bumagi = _pravila(rynok, op, zapret), rynok["bumagi"]
    for pr in pravila:  # шаг 1
        if pr["op"].get("vyhod_okno"):
            for t in bumagi:
                pr["poz"][t], pr["kod"][t] = hvost(rynok["bary"][t], pr["poz"][t], pr["kod"][t], pr["op"]["vyhod_okno"], op["tf"])
    if op.get("vyhod_rost") is not None:  # шаг 1б (Ц32а, ДОП7): базовое правило; второму поле запрещено
        vr = _mod("c_vyhod_rost")
        for t in bumagi:
            pravila[0]["poz"][t], pravila[0]["kod"][t] = vr.primenit(rynok["bary"][t], pravila[0]["poz"][t], pravila[0]["kod"][t], op["vyhod_rost"])
    if op.get("vyhod_plyus") is not None:  # шаг 1в (Ц65а, ДОП9): базовое правило; второму поле запрещено
        vp = _mod("c_vyhod_plyus")
        for t in bumagi:
            pravila[0]["poz"][t], pravila[0]["kod"][t] = vp.primenit(rynok["bary"][t], pravila[0]["poz"][t], pravila[0]["kod"][t], op["vyhod_plyus"])
    if op.get("predel_nochi") is not None:  # шаг 2
        predel(rynok, [pr for pr in pravila if pr["op"]["perenos"]], op["predel_nochi"])
    f = isp.N_BUMAG / op["predel_nochi"] if op.get("ves") == "1/N" and op.get("top_n") is None and op.get("predel_nochi") else 1.0
    poz, kod = {}, {}
    for t in bumagi:  # шаг 3
        p1, k1 = pravila[0]["poz"][t], pravila[0]["kod"][t]
        if len(pravila) == 1:
            poz[t], kod[t] = f * p1, k1
            continue
        poz[t] = op["razmer"] * f * np.maximum(op["vtoroe"]["ves_pervogo"] * p1, pravila[1]["poz"][t])
        kod[t] = np.where(k1 != 0, k1, pravila[1]["kod"][t])
    if op.get("chast_vyhod") is not None:  # шаг 3а (Ц17д/е, ДОП5 раздел 5): до стопа; коды причин не меняются
        poz = _mod("c_chast").primenit(rynok, poz, op["chast_vyhod"])
    if op.get("stop_pct") is not None:  # шаг 4
        for t in bumagi:
            poz[t], kod[t] = stop(rynok["bary"][t], poz[t], kod[t], op["stop_pct"])
    if op.get("ves_atr") is not None:  # шаг 4а (ДОП5 раздел 3): вес отрезка и нормировка плеча; до предела дня
        poz = _mod("c_ves_atr").primenit(rynok, poz, op["ves_atr"], op["razmer"])
    if op.get("predel_ubytka_dnya_pct") is not None:  # шаг 5 (Ц13г): по всем позициям варианта, порог — % капитала при razmer = 1
        poz, kod = _mod("c_predel_dnya").primenit(rynok, poz, kod, op["predel_ubytka_dnya_pct"], op["razmer"])
    D._plecho(rynok, poz)  # шаг 6
    return poz, isp.sdelki_iz_pozicij(rynok["bary"], poz, kod)  # шаг 7
