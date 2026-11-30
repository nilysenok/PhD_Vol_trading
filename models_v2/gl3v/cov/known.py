"""Известные ответы главной таблицы (`--check-known`); мутанты — в tests/test_gl3v_cov_*.py."""

from __future__ import annotations

import re

from . import cells as C
from . import cur
from . import src
from . import status as S


def _m7() -> list:
    """(69): известные ответы `m7.state` на синтетике: все пункты есть — «завершена…»; нет пункта / заморозки / проверки / исправления «совпало» — «проводится проверка: <пункт>»."""
    from . import m7
    tab = {n: [str(n), "п", "да", "с оговоркой: x", "да", "док"] for n in range(1, 8)}
    tab[6] = ["6", "п", "нет", "нет", "нет", "док"]  # таблица снята до перезаморозки — пункт 6 берётся из живой проверки
    live = {"ok": {"GJR_FREEZE_R3": True, "NN_FREEZE_R3": True}, "commit": {"GJR_FREEZE_R3": "a" * 40, "NN_FREEZE_R3": "b" * 40}}
    chk = "независимая проверка есть: воспроизведено"
    bad = []
    st = lambda m, t=tab, lv=live, ind=chk, nn=True: m7.state(m, t, lv, ind, nn)
    if st("LSTM")[0] != m7.DONE or st("GJR-GARCH")[0] != m7.DONE or "3 (проверка упрощения)" not in st("LSTM")[1]:
        bad.append("(69): семь пунктов выполнены, статус «завершена…» не получен или оговорка не названа")
    t2 = {**tab, 2: ["2", "п", "нет", "да", "да", "док"]}
    if st("GJR-GARCH", t2)[0] != "проводится проверка" or "пункт 2" not in st("GJR-GARCH", t2)[1] or st("LSTM", t2)[0] != m7.DONE:
        bad.append("(69): пункт «нет» у GJR не дал «проводится проверка: пункт 2» или задел LSTM")
    if "пункт 6" not in st("GRU", lv={**live, "ok": {"NN_FREEZE_R3": False}})[1] or "пункт 6" not in st("GRU", lv={**live, "commit": {}})[1]:
        bad.append("(69): красная проверка заморозки или нет коммита не дали «пункт 6»")
    if "пункт 5" not in st("LSTM", ind="не воспроизведено")[1] or "совпало" not in st("LSTM", nn=False)[1] or st("GJR-GARCH", nn=False)[0] != m7.DONE:
        bad.append("(69): нет «воспроизведено» (пункт 5) или «совпало» у NN не исправлено — не отловлено")
    return bad


def run() -> int:
    bad = []
    if abs(C.s_pct(0.48, 0.3742) - 22.0416) > 1e-3:  # блок п. 4.2: HAR-J h=1 — 22,1 %
        bad.append("S: 100·(0,48 − 0,3742)/0,48 ≠ 22,04")
    if C.s_pct(0.9, 0.9137) >= 0:
        bad.append("S: цель не достигнута — S должна быть отрицательной")
    cs = C.build()
    if [(c.model, c.h) for c in cs] != [(m, h) for h in src.HS for m in src.MODELS[:3]] + [("Гибрид", h) for h in src.HS]:
        bad.append("12 ячеек: порядок или число")
    if any("резерв" in c.status or c.rec_id.startswith("резерв") or not c.rec_id.startswith("T4C") for c in cs if c.model == "Гибрид"):
        bad.append("гибрид: канал не из блока hybrid манифеста FIX (R8 и позже) или строка помечена «резерв» (114)")
    cn = C.counters(cs)
    if cn["достигнуто"][0] != sum(c.achieved for c in cs):
        bad.append("счётчик 1 ≠ числу достигнутых ячеек")
    rs = S.rows(cs, src.ROOT)
    if len(rs) != 21 or S.undefined(rs):
        bad.append(f"статусы: строк {len(rs)} (нужно 21) или статус без определения {S.undefined(rs)}")
    if any(r["статус"] == "резерв" for r in rs if r["модель"] == "Гибрид"):
        bad.append("гибрид помечен «резерв»: у выпуска R8 резерва нет (114)")
    h5 = next(c for c in cs if c.model == "Гибрид" and c.h == 5)
    if not re.fullmatch(r"T4C\d+H5\.F", h5.rec_id):
        bad.append("гибрид h5: канал не T4C<цикл>H5.F блока hybrid манифеста FIX_h5.json (114)")
    if cn["основных подтверждено"][1] != 9 or cn["гипотез подтверждено"][1] != 9:
        bad.append("статистика не из STAT/FINAL: нужно 9 основных сравнений и 9 пар H1.1–H1.3 × h")
    bad += _m7()
    ids = {(c.model, c.h): c.rec_id for c in cs}
    ones = cur.read(src.ROOT)  # Р7-SVOD10: ожидаемые id читаются из манифестов действующего выпуска, не вписаны (после R10 роли меняются)
    if any(ids[k] != o.cur.sid for k, o in ones.items()) or any(c.rec_id != o.cur.sid for c in cs if c.model != "Гибрид" for o in [ones[(c.model, c.h)]]):
        bad.append("рекомендованная версия не по действующему FIX (толкование (68))")
    if any(c.best_label != ones[(c.model, c.h)].best.label or c.rec_label != ones[(c.model, c.h)].cur.label for c in cs if c.model != "Гибрид"):
        bad.append("Р7-SVOD10: «лучшая» ячейки — не точная версия манифеста или подпись версии не из манифеста")
    if {c.release for c in cs} != {src.release(src.ROOT)}:
        bad.append("Р7-SVOD10: номер выпуска ячеек не из манифеста")
    print("; ".join(bad) if bad else f"известный ответ ок: S, 12 ячеек, резерв гибрида не достижение, 21 статус с определением, счётчик 1 = {cn['достигнуто'][0]}")
    return 1 if bad else 0
