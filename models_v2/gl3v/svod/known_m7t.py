"""Самопроверка статуса заморозки GJR/LSTM/GRU (Р3-L-SV): известные ответы и мутанты. Синтетика, файлов проекта не читает."""

from __future__ import annotations

import tempfile
from pathlib import Path

from . import m7t

C = "0123456789abcdef0123456789abcdef01234567"
TEXT = "# T\n\n## Покрытие\n1. не дефект\n\n## Дефекты\n1. `a.b`: первое. Влияние: x.\n2. `c.d`: второе. Влияние: y.\n\nКрасных нет.\n"


def _src(commit=C, ok=True):
    return {"defects": ["a", "b"], "freeze": {"GJR_FREEZE_R3": commit, "NN_FREEZE_R3": commit}, "ok": {"GJR_FREEZE_R3": ok, "NN_FREEZE_R3": ok}}


def check(bad: list) -> None:
    if m7t.defects(TEXT) != ["`a.b`: первое.", "`c.d`: второе."]:
        bad.append(f"m7t: список дефектов разобран неверно: {m7t.defects(TEXT)}")
    v = "воспроизведено с замечаниями — обучение сетей не повторялось (Р2-V)"
    want = f"зафиксирован (GJR_FREEZE_R3, коммит {C[:8]})"
    if m7t.shown("GJR-GARCH", v, _src()) != want or not m7t.shown("GRU", v, _src()).startswith("зафиксирован (NN_FREEZE_R3"):
        bad.append("m7t: все три условия выполнены, а статус «зафиксирован» не выдан")
    for name, got in (("зафиксирован без манифеста", m7t.shown("GJR-GARCH", v, _src(commit=None))),
                      ("зафиксирован при красном --check", m7t.shown("GJR-GARCH", v, _src(ok=False))),
                      ("зафиксирован без независимой проверки", m7t.shown("GJR-GARCH", "ждёт проверки", _src())),
                      ("зафиксирован при «не воспроизведено»", m7t.shown("LSTM", "независимая проверка: ждёт", _src())),
                      ("зафиксирован у чужой модели", m7t.shown("HAR-J", v, _src()))):
        if got:
            bad.append(f"m7t: мутант «{name}» пропущен: {got}")
    if m7t.note({"defects": None}) != m7t.NO_TESTS or "(2) b" not in m7t.note(_src()):
        bad.append("m7t: дописка о тестах не-автора не из TEST_M7T.md")
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        src, files = m7t.read(root, lambda *_: True)
        if src["defects"] is not None or files or any(src["ok"].values()) or any(src["freeze"].values()):
            bad.append("m7t: без файлов тесты и манифест не должны считаться найденными")
