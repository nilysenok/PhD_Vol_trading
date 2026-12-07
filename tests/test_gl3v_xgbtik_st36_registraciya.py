"""К11-Л3: пакет круга 11 в общей регистрации (`st22_stages.EXTRA_PACKAGES`, `sravn_data.register_all`) — после открытия круга 11 стражи реестра не должны падать на ступенях T28*.
Известный ответ: после `register_all` все 64 ступени файла кандидатов круга 11 есть в `consts.STAGES`, горизонты (1, 5, 22); реестр круга 10 `st32_stages.ST32` прежний (страж `st32_kljuch`: 13 ступеней `_0`);
`restored()` возвращает реестры как были. Мутант: пакет не подключён — пойман (ступеней нет). Тест чистит имена T28* перед собой (утечки других тестов не прячут баг) и возвращает реестры как были."""
from __future__ import annotations

from models_v2.gl3v.xgbtik import consts, sravn_data, st22_stages as S22, st32_stages as S32, st36_kandidaty as K36


def stages() -> set:
    return {r["stupen"] for r in K36.candidates_k11()}


def clean() -> None:
    """Имена T28* убираются из реестров процесса (их оставляют другие тесты); `restored()` вернёт реестры как были."""
    from models_v2.gl3v.xgbtik import st29_stages as S29
    for s in stages():
        for reg in (consts.STAGES, S29.ST29, S32.ST32):
            reg.pop(s, None)


def test_register_all_knows_every_stage_of_k11_candidates_and_leaves_st32():
    st32, before = dict(S32.ST32), dict(consts.STAGES)
    with S22.restored():
        clean()
        sravn_data.register_all()
        assert stages() <= set(consts.STAGES) and len(stages()) == 64
        assert all(S22.hs_of(s) == (1, 5, 22) for s in stages())
        assert set(S32.ST32) == set(st32)  # T28* в реестр круга 10 не попадают
    assert dict(consts.STAGES) == before and dict(S32.ST32) == st32


def test_mutant_package_not_connected_is_caught(monkeypatch):
    monkeypatch.setattr(S22, "EXTRA_PACKAGES", tuple(p for p in S22.EXTRA_PACKAGES if p != "st35_stages"))
    with S22.restored():
        clean()
        S22.register_all()
        assert not (stages() & set(consts.STAGES))  # правильная регистрация даёт все 64 — первый тест упал бы
