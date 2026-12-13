"""Р4-PRES: решения владельца в формулировках — H1 по статусу таблицы, не по достижению цели (66); гибрид подписан каналом выпуска FIX R8 (блок `hybrid`, (114)), резерва по (47) у R8 нет.
Р7-T8b: ожидания переведены с «резерв = модель» (выпуск R7) на подпись канала `T4C8H<h>.F` (код `pres.claims`, `pres.slide.chan` после Р7-W8)."""
from __future__ import annotations

import re

import pytest

import gl3v_fixt8_lib as L8

from models_v2.gl3v.pres import build, claims, s_oth, s_res, s_text, slide
from models_v2.gl3v.pres.src import FINAL, BuildError, Src

H_CHAN = {h: L8.hybrid(h)["id"] for h in (1, 5, 22)}  # подпись канала — из блока `hybrid` действующего манифеста (R8: T4C8H<h>.F; R9: h1 T4C8H1.F, h5 T4C9H5.F, h22 T4C9H22.F); не константа (класс № 224 (г))


def TPL(h: int) -> str:
    """Шаблон подписи в сообщении правила (`pres.claims`): `T4C<цикл>H<h>.F` — цикл зависит от выпуска, поэтому сообщение называет шаблон."""
    return f"T4C<цикл>H{h}.F"


@pytest.fixture(scope="module")
def rendered():
    return build.render_all(Src())


def test_real_slides_pass_rules(rendered):
    for name, text in rendered.items():
        assert claims.check_text(text) == [], name


@pytest.mark.parametrize("h", [5, 22])
def test_mutant_channel_label_removed_is_caught(rendered, h):
    """Мутант: подпись канала снята с упоминания гибрида на h5 / h22 (слайд 13) — правило подписи (114) ловит именно этот горизонт."""
    t = rendered["SLAJD_13.md"]
    assert H_CHAN[h] in t and claims.check_text(t) == []
    bad = claims.check_text(t.replace(H_CHAN[h], "канал"))
    assert bad and any(TPL(h) in p for p in bad)


def test_mutant_label_dropped_in_table_row_is_caught(rendered):
    """Строка таблицы слайда 25: у каждого горизонта в примечании — «h<h>: <канал блока>». Мутант: подпись заменена на «гибрид» — нарушение (114); резерва в строке нет."""
    t = rendered["SLAJD_25.md"]
    for h, ch in H_CHAN.items():
        assert f"h{h}: {ch}" in t, h
    assert "резерв" not in t.split("## Новые числа")[1].split("## Предлагаемая формулировка")[0]  # у R8 резервных подписей в таблице нет
    assert claims.check_text(t) == []
    for h, ch in H_CHAN.items():
        if h == 1:
            continue  # правило подписи (LATE_H) действует на h5 и h22; у h1 подпись — по таблице слайда
        mut = re.sub(rf"h{h}: {re.escape(ch)}: [^;|]+", f"h{h}: гибрид", t)
        assert mut != t and any(TPL(h) in p for p in claims.check_text(mut)), h


def strip_status(t: str) -> str:
    """Мутант «H1 подана как подтверждённая»: все формы отрицания и оговорки статуса сняты (иначе строка с другим «не подтверждена» маскирует снятое)."""
    t = t.replace("не подтверждена", "подтверждена").replace("не подтверждён", "подтверждён").replace("недостаточно данных", "подтверждена")
    return re.sub(r"подтверждена( по принятому критерию| частично)?(; окончательное подтверждение — отложенная проверка Ж7)?", "подтверждена", t)


@pytest.mark.parametrize("name", ["SLAJD_4.md", "SLAJD_7.md", "SLAJD_13.md", "SLAJD_16.md"])
def test_mutant_h1_confirmed_is_caught(rendered, name):
    t = rendered[name]
    assert "H1" in t and claims.check_text(t) == []
    assert any("H1" in p for p in claims.check_text(strip_status(t)))


def test_mutant_hybrid_h22_reached_goal_is_caught(rendered):
    ch = H_CHAN[22]
    t = rendered["SLAJD_16.md"] + f"\n- Гибрид h22 ({ch}: M22) достиг цели 0,700.\n"
    assert any("достижение" in p for p in claims.check_text(t))
    assert claims.check_text(rendered["SLAJD_16.md"] + f"\n- Гибрид h22 ({ch}: M22) не достиг цели 0,700.\n") == []
    assert any(TPL(22) in p for p in claims.check_text(rendered["SLAJD_16.md"] + "\n- Гибрид h22 не достиг цели.\n"))  # без подписи канала — нарушение (114)


def test_mutant_project_declared_complete_is_caught(rendered):
    assert claims.check_text(rendered["SLAJD_16.md"] + "\n- Проект завершён.\n")


def test_mutant_h2_confirmed_is_caught(rendered):
    assert claims.check_text(rendered["SLAJD_16.md"] + "\n- H3 подтверждена.\n")


@pytest.mark.parametrize("h", [1, 5, 22])
def test_source_without_channel_signature_makes_build_refuse(h):
    """Источник слайдов (FINAL_ZH5.csv) без подписи канала «T4C8H<h>.F: <ступень> = …» в столбце hybrid — отказ сборки: гибрид нельзя подписывать без канала (114)."""
    live = Src().text(FINAL)
    assert f"{H_CHAN[h]}: " in live
    with pytest.raises(BuildError, match="подписи канала"):
        build.render_all(Src(overlay={FINAL: live.replace(f"{H_CHAN[h]}: ", "канал: ")}))


def test_source_without_status_caveat_makes_build_refuse():
    live = Src().text(FINAL)
    assert "; ключи FIX; " in live
    with pytest.raises(BuildError, match="оговорки статуса канала"):
        build.render_all(Src(overlay={FINAL: live.replace("; ключи FIX; ", "; ключи; ")}))


def test_generator_that_drops_channel_from_hybrid_is_refused(monkeypatch):
    """Мутант генератора: подпись гибрида выводится без канала — сборка отказывает (правило подписи в `claims.check_text` на каждом слайде)."""
    monkeypatch.setattr(slide, "hyb", lambda src, h, name="Гибрид": f"{name} h{h}")
    for mod in (s_text, s_res, s_oth):
        if hasattr(mod, "hyb"):
            monkeypatch.setattr(mod, "hyb", slide.hyb)
    with pytest.raises(BuildError, match="T4C<цикл>H"):
        build.render_all(Src())


def test_channel_labels_are_in_slides_with_hybrid_numbers(rendered):
    for name in ("SLAJD_7.md", "SLAJD_13.md", "SLAJD_25.md"):
        for ch in H_CHAN.values():
            assert ch in rendered[name], (name, ch)
        assert "резерв = " not in rendered[name], name
