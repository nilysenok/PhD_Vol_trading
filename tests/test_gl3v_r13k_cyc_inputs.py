"""Р12-K13, класс № 178: проверка входов закрытого этапа CYC не сверяет живые дописываемые и перезаписываемые файлы целиком."""
from __future__ import annotations

from models_v2.gl3v.t4cyc import inputs
from models_v2.gl3v.t4cyc.src import P, Src

REESTR, VERIFY, OTCHET = P + "REESTR.csv", P + "VERIFY_STATUS_ITOG.csv", P + "OTCHET_R12.md"


def _legit_growth(src: Src) -> dict:
    """Законные изменения после записи CYC: реестры дописаны, отчёт перезаписан."""
    return {REESTR: src.text(REESTR) + "T9,C99,законная дозапись\n", VERIFY: src.text(VERIFY) + "X.Y,воспроизведено,00,t,z\n",
            OTCHET: src.text(OTCHET) + "\nновый раздел\n"}


def test_honest_green_on_real_files():
    bad, _ = inputs.check(Src())
    assert bad == []


def test_legit_append_and_rewrite_stay_green():
    bad, line = inputs.check(Src(overlay=_legit_growth(Src())))
    assert bad == [] and "ok" in line


def test_mutant_whole_file_check_is_red_on_legit_growth(monkeypatch):
    # мутант: сверка всего живого файла (прежнее поведение)
    monkeypatch.setattr(inputs, "PREFIX", {})
    monkeypatch.setattr(inputs, "ARCHIVED", [])
    bad, _ = inputs.check(Src(overlay=_legit_growth(Src())))
    assert len(bad) == 3
    # честная версия на тех же данных зелёная (monkeypatch снят в отдельном вызове ниже)


def test_substituted_row_inside_prefix_is_caught():
    src = Src()
    lines = src.text(REESTR).split("\n")
    lines[100] = lines[100] + "x"
    bad, _ = inputs.check(Src(overlay={REESTR: "\n".join(lines)}))
    assert any("REESTR.csv" in b for b in bad)
    lines = src.text(VERIFY).split("\n")
    lines[50] = lines[50] + "x"
    bad, _ = inputs.check(Src(overlay={VERIFY: "\n".join(lines)}))
    assert any("VERIFY_STATUS_ITOG.csv" in b for b in bad)


def test_truncated_registry_is_caught():
    src = Src()
    short = "\n".join(src.text(REESTR).split("\n")[:6000]) + "\n"
    bad, _ = inputs.check(Src(overlay={REESTR: short}))
    assert any("REESTR.csv" in b for b in bad)


def test_tampered_archive_and_missing_archive_are_caught():
    a = inputs.archive_path("OTCHET_R12.md")
    bad, _ = inputs.check(Src(overlay={a: Src().text(a) + "x"}))
    assert any("архива" in b for b in bad)
    bad, _ = inputs.check(_NoArchive())  # архив обязателен: без него отказ
    assert any("нет архивной копии" in b for b in bad)


class _NoArchive(Src):
    def exists(self, rel: str) -> bool:
        return False if rel == inputs.archive_path("OTCHET_R12.md") else super().exists(rel)
