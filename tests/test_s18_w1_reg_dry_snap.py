"""№ 203 (`mutations.md`): сухой прогон регистрации `w1_reg_dry._snap` хэшировал все элементы каталога документов команды без фильтра `is_file()` — подкаталог (у AG: `FIX/`, `FIX_INTERRUPTED_0116/`, `ADMIT_RO_1250/`)
давал `IsADirectoryError`; боевой `w1_reg` фильтрует `is_file()` (найдено координатором 18.11 на `--dry-run AG`).
Тест падает без правки: мутант с прежним выражением (`{p.name: _sha(p) for p in docs.iterdir()}`) ловится на каталоге документов с подкаталогом; честный `_snap` — не падает, видит изменение файла в подкаталоге.
Волна — глобальное состояние: фикстура возвращает W1 (№ 43/52). Боевые CHECKPOINT / ALL_TRIALS только читаются (копии в tmp)."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from models_v2.s18 import w1_reg_dry as D

ROOT = Path(__file__).resolve().parents[1]
RG = D.RG
OLD_EXPR = '"docs": {p.name: RG._sha(p) for p in sorted(kw["docs"].iterdir())}}'


@pytest.fixture(autouse=True)
def _wave_isolation():
    assert RG.WAVE[0] == "W1", "волна протекла из предыдущего теста (№ 43/52)"
    yield
    RG.use_wave("W1")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _docs(tmp: Path, team: str = "GT") -> Path:
    """Каталог документов команды: CARD.md, REG.json (одна строка main) и подкаталоги с файлами, как у AG (FIX/, ADMIT_RO_…)."""
    d = tmp / "src"
    (d / "FIX").mkdir(parents=True)
    (d / "ADMIT_RO_1250" / "deep").mkdir(parents=True)
    (d / "CARD.md").write_text("карточка\n", encoding="utf-8")
    (d / "FIX" / "ADMIT.json").write_text("{}", encoding="utf-8")
    (d / "ADMIT_RO_1250" / "deep" / "x.txt").write_text("x", encoding="utf-8")
    row = dict(id="W13-%s1" % team, name="имя", formula="ф", params="п", status="зарегистрирована", role="main")
    (d / "REG.json").write_text(json.dumps(dict(team=team, card_sha256=_sha(d / "CARD.md"), rows=[row]), ensure_ascii=False), encoding="utf-8")
    return d


def _kw(docs: Path, tmp: Path) -> dict:
    (tmp / "out").mkdir()
    return dict(trials=tmp / "T.csv", ckpt=tmp / "C.json", docs=docs, out=tmp / "out")


def _mutant(tmp: Path):
    src = (ROOT / "models_v2/s18/w1_reg_dry.py").read_text(encoding="utf-8")
    assert "is_file()" in src and OLD_EXPR not in src      # правка на месте (иначе тест слеп)
    new = [ln for ln in src.splitlines() if ln.lstrip().startswith('return {k: RG._sha(kw[k]) for k in ("trials", "ckpt")}')]
    assert len(new) == 1
    mut = src.replace(new[0], '    return {k: RG._sha(kw[k]) for k in ("trials", "ckpt")} | {"out": RG._outs(kw["out"]), ' + OLD_EXPR)
    p = tmp / "w1_reg_dry_mut.py"
    p.write_text(mut, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("w1_reg_dry_mut", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_snap_handles_subdirectories_and_sees_changes_inside_them(tmp_path):
    kw = _kw(_docs(tmp_path), tmp_path)
    (tmp_path / "T.csv").write_text("x", encoding="utf-8")
    (tmp_path / "C.json").write_text("{}", encoding="utf-8")
    s = D._snap(kw)
    assert set(s["docs"]) == {"CARD.md", "REG.json", "FIX/ADMIT.json", "ADMIT_RO_1250/deep/x.txt"}      # файлы по относительному пути, каталогов нет
    (kw["docs"] / "FIX" / "ADMIT.json").write_text("{ }", encoding="utf-8")
    assert D._snap(kw) != s      # изменение файла в подкаталоге — отказ после записи (№ 174) не пропустит


def test_mutant_without_is_file_fails_on_subdirectory(tmp_path):
    """Тест обязан падать без правки: прежнее выражение даёт IsADirectoryError на каталоге документов с подкаталогом."""
    kw = _kw(_docs(tmp_path), tmp_path)
    (tmp_path / "T.csv").write_text("x", encoding="utf-8")
    (tmp_path / "C.json").write_text("{}", encoding="utf-8")
    mut = _mutant(tmp_path)
    with pytest.raises(IsADirectoryError):
        mut._snap(kw)


def test_full_dry_run_on_w13_copy_with_subdirectories_passes_and_battle_files_untouched(tmp_path):
    """Весь сухой прогон (10 отказов до записи, регистрация, check, подмены) на копии с подкаталогами документов; боевые CHECKPOINT / ALL_TRIALS не меняются; REG.json — свой, в tmp (боевого может не быть)."""
    before = (_sha(RG.CKPT), _sha(RG.TRIALS))
    RG.use_wave("W13")
    src = _docs(tmp_path)
    bad = D.refusals(tmp_path, "GT", src) + D.success(tmp_path, "GT", src)
    assert bad == []
    assert (_sha(RG.CKPT), _sha(RG.TRIALS)) == before
