"""Р3-K-TST: статус «зафиксирован (FIX_h<h>, коммит …)» стоит только при манифесте FIX_h<h>.json с этой моделью и зелёном `fix_h --check h`;
«таргет достигнут» — только при «воспроизведено» в проверке и «≤ цели». Мутанты — копии таблицы и каталога манифестов в scratchpad листа."""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models_v2.gl3v.svod import build, render  # noqa: E402

MUT = Path("/private/tmp/claude-501/-Users-nilysenok-Desktop--------PhD-Vol-trading/aa75d452-4e9a-4846-ad9b-a2a1e29f0b98/scratchpad/gl3v/R3M7T2")
FIX = ROOT / "docs/otchety/gl3v/FIX"
REAL_MODELS = ("HAR-J", "XGBoost", "LightGBM")
_CHECK: dict = {}


M7 = ROOT / "docs/otchety/gl3v/M7"
M7_MODELS = {"GJR-GARCH": ("GJR_FREEZE_R3", "gjr_close"), "LSTM": ("NN_FREEZE_R3", "nn_close"), "GRU": ("NN_FREEZE_R3", "nn_close")}
_M7: dict = {}


def m7_check_green(mod: str) -> bool:
    if mod not in _M7:
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", f"models_v2.gl3v.m7z.{mod}", "--check"], cwd=ROOT, capture_output=True, text=True)
        _M7[mod] = r.returncode == 0
    return _M7[mod]


def fix_check_green(h: int) -> bool:
    if h not in _CHECK:
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "models_v2.gl3v.common.fix_h", "--check", str(h)], cwd=ROOT, capture_output=True, text=True)
        _CHECK[h] = r.returncode == 0
    return _CHECK[h]


def rows_of(text: str) -> list:
    return [r for r in text.split("\n") if r.startswith("| ") and "| h=" in r]


def m7_problems(model: str, h: int, st: str, m7_dir: Path, m7_check) -> list:
    """Статус «зафиксирован (GJR_FREEZE_R3 | NN_FREEZE_R3, коммит …)»: манифест модели, коммит, зелёный `<gjr|nn>_close --check`."""
    m7 = re.search(r"\((GJR_FREEZE_R3|NN_FREEZE_R3), коммит ([0-9a-f]{8})\)", st)
    name, mod = M7_MODELS.get(model, (None, None))
    if m7.group(1) != name:
        return [f"{model} h={h}: манифест {m7.group(1)} не относится к модели"]
    p = m7_dir / f"{name}.json"
    if not p.is_file():
        return [f"{model} h={h}: «зафиксирован» без манифеста {name}.json"]
    if json.loads(p.read_text(encoding="utf-8"))["commit"][:8] != m7.group(2):
        return [f"{model} h={h}: коммит статуса не совпал с манифестом {name}"]
    return [] if m7_check(mod) else [f"{model} h={h}: {mod} --check красный"]


def problems(text: str, fix_dir: Path, check=fix_check_green, m7_dir: Path = M7, m7_check=m7_check_green) -> list:
    chk_i = render.HEAD_GENERAL.index("Статус проверки")
    cal_i = next(i for i, c in enumerate(render.HEAD_GENERAL) if c.startswith("С калибровкой"))
    out = []
    for r in rows_of(text):
        cells = r.strip().strip("|").split(" | ")
        model, h, st = cells[0].strip(), int(cells[1].strip().removeprefix("h=")), cells[-1].strip()
        if st.startswith("зафиксирован (GJR_FREEZE_R3") or st.startswith("зафиксирован (NN_FREEZE_R3"):
            out += m7_problems(model, h, st, m7_dir, m7_check)
        elif st.startswith("зафиксирован"):
            m = re.search(r"\(FIX_h(\d+), коммит ([0-9a-f]{8})\)", st)
            p = fix_dir / f"FIX_h{h}.json"
            man = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
            if not m or int(m.group(1)) != h:
                out.append(f"{model} h={h}: в статусе нет ссылки на FIX_h{h}")
            elif man is None:
                out.append(f"{model} h={h}: «зафиксирован» без манифеста FIX_h{h}.json")
            elif model not in {v["model"] for v in man["versions"]} or man["commit"][:8] != m.group(2):
                out.append(f"{model} h={h}: манифест не содержит модель или коммит не совпал")
            elif not check(h):
                out.append(f"{model} h={h}: fix_h --check {h} красный")
        if "таргет достигнут" in st:
            if "воспроизведено" not in cells[chk_i] or "ждёт" in cells[chk_i]:
                out.append(f"{model} h={h}: «таргет достигнут» без независимой проверки")
            if not cells[cal_i].endswith("≤ цели"):
                out.append(f"{model} h={h}: «таргет достигнут», но «С калибровкой» не ≤ цели")
    return out


def _mut_dir(tag: str) -> Path:
    d = MUT / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


def test_real_fixed_statuses_have_manifest_and_green_check():
    text, probs, _ = build.collect()
    assert probs == [] and text is not None
    assert problems(text, FIX) == []
    assert any("| зафиксирован" in r for r in rows_of(text))
    assert {v["model"] for h in (1, 5, 22) for v in json.loads((FIX / f"FIX_h{h}.json").read_text(encoding="utf-8"))["versions"]} >= set(REAL_MODELS)


def test_mutant_fixed_without_manifest_is_caught():
    text, _, _ = build.collect()
    d = _mut_dir("bez_manifesta")
    (d / "FIX_h22.json").unlink(missing_ok=True)  # остаток прошлого прогона
    for h in (1, 5):  # копия каталога манифестов без FIX_h22.json
        (d / f"FIX_h{h}.json").write_text((FIX / f"FIX_h{h}.json").read_text(encoding="utf-8"), encoding="utf-8")
    (d / "table.md").write_text(text, encoding="utf-8")
    assert any("без манифеста FIX_h22.json" in p for p in problems(text, d, check=lambda h: True))
    # манифест есть, но без модели в версиях
    man = json.loads((FIX / "FIX_h22.json").read_text(encoding="utf-8"))
    man["versions"] = [v for v in man["versions"] if v["model"] != "LightGBM"]
    (d / "FIX_h22.json").write_text(json.dumps(man), encoding="utf-8")
    assert any("LightGBM h=22" in p and "не содержит модель" in p for p in problems(text, d, check=lambda h: True))
    # красный --check
    assert any("красный" in p for p in problems(text, FIX, check=lambda h: False))


def test_mutant_m7_fixed_without_manifest_is_caught():
    text, _, _ = build.collect()
    d = _mut_dir("m7_bez_manifesta")
    (d / "NN_FREEZE_R3.json").unlink(missing_ok=True)  # остаток прошлого прогона
    (d / "GJR_FREEZE_R3.json").write_text((M7 / "GJR_FREEZE_R3.json").read_text(encoding="utf-8"), encoding="utf-8")
    ok = lambda mod: True  # noqa: E731
    ps = problems(text, FIX, check=lambda h: True, m7_dir=d, m7_check=ok)
    assert any("LSTM" in p and "без манифеста NN_FREEZE_R3.json" in p for p in ps) and not any("GJR-GARCH" in p for p in ps)
    man = json.loads((M7 / "GJR_FREEZE_R3.json").read_text(encoding="utf-8"))
    man["commit"] = "0" * 40                           # коммит манифеста не тот
    (d / "GJR_FREEZE_R3.json").write_text(json.dumps(man), encoding="utf-8")
    assert any("GJR-GARCH" in p and "коммит" in p for p in problems(text, FIX, check=lambda h: True, m7_dir=d, m7_check=ok))
    assert any("красный" in p and "nn_close" in p for p in problems(text, FIX, check=lambda h: True, m7_check=lambda mod: False))


def test_mutant_target_reached_without_verification_is_caught():
    text, _, _ = build.collect()
    rows = rows_of(text)
    row = next(r for r in rows if r.startswith("| HAR-J | h=5 |"))
    bad = row.replace("воспроизведено", "ждёт проверки")
    assert bad != row
    mut = text.replace(row, bad)
    (_mut_dir("target_bez_proverki") / "table.md").write_text(mut, encoding="utf-8")
    assert any("HAR-J h=5" in p and "без независимой проверки" in p for p in problems(mut, FIX, check=lambda h: True))
    # «таргет достигнут» при «С калибровкой > цели»: строка выбирается из действующей таблицы (в R9 HAR-J h22 цель достигнута, J1b 0,892 ≤ 0,900; в R8 была > цели) — не зашита под выпуск
    status = re.compile(r"зафиксирован \((FIX_h\d+, коммит [0-9a-f]+)\) \|$")
    not_reached = [r for r in rows if "> цели" in r.split("|")[8] and status.search(r.rstrip())]
    assert not_reached, "в таблице нет строки «> цели» со статусом «зафиксирован» — мутанту не на чем строиться"
    r0 = not_reached[0]
    assert any("не ≤ цели" in p for p in problems(text.replace(r0, status.sub(r"зафиксирован, таргет достигнут (\1) |", r0.rstrip())), FIX, check=lambda h: True))
