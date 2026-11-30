"""Р7-CHK11 (№ 222, № 182 б): генераторы закрытых full-отчётов C9–C11 не читают живой FIX напрямую, не берут номер выпуска из него и не сверяют статистику со своей же таблицей.

Единственное место доступа к манифестам — `repfix9` (выпуск из шапки отчёта, архив). Сканер ловит прежние обороты (мутанты ниже — строки старого кода)."""
from __future__ import annotations

import re

import pytest

from models_v2.gl3v.common.data import ROOT

FILES = ("t4c9/repf9.py", "t4c10/repf10.py", "t4c11a/repf11a.py", "t4c11v/repf11.py")
FORBIDDEN = {
    "живой манифест по имени": re.compile(r"FIX_h\{?\w*\}?\.json"),
    "каталог живого FIX": re.compile(r"\bS\.FIX\b|RF\.S\.FIX|otchety/gl3v/FIX"),
    "номер выпуска из манифеста": re.compile(r"\[['\"]release['\"]\]"),
    "sha живых манифестов в сверке": re.compile(r"(?<!def )\bfix_sha\("),
    "чтение собственной таблицы отчёта": re.compile(r"read_csv\("),
    "сверка со своим файлом таблицы": re.compile(r"_FULL_STATS\.csv\"\)? ?(?:and|\.exists)|csv_p\b"),
}


def violations(src: str) -> list:
    code = "\n".join(re.sub(r'"""[\s\S]*?"""', "", src).splitlines())                   # докстринг пересказывает прежнюю логику словами
    return [k for k, rx in FORBIDDEN.items() if rx.search(code)]


@pytest.mark.parametrize("rel", FILES)
def test_closed_full_generators_do_not_read_live_fix_or_own_table(rel):
    src = (ROOT / "models_v2/gl3v" / rel).read_text(encoding="utf-8")
    assert violations(src) == []


@pytest.mark.parametrize("old", [
    "    return f\"R{json.loads((RF.S.FIX / 'FIX_h22.json').read_text(encoding='utf-8'))['release']}\"",       # номер выпуска из живого FIX (repf11, № 222)
    "    rel = f\"R{json.loads((reestr.ROOT / 'docs/otchety/gl3v/FIX/FIX_h1.json').read_text())['release']}\"",
    "    fsha = fix_sha()\n    sts = stat_table(stat_rows())",
    "        sts = pd.read_csv(io.StringIO(csv_p.read_text(encoding=\"utf-8\")))",
    "    return hashlib.sha256(\"\".join(f\"{h}:{C2.sha_file(S.FIX / f'FIX_h{h}.json')}\" for h in LD.HS).encode()).hexdigest()[:16]",
])
def test_mutation_old_live_fix_idioms_are_flagged(old):
    assert violations(old) != []
