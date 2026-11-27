"""M7-R: `spec.code_sha` не должен зависеть от новых модулей закрытия `*_close*.py` (класс № 178, Д5)."""
import shutil
from pathlib import Path

import pytest

from models_v2.gl3v.m7 import spec

M7 = Path(spec.__file__).parent


def _sha_in_copy(tmp_path, extra=None):
    """`code_sha` на копии каталога m7 (боевой не трогаем)."""
    d = tmp_path / "m7"
    shutil.copytree(M7, d, ignore=shutil.ignore_patterns("__pycache__"))
    for name, text in (extra or {}).items():
        (d / name).write_text(text)
    ns = {"__file__": str(d / "spec.py")}
    src = (d / "spec.py").read_text().replace("from __future__ import annotations", "")
    exec(compile(src, str(d / "spec.py"), "exec"), ns)  # noqa: S102 - копия нашего же файла
    return ns["code_sha"]()


@pytest.mark.xfail(strict=True, reason="воспроизведение № 178: code_sha хэширует все *.py каталога m7")
def test_new_close_module_does_not_change_code_sha(tmp_path):
    base = _sha_in_copy(tmp_path / "a")
    assert _sha_in_copy(tmp_path / "b", extra={"x_close.py": "A = 1\n"}) == base
