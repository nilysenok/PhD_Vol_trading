"""W8-T, общие помощники тестировщика (тесты `tests/test_s18_wt_*.py`). Не тест.
Seeds тестировщика T: 67000…67099 (объявлены здесь и в начале каждого файла тестов; не 53000…56999, не из списков W6/W7).
  67001…67009 — модельные данные (`test_s18_wt_model.py`); 67011…67039 — поиск случая с двумя минимумами (там же);
  67201 — нулевой мир, 67301 — мир ранга 1, 67302 — мир ранга 1 для PIT (`test_s18_wt_walk*.py`); 67401… — допуск на tmp_path (`test_s18_wt_chk.py`).
Мутант = копия исходника `models_v2/s18/<мод>.py` с точечной заменой в tmp_path (`load_mutant`); дерево и ADMIT.* не правятся; реальный `--admit`/`--run` не вызываются."""
from __future__ import annotations

import importlib.util
import itertools

import pytest

from models_v2.s18 import wk_data as WKD

ROOT = WKD.ROOT
SRC = ROOT / "models_v2/s18"
CAUGHT = (AssertionError, SystemExit)
_N = itertools.count()


def load_mutant(mod: str, repl: list, tmp_path, attrs: dict | None = None):
    """Копия `models_v2/s18/<mod>.py` с заменами `repl = [(old, new), ...]` (каждое `old` обязано встречаться) -> модуль; `attrs` — подмена атрибутов после импорта."""
    src = (SRC / (mod + ".py")).read_text(encoding="utf-8")
    for old, new in repl:
        assert old in src, "мутация не применима (нет фрагмента): %r" % old[:60]
        src = src.replace(old, new)
    f = tmp_path / ("%s_mut%d.py" % (mod, next(_N)))
    f.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("%s_mut%d" % (mod, next(_N)), f)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.MUT_SRC = src
    for k, v in (attrs or {}).items():
        setattr(m, k, v)
    return m


def refuses(fn, *a, **k):
    """Ожидается отказ SystemExit; нет отказа или иное исключение — AssertionError (мутант ловится, а не «ошибка теста»)."""
    try:
        fn(*a, **k)
    except SystemExit:
        return
    except Exception as ex:
        raise AssertionError("ожидался отказ SystemExit, получено %r" % ex)
    raise AssertionError("отказа SystemExit нет")


def mp(fn, *a, **k):
    """Мутант обязан ловиться: проверка падает AssertionError / SystemExit; иное исключение — не засчёт (тест упадёт)."""
    with pytest.raises(CAUGHT) as ei:
        fn(*a, **k)
    print("ПОЙМАН %s: %s" % (type(ei.value).__name__, str(ei.value)[:110]))
