"""Тестировщик C7 (лист T): общий инструмент мутантов + его самопроверка. Мутант — копия функции с подменённой строкой (`mutate`), живёт только внутри
`pytest.MonkeyPatch.context()` (класс № 43/52/110: после теста подмен нет). Файлы тестов импортируют модуль как `import test_gl3v_t4c7_t_mut as MU`."""
from __future__ import annotations

import inspect
import textwrap

import pytest

CAUGHT = (AssertionError, RuntimeError)   # AssertionError — проверка теста; RuntimeError — ворота кода (уровень, отказ)


def mutate(fn, *reps):
    """Копия `fn` с заменой (old, new) в тексте; имена модуля читаются «живыми». Нет `old` в тексте — ошибка (мутант устарел)."""
    src = textwrap.dedent(inspect.getsource(fn))
    for old, new in reps:
        assert old in src, f"в {fn.__name__} нет {old!r}: мутант устарел"
        src = src.replace(old, new, 1)
    live = fn.__globals__

    class Ns(dict):
        def __missing__(self, key):
            return live[key]

    ns = Ns()
    exec(src, ns)  # noqa: S102
    return ns[fn.__name__]


def caught(check, *patches):
    """`check()` обязан пройти на честном коде и упасть (AssertionError / RuntimeError) на мутанте. patch = (объект, имя, (старый, новый), ...) — подмена
    текста функции; patch = (объект, имя, callable) — подмена целиком. Подмены снимаются при выходе."""
    check()
    with pytest.MonkeyPatch.context() as mp:
        for obj, name, *reps in patches:
            if len(reps) == 1 and isinstance(reps[0], tuple) and reps[0][0] == "=":      # (obj, имя, ("=", значение)) — подмена константы
                mp.setattr(obj, name, reps[0][1])
                continue
            new = reps[0] if len(reps) == 1 and callable(reps[0]) else mutate(getattr(obj, name), *reps)
            mp.setattr(obj, name, new)
        try:
            check()
        except CAUGHT:
            return
    pytest.fail("мутант не пойман: проверка прошла на подложенной ошибке")


def must_raise(exc, fn):
    """Проверка «код отказывает»: нет исключения — AssertionError (тогда мутант, снявший отказ, пойман)."""
    try:
        fn()
    except exc:
        return
    except Exception as e:                                           # другое исключение — тоже не тот отказ, который обещан
        raise AssertionError(f"ожидалось {exc.__name__}, получено {type(e).__name__}: {e}") from e
    raise AssertionError(f"ожидалось {exc.__name__}, исключения нет")


_K = 1


def _f(x):
    return x + _K


def test_mutate_refuses_missing_text_and_keeps_live_globals():
    with pytest.raises(AssertionError, match="устарел"):
        mutate(_f, ("нет такого", "x"))
    assert mutate(_f, ("x + _K", "x - 1"))(5) == 4
    assert mutate(_f, ("x + _K", "x + _K + 0"))(5) == 6


def test_caught_fails_when_the_check_does_not_see_the_mutant():
    import math
    with pytest.raises(pytest.fail.Exception):
        caught(lambda: None, (math, "sqrt", lambda v: -1.0))          # проверка ничего не проверяет: «мутант не пойман»
    caught(lambda: _ok(math.sqrt(4.0)), (math, "sqrt", lambda v: -1.0))
    assert math.sqrt(4.0) == 2.0                                      # подмена снята


def _ok(v):
    assert v == 2.0
