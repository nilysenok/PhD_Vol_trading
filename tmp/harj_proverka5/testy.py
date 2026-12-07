"""П5, G11: разбор тестов окон и приложения — пустые и тавтологические утверждения (по дереву разбора, без запуска).
Признаки: тест без единого assert / raises / вызова проверяющей функции; assert константы; assert выражения, равного самому себе; assert «голого» имени функции или модуля
(всегда истинно); isinstance(..., str) от строки версии. Запуск из корня копии: python3 tmp/harj_proverka5/testy.py"""
import ast
import glob

FILES = sorted(glob.glob("tests/test_gl3v_harj_okno2_*.py") + glob.glob("tests/test_gl3v_harj_pril_*.py"))
n_tests = n_assert = 0
found = []
for path in FILES:
    tree = ast.parse(open(path, encoding="utf-8").read())
    funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    helpers = {k for k, v in funcs.items() if not k.startswith("test_") and any(isinstance(x, (ast.Assert, ast.Raise)) for x in ast.walk(v))}
    imported = {a.asname or a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    for name, fn in funcs.items():
        asserts = [x for x in ast.walk(fn) if isinstance(x, ast.Assert)]
        if name.startswith("test_"):
            n_tests += 1
            calls = {c.func.id for c in ast.walk(fn) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)} | {c.func.attr for c in ast.walk(fn) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute)}
            raises = any(isinstance(x, ast.Raise) for x in ast.walk(fn)) or "raises" in calls
            if not asserts and not raises and not (calls & helpers):
                found.append(f"{path}:{fn.lineno}: {name}: в тесте нет ни assert, ни raises, ни вызова проверяющей функции")
        for a in asserts:
            n_assert += 1
            parts = a.test.values if isinstance(a.test, ast.BoolOp) and isinstance(a.test.op, ast.And) else [a.test]
            for p in parts:
                src = ast.unparse(p)
                if isinstance(p, ast.Constant):
                    found.append(f"{path}:{a.lineno}: {name}: assert константы «{src}»")
                elif isinstance(p, ast.Compare) and len(p.ops) == 1 and ast.dump(p.left) == ast.dump(p.comparators[0]):
                    found.append(f"{path}:{a.lineno}: {name}: сравнение выражения с самим собой «{src}»")
                elif isinstance(p, ast.Attribute) and isinstance(p.value, ast.Name) and p.value.id in imported and p.attr in ("based", "run", "check", "build"):
                    found.append(f"{path}:{a.lineno}: {name}: assert объекта-функции «{src}» — истинно всегда")
                elif isinstance(p, ast.Call) and ast.unparse(p.func) == "isinstance" and "__version__" in src:
                    found.append(f"{path}:{a.lineno}: {name}: «{src}» — истинно всегда")
print(f"файлов {len(FILES)}, тестов {n_tests}, утверждений assert {n_assert}")
print(f"пустых и тавтологических по разбору: {len(found)}")
for x in found:
    print("  ", x)
