"""Synthetic scorer839 manual metrics and guard/source ordering; no real Y."""
import ast
from pathlib import Path
from unittest.mock import patch
from models_v2.gl3v.gibrid import evaluate839 as scorer, input839


class StopGuard(Exception):
    pass


def main():
    scorer.self_test()
    assert len(scorer.REFS) == 14 and len(set(scorer.REFS)) == 14
    assert 'S' not in scorer.REFS and scorer.RULES == ('C', 'I', 'S', 'K')
    with patch.object(input839, 'guard', side_effect=StopGuard), patch.object(scorer, 'source') as source, patch.object(scorer.np, 'load') as reader:
        try:
            scorer.run(False)
        except StopGuard:
            pass
        else:
            raise AssertionError('unfrozen scorer must STOP')
        source.assert_not_called(); reader.assert_not_called()
    def metadata(path, *args, **kwargs):
        if str(path).endswith('early_837/manifest.json'):
            return '{"native_source":{}}'
        if str(path).endswith('review_837/validation.json'):
            return '{"artifacts":[]}'
        raise AssertionError('existing CSV guard must precede further metadata reads')
    with patch.object(input839, 'guard'), patch.object(input839, 'frozen'), patch.object(Path, 'read_text', metadata), patch.object(Path, 'glob', return_value=[Path('old.csv')]), patch.object(scorer, 'source') as source, patch.object(scorer.np, 'load') as reader:
        try:
            scorer.run(False)
        except AssertionError as error:
            assert 'existing quality CSV' in str(error)
        else:
            raise AssertionError('old quality files must STOP')
        source.assert_not_called(); reader.assert_not_called()
    source_text = Path('models_v2/gl3v/gibrid/evaluate839.py').read_text()
    run = next(n for n in ast.parse(source_text).body if isinstance(n, ast.FunctionDef) and n.name == 'run')
    calls = [n for n in ast.walk(run) if isinstance(n, ast.Call)]
    frame_line = min(n.lineno for n in calls if isinstance(n.func, ast.Name) and n.func.id == 'source')
    for token in ("old838_hashes[artifact['file']]", "source835['native_source']", "old837_hashes[artifact['file']]", 'frozen(canonical)'):
        assert source_text[:source_text.index('    frames = {tag: source')].count(token) > 0
    assert all(n.lineno > frame_line for n in calls if isinstance(n.func, ast.Attribute) and n.func.attr == 'load')
    assert "len(frames['ledger']) == 864" in source_text
    print('PASS: scorer839 all16 names/14refs/864ledger/unfrozen+oldCSV STOP/canonical+alloldhash-before-source')


if __name__ == '__main__':
    main()
