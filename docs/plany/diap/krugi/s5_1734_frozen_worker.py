"""Fresh -I child: native frozen normalizer/generator only, never strategy/guard."""
import copy
import importlib.util
from importlib.metadata import version
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from s5_1734_frozen_contract import BASE_HASH,ENGINE_SHA,EXPECTED,sha
from s5_1734_frozen_prepare import validate_runtime,validate_packages,validate_selected


def neighbours(op,U,V):
    result = U.sosedi(op,V)
    if len(result)!=15:
        raise ValueError('Native generator must produce exactly15 neighbours')
    for field in ('s','do','joint'):
        for delta in (-10,10):
            new = copy.deepcopy(op)
            if field=='joint':
                new['vremya_vyhoda'] = U._vremya_sdvig(new['vremya_vyhoda'],delta)
            for part in new['portfel']:
                if 'vyhod_rost' in part:
                    keys = ('s','do') if field=='joint' else (field,)
                    for key in keys:
                        part['vyhod_rost'][key] = U._vremya_sdvig(part['vyhod_rost'][key],delta)
            new = V.normalizovat(new)
            result.append(dict(parametr=field,kuda=str(delta),opisanie=new,
                hash=V.hash_opisaniya(new)))
    if tuple(item['hash'] for item in result)!=EXPECTED:
        raise ValueError('21 preassigned neighbour hashes/order differ')
    for item in result:
        if item['opisanie']['razmer']!=.74 or len(item['opisanie']['portfel'])!=20:
            raise ValueError('Size/K changed')
    return result


def imported_sources(folder,allowed):
    result = {}
    for name,module in tuple(sys.modules.items()):
        if name!='c' and not name.startswith(('c_','luchshij_c')):
            continue
        file = Path(module.__file__).resolve()
        relative = file.relative_to(folder).as_posix()
        if relative not in allowed or sha(file)!=allowed[relative]['sha256']:
            raise ValueError(f'Foreign or changed local module: {name} {file}')
        result[name] = dict(path=str(file),sha256=sha(file))
    return result


def main():
    folder = Path(sys.argv[1]).absolute()
    selected = json.loads(Path(sys.argv[2]).read_text())
    snapshot = json.loads(Path(sys.argv[3]).read_text())
    packages = json.loads(Path(sys.argv[4]).read_text())
    if any(n=='c' or n.startswith(('c_','luchshij_c')) for n in sys.modules):
        raise RuntimeError('Worker must begin with empty local-module cache')
    validate_runtime(folder,snapshot)
    validate_selected(selected)
    external = validate_packages(packages)
    folder = folder.resolve()
    sys.path.append(str(external))
    for name,expected in packages['packages'].items():
        origin = str(Path(importlib.util.find_spec(name).origin).resolve())
        if origin!=expected['origin'] or version(name)!=expected['version']:
            raise ValueError(f'Numerical package import/version mismatch: {name}')
    sys.path.insert(0,str(folder))
    import c_dannye as D
    import c_variant as V
    import c_reestr as RE
    import luchshij_c_ustoj as U
    op = V.normalizovat(selected['opisanie'])
    if V.hash_opisaniya(op)!=BASE_HASH or D.sha_koda()!=ENGINE_SHA:
        raise ValueError('Native base/engine hash mismatch')
    ss = neighbours(op,U,V)
    if D.ROOT.resolve()!=folder.parents[1] or RE.ROOT.resolve()!=folder.parents[1]:
        raise ValueError('Native ROOT must derive naturally from frozen file path')
    output = dict(base=op,base_hash=BASE_HASH,neighbours=ss,engine_sha256=D.sha_koda(),
        imported_sources=imported_sources(folder,snapshot['files']),
        package_imports=packages,
        natural_roots=dict(D_ROOT=str(D.ROOT),RE_ROOT=str(RE.ROOT)),
        native_guard_invoked=False,market_calls=0)
    print(json.dumps(output,ensure_ascii=False,sort_keys=True))


if __name__=='__main__':
    main()
