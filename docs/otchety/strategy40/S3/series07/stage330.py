"""Internal market-information tests only. No external calendar or volume loader."""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import json
import sys
import stage327b as prior
from stage327b import a,flow3,screen7,old
import flow7
import review7
import retry327

VOLUME=(335,341,346)
RESERVED={n:30 if 338<=n<=343 else 27 for n in range(330,350)}
base_verify=review7.verify


def family(n):
    if n<330:
        return old.family(n)
    assert n in RESERVED
    return 'internal'


def method(n,attempt):
    if n<330:
        return prior.method(n,attempt)
    scope=family(n)
    labels=[k+'_'+v for k in 'ABC' for v in ('close','next','entry','exit','both',
              'main_double_fee','both_double_fee')]+list('DEFGIJ')
    if 338<=n<=343:
        labels+=['mix_'+v for v in ('DG','EI','FJ')]
    assert len(labels)==len(set(labels))==RESERVED[n]
    return dict(number=n,attempt=attempt,family=scope,role='S3_development',spec={},
            previews=labels,ordinary=list('ABC'))


def freeze(n):
    assert n in RESERVED and n not in VOLUME
    pins=flow7.freeze(n)
    # Revalidate the two reserved pre-screen failures with their completed attempts.
    assert a.count(329)==858
    return retry327.pin(n,old.retry324.pin(n,pins))


def forbidden(*args,**kwargs):
    raise AssertionError('external input disabled')


class Internal(a.Permit):
    def use(self,operation):
        assert a.CURRENT is self and self.started is False
        assert self.n in RESERVED and self.n not in VOLUME
        self.started=True
        try:
            self.gate({})
            assert self.entry['external']['family']=='internal'
            return operation(forbidden)
        finally:
            self.started=False


def before(n,folder,view,dates,d,base):
    guard=a.CURRENT
    assert isinstance(guard,Internal) and guard.started is True
    assert guard.n==n and guard.folder==folder and view is forbidden
    assert n not in VOLUME and n in RESERVED
    assert dates[-1]==a.clock.LAST and 'balances' not in d and 'hour_v' not in d
    return dict(evidence=dict(family='internal',coverage='цены и история состояний'),
                features={})


def verify(first,data,folder,table):
    assert first['external']['spec']=={} and first['external']['family']=='internal'
    assert set(data['evidence'])=={'family','coverage'}
    return base_verify(first,data,folder,table).replace('События внешнего ряда по доступным утрам.',
                                                     'Внутренние признаки.')


@contextmanager
def context():
    with ExitStack() as stack:
        for obj,key,operation in ((a,'family',family),(a,'method',method),
                      (flow3,'previous',flow7.previous),(flow3,'describe',flow7.describe),
                      (flow3,'freeze',freeze),(flow3,'limits',flow7.limits),
                      (a,'Permit',Internal),(a.clock,'load',forbidden),
                      (screen7,'before',before),(review7,'verify',verify)):
            stack.enter_context(patch.object(obj,key,operation))
        yield


def main():
    job=sys.argv.pop(1)
    n,attempt=int(sys.argv[1]),sys.argv[2]
    assert __debug__ and n in RESERVED and n not in VOLUME and attempt=='01'
    with context():
        if job=='admit':
            with a.record(n,attempt).open('x') as out:
                print(json.dumps(method(n,attempt),indent=2),file=out)
        elif job=='freeze':
            print(len(freeze(n)))
        elif job=='flow':
            old.s.main(n,attempt,old.driver7.setup)
        else:
            assert job=='audit'
            import audit7
            assess=audit7.assess
            def wrapped(*args):
                states,files=assess(*args)
                key=f'VERIFY{n}.md'
                files[key]=files[key].replace('python3 -B audit7.py ','python3 -B stage330.py audit ')
                return states,files
            with patch.object(audit7,'assess',wrapped):
                audit7.main(n,attempt)


if __name__=='__main__':
    main()
