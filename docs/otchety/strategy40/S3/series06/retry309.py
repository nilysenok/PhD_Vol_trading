"""Preserve STOP and include the signed rights of the actual main scenario."""
import sys
import review309 as audit

previous = audit.sources
first = audit.LOG
audit.LOG = first.with_name('logHISTORY309_02.jsonl')


def files():
    data = previous()
    assert audit.json.loads(first.read_text().splitlines()[-1])['event']=='STOP'
    new = ['retry309.py','RETRY309.md',first.name]
    for args in (['ls-files','--error-unmatch'],['diff','--exit-code','HEAD']):
        audit.subprocess.run(['git',*args,'--',*new],cwd=audit.HERE,check=True,stdout=audit.subprocess.DEVNULL)
    data.update({name:audit.digest(audit.HERE/name) for name in new})
    return data


def produce():
    from unittest.mock import patch
    import diagnostics309 as d
    signed=d.load
    def load(n,fields):
        return signed(n,fields=fields+['main_rights'])
    with patch.object(d,'load',load):
        return run()


if __name__=='__main__':
    run=audit.produce
    audit.produce=produce
    audit.sources=files
    audit.main(sys.argv[1:])
