"""Bind both earlier stops and use tested index pairs from the long table."""
import sys
import retry309 as previous
import review309 as audit

second=audit.LOG
audit.LOG=second.with_name('logHISTORY309_03.jsonl')


def files():
    data=previous.files()
    assert audit.json.loads(second.read_text().splitlines()[-1])['event']=='STOP'
    new=['resume309.py','nearest309.py','test_s3_nearest309.py','RESUME309.md',second.name]
    for args in (['ls-files','--error-unmatch'],['diff','--exit-code','HEAD']):
        audit.subprocess.run(['git',*args,'--',*new],cwd=audit.HERE,check=True,stdout=audit.subprocess.DEVNULL)
    data.update({name:audit.digest(audit.HERE/name) for name in new})
    return data


def produce():
    from unittest.mock import patch
    import over309,nearest309
    with patch.object(over309,'run_graph',nearest309.run_graph):
        return previous.produce()


if __name__=='__main__':
    previous.run=audit.produce
    audit.produce=produce
    audit.sources=files
    audit.main(sys.argv[1:])
