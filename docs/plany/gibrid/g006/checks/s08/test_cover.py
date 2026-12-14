from cover_audit import classify

def test_counterexample():
    spans=[(700,20,'Short-Term Energy Outlook'),(105,115,'Winter Fuels Outlook (STEO)'),
           (30,60,'October 2014'),(105.4,10,'Short-Term Energy and')]
    x=classify(spans,800,'2014-10')
    assert x['heading']=='winter' and x['later_standard']=='0.875'
    assert classify(spans,800,'2014-09')['heading']=='unconfirmed'
    assert classify(spans[:1]+spans[2:3],800,'2014-10')['heading']=='unconfirmed'


def test_half():
    assert classify([(400,0,'Short-Term Energy Outlook'),(5,2,'June 2014')],800,'2014-06')['heading']=='unconfirmed'
