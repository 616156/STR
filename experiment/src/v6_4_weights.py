"""Fixed partial D repair coefficients; unrelated to inference multiplier."""
METHODS=['E0','E025','E05','E1']
ETAS=dict(E0=0.,E025=.25,E05=.5,E1=1.)
def coefficient(method,condition,correct,pg=None):
    assert method in METHODS
    if condition=='U':return 1.
    if condition in ['N','O']:return float(correct)
    assert condition in ['D1','D2']
    return float(correct)+ETAS[method]*(1.-float(correct))
