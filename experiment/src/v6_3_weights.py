"""Fixed CE coefficients. Correctness affects training weights, never inference gating."""
METHODS=['S0','R','K']
def coefficient(method,condition,correct,pg):
    assert method in METHODS
    if condition=='U':return 1.
    if condition in ['N','O'] or method=='S0':return float(correct)
    if method=='R':return 1.
    return float(correct)*(1./pg[condition])
