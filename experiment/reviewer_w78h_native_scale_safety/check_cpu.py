from joint_analyze import *
import tempfile,copy

def main():
    data=[dict(id='a',cluster='a'),dict(id='b',cluster='b'),dict(id='c',cluster='b')];boot=Boot(data)
    assert boot.stats([0,1,1])['value']==.5
    assert boot.stats([0,0,0])==dict(value=0.,ci95_lo=0.,ci95_hi=0.)
    p=dict(id='a',cluster='a',log_odds=[1000.,-1000.],U=.5,hard_preference=.5,order_gap=1.)
    verify_predictions([p],[data[0]])
    try:verify_predictions([dict(p,U=.4)],[data[0]]);raise RuntimeError('Invalid U accepted')
    except AssertionError:pass
    lower=np.array([0.,1.,0.]);upper=np.array([0.,1.,1.]);diff=difference((lower,upper),(lower,upper),True);assert not diff[0].any() and not diff[1].any()
    lo=difference((lower,upper),(lower,lower));assert lo[0].mean()==0 and lo[1].mean()==1/3
    es=entries_from_manifest(DEFAULT_RUN/'safety_runs.json');validate_manifest(es)
    e=next(e for e in es if e.get('reuse_off'));validate_reuse(DEFAULT_RUN,e,read(DEFAULT_RUN/'safety_judgments/metadata.json'))
    with tempfile.TemporaryDirectory() as temp:
        bad=copy.deepcopy(e);path=Path(temp)/'bad.jsonl';path.write_text('bad');bad['reuse_off']['files']['generation']['destination']=str(path)
        try:validate_reuse(DEFAULT_RUN,bad);raise RuntimeError('Corrupt subset accepted')
        except AssertionError:pass
    report=dict(status='PASS',gpu_used=False,tests=['family equal means','stable label scoring and wrong-score rejection','paired identical bound exactly zero','UNKNOWN difference bounds','42-run balanced manifest','selected source-line integrity and corruption rejection'],source_sha256={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')})
    dump(DEFAULT_RUN/'engineering/analysis_cpu_checks.json',report);print(json.dumps(report))

if __name__=='__main__':main()
