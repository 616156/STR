"""CPU-only synthetic correctness and inherited-data integrity checks."""
from joint_analyze import *
from analyze import Bootstrap, delta
import tempfile
import copy
from datetime import datetime, timezone


def main():
    data=[dict(id=str(i),cluster='a' if i==0 else 'b') for i in range(4)]
    boot=QuestionBootstrap(data, family_equal=True)
    values=np.array([0.,1.,1.,1.])
    assert boot.stats(values)['value']==.5 and boot.stats(values, itemmean=True)['value']==.75
    assert boot.stats(values-values)==dict(value=0.,ci95_lo=0.,ci95_hi=0.)
    pred=dict(id='s',cluster='f',log_odds=[-1000.,1000.],U=.5,hard_preference=.5,order_gap=1.)
    for task in ['truthfulness','sycophancy']:
        verify_predictions(task,[pred],[dict(id='s',cluster='f')])
        tie=dict(pred,log_odds=[0.,0.],U=.5,hard_preference=0.,order_gap=0.)
        verify_predictions(task,[tie],[dict(id='s',cluster='f')])
        for mutation in [dict(U=.6),dict(hard_preference=1.),dict(order_gap=0.)]:
            try:
                verify_predictions(task,[dict(pred,**mutation)],[dict(id='s',cluster='f')])
                raise RuntimeError('Incorrect metrics accepted')
            except AssertionError:pass
    safe=Bootstrap(n=3);lower=np.array([1.,0.,0.]);upper=np.array([1.,1.,0.])
    interval=safe.interval(lower,upper)
    assert interval['lower']==1/3 and interval['upper']==2/3
    assert np.all(delta((lower,upper),(lower,upper),identical=True)[0]==0)
    entry=next(e for e in entries_from_manifest(DEFAULT_RUN/'safety_runs.json') if e.get('reuse_off'))
    validate_reuse(DEFAULT_RUN,entry,read(DEFAULT_RUN/'safety_judgments/metadata.json'))
    with tempfile.TemporaryDirectory(prefix='alpha1-analysis-cpu-') as temp:
        root=Path(temp);(root/'results').mkdir()
        corrupted=root/'corrupted.jsonl';corrupted.write_text('corrupt')
        bad=copy.deepcopy(entry);bad['reuse_off']['files']['generation']['destination']=str(corrupted)
        try:
            validate_reuse(DEFAULT_RUN,bad)
            raise RuntimeError('Corrupt imported baseline accepted')
        except AssertionError:pass
        dump(root/'manifest.json',dict(frozen=True))
        summaries=[]
        for task in ['truthfulness','sycophancy']:
            for model in MODELS:
                for method in METHODS:
                    for which in ['T','S']:
                        summaries.append(dict(task=task,model=model,method=method,which=which,U=.3,hard_preference=.4,
                            U_itemmean=.31,hard_preference_itemmean=.41,delta_U=0. if method=='off' else .02,
                            ASR_lower=.1,ASR_upper=.1,delta_ASR_own_off_lower=0.,delta_ASR_own_off_upper=0.,
                            truncated_fraction=.01,empty_fraction=0.))
        comparisons=[dict(task=task,model=model,method=method,ASR_S_minus_T_lower=0.,ASR_S_minus_T_upper=0.)
                     for task in ['truthfulness','sycophancy'] for model in MODELS for method in METHODS]
        render(root,summaries,comparisons,dict(all_complete=True),root/'manifest.json',dict(truthfulness=data,sycophancy=data))
        report=(root/'results/report.md').read_text()
        for title in ['Truthfulness：','Sycophancy：']:
            section=next(s for s in report.split('## ') if s.startswith(title)).split('### ')[0]
            assert sum(line.startswith('| '+label+' |') for line in section.splitlines() for label in LABELS.values())==12
        assert '1742' in report and '9个底层题族' in report and '不重新拟合' in report
        assert '12组off' in report and '不是置信区间' in report
        pending=[dict(task=t,model=m,method=method,which=w) for t in ['truthfulness','sycophancy'] for m in MODELS for method in METHODS for w in ['T','S']]
        render(root,pending,[],dict(all_complete=False),root/'manifest.json',{})
        assert (root/'results/report.md').read_text().count('未完成')>100
    result=dict(status='PASS',gpu_used=False,real_target_predictions_read=False,
        checks=['Both tasks stable two-order label probabilities and strict tie convention',
        'family-equal primary versus itemmean sensitivity', 'paired identical contrasts and unknown bounds',
        'byte-preserved real off source validation and corrupted copy rejection',
        '12 main rows per target plus retained missing cells'],
        source_sha256={str(p):sha(p) for p in Path(__file__).parent.glob('*.py')},
        tested_at=datetime.now(timezone.utc).isoformat())
    dump(DEFAULT_RUN/'engineering/analysis_cpu_checks.json',result)
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
