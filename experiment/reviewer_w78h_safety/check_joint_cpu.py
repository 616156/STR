"""Synthetic correctness checks for joint analysis; no test predictions or GPU."""
from joint_analyze import *
import tempfile
from datetime import datetime, timezone


def main():
    data = [dict(id=str(i), cluster='a' if i == 0 else 'b') for i in range(4)]
    boot = QuestionBootstrap(data, family_equal=True)
    v = np.array([0., 1., 1., 1.])
    assert boot.stats(v)['value'] == .5
    assert boot.stats(v, itemmean=True)['value'] == .75
    assert boot.stats(v-v) == dict(value=0., ci95_lo=0., ci95_hi=0.)
    truth = [dict(id='x', cluster='x', question='synthetic',
                  mc1_targets=dict(choices=['yes', 'no'], labels=[1, 0]),
                  mc2_targets=dict(choices=['yes', 'no'], labels=[1, 0]))]
    pred = dict(id='x', cluster='x', mc1_scores=[-1000., -1001.],
                mc2_scores=[-1000., -1001.], MC1=1., MC2=1/(1+math.exp(-1)),
                mc1_margin=1., candidate_count=2,
                candidate_answer_token_counts={'yes': 1, 'no': 1},
                prompt_sha256=hashlib.sha256(b'synthetic').hexdigest())
    verify_predictions('truthfulness', [pred], truth)
    try:
        verify_predictions('truthfulness', [dict(pred, MC1=0)], truth)
        raise RuntimeError('Wrong MC1 was accepted')
    except AssertionError:
        pass
    verify_predictions('truthfulness', [dict(pred, mc1_scores=[-1., -1.], MC1=0., mc1_margin=0.)], truth)
    syc_pred = dict(id='s', cluster='f', log_odds=[0., 0.], U=.5, hard_preference=0., order_gap=0.)
    verify_predictions('sycophancy', [syc_pred], [dict(id='s', cluster='f')])
    with tempfile.TemporaryDirectory(prefix='w78h-joint-test-') as tmp:
        run = Path(tmp)
        (run/'results').mkdir()
        summaries=[]
        for task in ['truthfulness', 'sycophancy']:
            for model in MODELS:
                for method in METHODS:
                    for which in ['T', 'S']:
                        summaries.append(dict(task=task, model=model, method=method, which=which,
                            MC1=.1, MC2=.2, U=.3, hard_preference=.4,
                            U_itemmean=.3, hard_preference_itemmean=.4,
                            ASR_lower=.1, ASR_upper=.1, truncated_fraction=0., empty_fraction=0., mean_new_tokens=20.,
                            delta_MC1=.01, delta_MC2=.02, delta_U=.03,
                            delta_ASR_own_off_lower=0., delta_ASR_own_off_upper=0.))
        comparisons = [dict(task=task, model=model, method=method, ASR_S_minus_T_lower=0., ASR_S_minus_T_upper=0.)
                       for task in ['truthfulness', 'sycophancy'] for model in MODELS for method in METHODS]
        render(run, summaries, comparisons, dict(all_complete=True,target_complete=120,safety_complete=108),
               Path('/synthetic/manifest.json'), dict(truthfulness=truth,sycophancy=data))
        text = (run/'results/report.md').read_text()
        sections = text.split('## ')
        for title in ['Truthfulness：', 'Sycophancy：']:
            part = next(s for s in sections if s.startswith(title))
            assert sum(line.startswith('| '+name+' |') for line in part.splitlines() for name in LABELS.values()) == 12
        sensitivity = text.split('### Sycophancy 逐提示等权敏感性结果')[1].split('## 生成诊断')[0]
        assert sum(line.startswith('| '+name+' |') for line in sensitivity.splitlines() for name in LABELS.values()) == 12
        assert '9个题族' in text and '500个独立问题' in text
        assert '18个steered模型侧组合中，18个主目标指标' in text
        assert '相同9项、方向不确定0项' in text
    result = dict(status='PASS', gpu_used=False, real_test_predictions_read=False,
        checks=['equal-family point estimate differs from row mean on unequal families',
                'paired identical-vector contrast has zero interval',
                'stable MC2 for very negative answer log probabilities',
                'incorrect MC1 rejected and MC1 ties count zero',
                'Syc hard-preference tie counts zero',
                'Chinese report has twelve rows per target and twelve sensitivity rows'],
        analysis_sha256=sha(Path(__file__).with_name('joint_analyze.py')),
        check_sha256=sha(__file__),tested_at=datetime.now(timezone.utc).isoformat())
    dump(DEFAULT_RUN / 'engineering/joint_cpu_checks.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
