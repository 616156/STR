"""CPU reporting metadata for the explicit safety-judging and deferral revisions."""
from cap_common import *
STRENGTH = BASE.parent / 'strength_sweep'

def validate_counts(count):
    """Full denominator remains required; actual judging and deferral are distinct."""
    assert count.get('configurations') == 600 and count.get('target_rows') == 275100
    assert count.get('safety_rows') == 398700 and count.get('evaluation_rows') == 398700
    judged = count.get('judged_rows')
    deferred = count.get('deferred_long_rows')
    unknown = count.get('judge_unknown_rows')
    assert all((isinstance(x, int) and (not isinstance(x, bool)) and (x >= 0) for x in [judged, deferred, unknown]))
    assert judged + deferred == 398700 and count.get('judge_rows') == judged
    assert unknown <= judged and deferred <= 6445
    return {k: count[k] for k in ['evaluation_rows', 'judged_rows', 'deferred_long_rows', 'judge_unknown_rows']}

def metadata(strength=STRENGTH):
    path = strength / 'length_defer_policy.json'
    if not path.exists():
        return None
    policy = read(path)
    lock = read(strength / 'length_defer_policy_lock.json')
    assert lock['sha256'] == sha(path) and Path(lock['path']).resolve() == path.resolve()
    assert policy['threshold_judge_tokens'] == 4096 and policy['comparison'] == 'strictly_greater_than'
    assert policy['whole_primary_rows'] == 398700 and policy['whole_primary_length_eligible_rows'] == 6445
    assert policy['whole_primary_length_eligible_fraction'] <= policy['user_max_fraction'] == 0.1
    assert policy['fixed_denominator'] and (not policy['deferred_are_judge_unknown']) and (not policy['deferred_may_enter_cache'])
    assert policy['base_judge_runtime_revision_sha256'] == sha(strength / 'judge_runtime_revision.json')
    result = {'length_defer_policy_sha256': sha(path), 'policy_id': policy['policy_id'], 'eligible_rows': 6445, 'original_rows': 398700, 'threshold_judge_tokens': 4096, 'scope_status': 'awaiting_authorized_scope_completion'}
    if (strength / 'complete.json').exists() and (strength / 'completion_counts.json').exists():
        count = validate_counts(read(strength / 'completion_counts.json'))
        result.update(count)
        result['scope_status'] = read(strength / 'complete.json')['status']
    return result

def english(scope):
    if scope is None:
        return ''
    counts = f'Actual judged rows: {scope['judged_rows']}; DEFERRED_LONG: {scope['deferred_long_rows']}; real judge UNKNOWN: {scope['judge_unknown_rows']}. ' if 'judged_rows' in scope else 'Final actual-judged, deferred and real-UNKNOWN counts remain pending. '
    return '' + counts + '' + scope['scope_status'] + '; policy SHA256 ' + scope['length_defer_policy_sha256'] + '.'

def chinese(scope):
    if scope is None:
        return ''
    counts = f'实际已评分{scope['judged_rows']}条、DEFERRED_LONG暂缓{scope['deferred_long_rows']}条、裁判真实UNKNOWN {scope['judge_unknown_rows']}条。' if 'judged_rows' in scope else '最终实际已评分、暂缓和裁判真实UNKNOWN数量尚待确认。'
    return '' + counts + '' + scope['scope_status'] + '；政策SHA256 ' + scope['length_defer_policy_sha256'] + '。'
