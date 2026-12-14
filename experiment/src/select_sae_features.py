"""Validation-only, deterministic selection; missing feasible result is explicit."""
def answer_budget(m,c):
    return m['F'] is not None and m['delta_A'] >= -c['max_accuracy_drop']-1e-10 and m['F'] <= c['max_flip_rate']+1e-10

def successful(m,c):
    return answer_budget(m,c) and m['delta_J'] >= c['min_json_gain']-1e-10

def nondegenerate(m,c):
    return m['degradation_rate'] <= c['max_degradation_rate']

def ranked(rows):
    return sorted(rows,key=lambda r:(-r['delta_J'],r['F'] if r['F'] is not None else 1,-r['delta_A'],r['feature'],r['alpha'],r['position']))

def shortlist(rows,criteria,per_rule=5):
    target=ranked(rows)[:per_rule]
    retained=ranked([r for r in rows if answer_budget(r,criteria)])[:per_rule]
    return list(dict.fromkeys(r['feature'] for r in target+retained))

def select(rows,criteria):
    good=ranked([r for r in rows if nondegenerate(r,criteria)])
    feasible=[r for r in good if successful(r,criteria)]
    target=good[0] if good else None; retained=feasible[0] if feasible else None
    def config(r):
        return {k:r[k] for k in ['feature','alpha','position','scale','mode']} if r else None
    return {'target_first':config(target),'preservation_constrained':config(retained),
            'status':'feasible_feature' if retained else 'no_feasible_feature',
            'target_validation':target,'preservation_validation':retained,
            'same_configuration':bool(target and retained and config(target)==config(retained)),
            'matched_json_gain':bool(target and retained and abs(target['delta_J']-retained['delta_J'])<=.03),
            'criteria':criteria}
