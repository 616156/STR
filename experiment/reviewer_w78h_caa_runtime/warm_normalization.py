from runtime import *
from fit import prepare_direction
import argparse
p = argparse.ArgumentParser()
p.add_argument('--model', required=True, choices=MODELS)
a = p.parse_args()
r = Runtime(a.model, 'truthfulness')
with r.use('S', 42) as s:
    prepare_direction(s)
print('WARM_NORMALIZATION_COMPLETE', a.model, flush=True)
