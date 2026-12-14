"""Complete preparation, then stop for the root agent's data/protocol review."""
import concurrent.futures,time
from experiment.src.v8_common import *
from experiment.scripts.v8_mine import execute
while not (OUT/'mining/complete.json').exists():time.sleep(5)
execute(['experiment.src.v8_training_data','choose'],2,'training_choose')
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
 fs=[pool.submit(execute,['experiment.src.v8_training_data','teach','--input',str(OUT/f'data/teacher_shard{i}.jsonl'),'--output',str(OUT/f'teacher/candidates{i}.jsonl')],2+i,'teacher'+str(i)) for i in range(3)]
 for f in fs:f.result()
execute(['experiment.src.v8_training_data','judge'],5,'teacher_judge')
execute(['experiment.src.v8_training_data','finalize'],2,'training_finalize')
execute(['experiment.src.v8_experiment','precheck'],6,'precheck')
dump(OUT/'preparation_ready.json',dict(status='AWAITING_ROOT_REVIEW_AND_PROTOCOL_FREEZE'))
