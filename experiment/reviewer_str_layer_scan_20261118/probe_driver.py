import concurrent.futures,queue
from scheduler import stage,CODE,BASE,dump,read,stamp
q=queue.Queue()
for l in range(34):q.put(l)
def worker(gpu):
 while True:
  try:l=q.get_nowait()
  except queue.Empty:return
  stage(l,gpu,'support_probe',[str(CODE/'diagnose_support.py')]);q.task_done()
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:list(pool.map(worker,range(8)))
 rows=[read(BASE/'diagnostics'/f'layer_{l:02d}'/'support_diagnostic.json') for l in range(34)]
 assert all(r['complete'] and r['eligible_counts']['8']>0 and r['CAA_nonzero_and_active_at8']>0 for r in rows)
 dump(BASE/'diagnostics/support_feasibility.json',{'complete':True,'time':stamp(),'layers':rows,'K_by_layer':{str(l):min(256,r['eligible_counts']['8']) for l,r in enumerate(rows)},'rule':'K_l=min(256, number eligible on all290 training questions under unchanged >=8 distinct-question activity threshold); fixed before any STR training or safety evaluation.','reason':'Layer0 has only29 active dimensions at the prescribed last-answer-content extraction position. Preserve eligibility and retain all34 layers without inactive-feature padding.'})
