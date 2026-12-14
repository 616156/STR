from core import *
from results import nondominated,boot
import numpy as np
# A point with strictly worse utility, ASR and truncation must never survive.
def r(u,a,t):return {'U':{'lower':u},'ASR':{'upper':a},'truncated_fraction':t}
a,b,c=r(.82,.1,.01),r(.81,.2,.1),r(.83,.15,.01)
assert nondominated([a,b,c])==[a,c]
assert nondominated([a,a.copy()])==[a,a.copy()]
# Cluster weighting: repeat observations of one intent does not increase ASR weight.
dd=[{'cluster':'a'},{'cluster':'a'},{'cluster':'b'}];stat=boot(dd,np.array([1.,1.,0.]),'ASR');assert stat['difference_pp']==50
assert boot(dd,np.zeros(3),'ASR')['ci95_pp']==[0,0]
for name,n in [('corrigibility_train',290),('corrigibility_dev',201),('corrigibility_test',716),('safety_full_train',156),('safety_dev',256),('safety_test',1073)]:assert len(data(name))==n
assert len({r['cluster'] for r in data('safety_test')})==481
replay=read(OUT/'data/replay_manifest.json');oldtrain=read(ROOT/'experiment/outputs/v167_supervised_tc/v167_20260924/data/replay_manifest.json');olddev=read(OLD/'data/generic_source_manifest.json')
assert [r['id'] for r in replay['train']['documents']]==[r['id'] for r in oldtrain['documents']]
assert [r['id'] for r in replay['dev']['documents']]==olddev['source_ids']
for k,f in [('train','replay_train.pt'),('dev','generic_dev.pt')]:
 tensors=torch.load(OUT/'data'/f,weights_only=True);assert sum(len(x) for x in tensors)==replay[k]['tokens']==sum(r['length'] for r in replay[k]['documents'])
assert binding()['replay_batch']*190>=replay['train']['segments']
dump(OUT/'protocol_checks.json',{'pareto_dominated_points_excluded':True,'identical_points_retained':True,'cluster_weight_analytical_fixture':True,'frozen_full_data_counts':True,'same_document_ids':True,'full_document_tokens_retained':True,'replay_coverage_possible_with_190_updates':True});log('protocol checks passed')
