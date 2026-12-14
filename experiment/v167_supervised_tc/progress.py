from core import *
def report():
    if (OUT/'complete.json').exists():return
    if (OUT/'phase.json').exists() and read(OUT/'phase.json').get('phase')=='reporting':return
    jobs=[read(p) for p in (OUT/'jobs').glob('*.json')];failed=[r['id'] for r in jobs if r.get('state')=='failed'];records=[]
    for seed in [42,43,44]:
        p=OUT/'tc'/str(seed)/'validation.json'
        if p.exists():
            history=read(p);best=min(history,key=lambda r:r['total']);records.append((seed,len(history),best['epoch'],best['total'],best['R_off']))
    test=(OUT/'test_started.json').exists();lines=['# V16.7 实验进度','', '**尚未完成正式实验，以下不是最终测试结论。**','', '当前阶段：'+('正式测试／评分' if test else 'TC监督训练、控制器重新拟合及开发评测')+'。旧V16.6调度器保持停止。','', '| TC seed | 完成epochs | 当前最佳epoch | 验证总损失↓ | 通用off KL↓ |','|---|---:|---:|---:|---:|']
    for seed,n,epoch,loss,kl in records:lines.append(f'| {seed} | {n}/10 | {epoch} | {loss:.4f} | {kl:.4f} |')
    fit=sum(r.get('returncode')==0 and r['id'].startswith('fit_') for r in jobs);evaluations=sum(r.get('returncode')==0 and r['id'].startswith('eval_') for r in jobs);lines+=['',f'已完成控制器拟合任务：{fit}；完整生成条件：{evaluations}；失败任务：{len(failed)}。', '', '固定数据：A训练290／开发201／测试716；B训练156／开发256／测试1073（481簇）。replay训练131072token，原32768token保真集仅验证。', '', '工程检查通过：教师自KL=0；同形状原生输出头误差=0；TC encoder／decoder／两个bias实际更新，阈值和底模冻结；分段续写使用原生KV缓存，短样例与一次生成一致。','', f"公共范数b={binding()['b']:.2f}；开发目标U区间为[{100*binding()['q']:.2f}%,{100*(binding()['q']+.02):.2f}%]。匹配失败会如实报告，不放宽范围。",'', '最终将输出12行主表、测试U—ASR图、off保真表与三安全基准分项。训练辅助u仅归档，最终四种控制器在冻结S上重新拟合。', '', f'运行目录：`{OUT}`。更新时间：'+time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())+'。']
    if failed:lines+=['','失败任务：'+', '.join(failed)]
    (ROOT/'result_exp_V16_7_supervised_tc.md').write_text('\n'.join(lines)+'\n');dump(OUT/'progress.json',{'test_started':test,'TC_completed_epochs':{str(s):n for s,n,*_ in records},'fit_completed':fit,'eval_completed':evaluations,'failed':failed})
if __name__=='__main__':
    while not (OUT/'complete.json').exists() and not (OUT/'STOP_REQUESTED.json').exists():
        report()
        for _ in range(5):
            if (OUT/'complete.json').exists() or (OUT/'STOP_REQUESTED.json').exists():break
            time.sleep(60)
