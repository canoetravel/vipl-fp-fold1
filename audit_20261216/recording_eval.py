"""按 VIPL 官方录像口径复算两路冻结预测，逐条记录覆盖率。"""
from pathlib import Path
import argparse,hashlib,json,math,statistics,time
from collections import defaultdict
ROOT=Path(__file__).resolve().parent
F=ROOT.parent/'fold1'
V=F/'after_fp_v1'
REF=ROOT/'official_reference.json'

def read(path):
    return json.loads(path.read_bytes())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path,data):
    tmp=path.with_suffix('.json.partial')
    with tmp.open('w') as stream:
        json.dump(data,stream,indent=2,ensure_ascii=False,allow_nan=False)
    tmp.replace(path)

def verified(folder,details):
    receipt=read(folder/'metrics.json')
    path=folder/details
    assert receipt['details_sha256']==sha(path)
    return read(path)['results']

def score(rows,pred_field):
    selected=[r for r in rows if r[pred_field] is not None]
    if not selected:return dict(n=0,mae=None,rmse=None,r=None)
    gt=[r['reference'] for r in selected]
    pred=[r[pred_field] for r in selected]
    err=[a-b for a,b in zip(pred,gt)]
    return dict(n=len(selected),mae=statistics.mean(map(abs,err)),
                rmse=math.sqrt(statistics.mean(e*e for e in err)),
                r=statistics.correlation(gt,pred) if len(pred)>1 and statistics.pstdev(pred)>0 and statistics.pstdev(gt)>0 else None)

def run(include_stage1=False):
    ref=read(REF)
    ver=F/'evaluation/factorizephys_VIPL_fold1.json'
    assert ref['fp_details_sha256']==sha(ver) and ref['test_manifest_sha256']==sha(F/'manifests/test.json')
    fp=verified(ver.parent,ver.name)
    grouped=defaultdict(list)
    for x in fp:grouped[x['sample_id'].rsplit('/',1)[0].removeprefix('VIPL/')].append(x['pred_hr'])
    assert len(fp)==9781 and set(grouped)==set(ref['references']) and len(grouped)==467
    rows=[dict(record=k,reference=ref['references'][k]['reference'],fp=statistics.mean(v),
            fp_windows=len(v),stage1=None,stage1_valid_windows=None) for k,v in sorted(grouped.items())]
    fp_score=score(rows,'fp')
    assert abs(fp_score['mae']-ref['report']['raw_gt_HR_csv_average']['mae'])<1.e-9
    metadata=dict(at=time.strftime('%FT%T%z'),reference_policy=ref['ground_truth_policy'],
        aggregation='equal weight per retained window in each recording, equal weight per recording in the metric',
        reference_sha256=sha(REF),fp_details_sha256=sha(ver),fp=fp_score,stage1=None,
        raw_fold_rgb=ref['report']['test_raw_rgb_all'],rejected_recordings=ref['report']['missing_test_recordings'])
    fp_out=ROOT/'recording_fp.json'
    if not fp_out.exists():save(fp_out,dict(summary=metadata,recordings=rows))
    if not include_stage1:
        print(json.dumps(metadata, ensure_ascii=False), flush=True)
        return
    synth=V/'outputs/formal/evaluation'
    while not (synth/'metrics.json').exists():
        state=read(V/'status.json')
        if state['state']=='failed':
            print('Stage 1 pipeline failed',state,flush=True)
            raise SystemExit(2)
        time.sleep(60)
    s=verified(synth,'stage1_VIPL.json')
    assert len(fp)==len(s)
    g=defaultdict(list); pair=defaultdict(list)
    for a,b in zip(fp,s):
        assert a['sample_id']==b['sample_id'] and a['gt_hr']==b['gt_hr']
        if b['pred_hr'] is not None:
            key=b['sample_id'].rsplit('/',1)[0].removeprefix('VIPL/')
            g[key].append(b['pred_hr'])
            pair[key].append(a['pred_hr'])
    for row in rows:
        y=g[row['record']]
        row['stage1']=statistics.mean(y) if y else None
        row['fp_on_stage1_windows']=statistics.mean(pair[row['record']]) if y else None
        row['stage1_valid_windows']=len(y)
    m=score(rows,'stage1');c=score(rows,'fp_on_stage1_windows')
    metadata.update(at=time.strftime('%FT%T%z'),stage1=m,fp_on_stage1_windows=c,
               delta_mae=m['mae']-c['mae'] if m['n'] else None,
               stage1_details_sha256=sha(synth/'stage1_VIPL.json'),
               stage1_parse_failures=sum(x['pred_hr'] is None for x in s))
    save(ROOT/'recording_comparison.json',dict(summary=metadata,recordings=rows))
    print(json.dumps(metadata,ensure_ascii=False),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--include-stage1',action='store_true')
    run(p.parse_args().include_stage1)
