"""Group 14, 蔡育維 B1328007. Python 3.10+，僅使用標準函式庫。"""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean, median, stdev, quantiles
import csv,io,zipfile,hashlib,re,argparse,urllib.request,html

BASE=Path(__file__).resolve().parent
COMMIT='2c3e909bfa263a583976d30e2f3fcfc43fedff20'
URL='https://raw.githubusercontent.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI/'+COMMIT+'/final_data/final_data_'
SHA={'dev':'b9d8c0adf3c4f44c1085bc3e6b1dc45b43b7e477e5494abf5b6eb2b0ce33a483',
     'train':'aa01475f4226129f3c214a16fc693ce623bec31deba02d01850af1fdc8bf11be'}
labels=['EQUIVALENCE','FORWARD_ENTAILMENT','BACKWARD_ENTAILMENT','NEGATIVE_OTHER']
rev=dict(zip(labels[:3],[labels[0],labels[2],labels[1]]))
def check(flag,context):
    if not flag: raise ValueError(context)
def read(z,path):
    return list(csv.DictReader(io.StringIO(z.read(path).decode('utf-8-sig'),newline='')))
def load(split,folder):
    path=folder/('final_data_'+split+'.zip')
    if not path.exists():
        print('下載官方資料',split)
        data=urllib.request.urlopen(URL+split+'.zip',timeout=90).read()
        check(hashlib.sha256(data).hexdigest()==SHA[split],'下載檔與指定版本不符')
        folder.mkdir(parents=True,exist_ok=True)
        path.write_bytes(data)
    check(hashlib.sha256(path.read_bytes()).hexdigest()==SHA[split],str(path)+' 版本不符')
    return zipfile.ZipFile(path)
def feature(r):
    x,y=r['text1'],r['text2']
    a,b=[set(re.findall(r"\w+(?:'\w+)*",s.lower())) for s in [x,y]]
    u=len(a|b)
    check(u>0,r['instance_id'])
    j=len(a&b)/u
    l1,l2=len(x.split()),len(y.split())
    n=l1+l2
    return dict(words1=l1,words2=l2,words_total=n,length='1-4' if n<=4 else '5-7' if n<=7 else '8+',
                intersection=len(a&b),union=u,jaccard=j,overlap='low' if j<1/3 else 'mid' if j<2/3 else 'high')
def save(file,rows):
    with file.open('w',encoding='utf-8-sig',newline='') as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def reference(z,part,t):
    raw=read(z,f'final_data/{part}/dico_nli_{part}_track{t}_reference.csv')
    rows={r['instance_id']:{**r,**feature(r)} for r in raw}
    check(len(rows)==len(raw)==(3042 if part=='train' else 660)*(6 if t==4 else 1), (part,t))
    for k,r in rows.items():
        check(r['label'] in labels,k)
        if r['reverse_pair_id']:
            q=rows[r['reverse_pair_id']]
            check(q['reverse_pair_id']==k and q['label']==rev[r['label']] and
                  (q['text2'],q['text1'])==(r['text1'],r['text2']),k)
    return rows
def audit(z,archive,t,s,ref,log):
    prefix=f'round3_audit/track{t}/seed{s}/'
    errs=read(z,prefix+'item_errors.csv')
    wrong={r['instance_id']:r for r in errs}
    check(len(wrong)==len(errs)==int(log['item_errors']) and len(ref)==int(log['dev_rows']),(t,s))
    for k,e in wrong.items():
        check(e['gold_label']==ref[k]['label'] and e['predicted_label'] in labels and
              e['predicted_label']!=e['gold_label'] and e['reverse_pair_id']==ref[k]['reverse_pair_id'],k)
    # 預測完全來自模型輸出，真值只用於檢核與計分。
    rows=read(archive, f'round3_predictions/track{t}/seed{s}/predictions.csv')
    pred={r['instance_id']:r['label'] for r in rows}
    check(len(rows)==len(pred)==len(ref) and pred.keys()==ref.keys(),(t,s,'prediction IDs'))
    check(set(pred.values()) <= set(labels),(t,s,'prediction labels'))
    actual={k:v for k,v in pred.items() if v!=ref[k]['label']}
    check(actual=={k:e['predicted_label'] for k,e in wrong.items()},(t,s,'error list'))
    m=Counter((ref[k]['label'],p) for k,p in pred.items())
    cm=read(z,prefix+'confusion_matrix.csv')
    check(len(cm)==4 and {r['gold_label'] for r in cm}==set(labels),'labels')
    for row in cm:
        for p in labels: check(m[row['gold_label'],p]==int(row[p]),(t,s,row,p))
    pairs={(k,r['reverse_pair_id']) for k,r in ref.items() if r['reverse_pair_id'] and k<r['reverse_pair_id']}
    bad={(a,b) for a,b in pairs if a in wrong or b in wrong}
    supplied=read(z,prefix+'pair_errors.csv')
    check(len(pairs)==int(log['reversible_pairs']) and len(bad)==len(supplied)==int(log['hard_incorrect_pairs']),(t,s,'pair count'))
    check(bad=={tuple(sorted([p['first_id'],p['second_id']])) for p in supplied},'pair IDs')
    for p in supplied:
        for side in ['first','second']:
            k=p[side+'_id']
            check(p[side+'_gold']==ref[k]['label'] and p[side+'_prediction']==pred[k],k)
    weighted_f1=0
    for lab in labels:
        support=sum(m[lab,c] for c in labels)
        predicted=sum(m[c,lab] for c in labels)
        if support:
            weighted_f1 += support*(2*m[lab,lab]/(support+predicted))/len(ref)
    check(abs(weighted_f1-float(log['weighted_f1']))<1e-9,(t,s,'WF1'))
    check(abs((1-len(bad)/len(pairs))-float(log['hard_cons']))<1e-9,(t,s,'HardCons'))
    return pred
def main(a):
    out=a.out
    out.mkdir(exist_ok=True,parents=True)
    stats,eda,examples,checks=[],[],[],[]
    scores,by_length,by_label=[],[],[]
    with zipfile.ZipFile(a.predictions) as archive,load('dev',a.data) as dz,load('train',a.data) as tz,zipfile.ZipFile(a.audit) as az:
        logs={(int(r['track']),int(r['seed'])):r for r in read(az,'round3_audit/seed_audit.csv')}
        for t in [1,2,3,4]:
            ref=reference(dz,'dev',t)
            tr=reference(tz,'train',t)
            check(not {r['pair_id'] for r in ref.values()}&{r['pair_id'] for r in tr.values()},'split')
            for part,src in [('train',tr),('dev',ref)]:
                for label in labels+['ALL']:
                    g=[r for r in src.values() if label=='ALL' or r['label']==label]
                    words=[r[c] for r in g for c in ['words1','words2']]
                    eda.append(dict(track=t,split=part,label=label,n=len(g),portion=len(g)/len(src),
                          mean_jaccard=mean(r['jaccard'] for r in g),mean_words=mean(words),median_words=median(words),
                          min_words=min(words),max_words=max(words)))
            seeds=[42,43,44]
            predictions={s:audit(az,archive,t,s,ref,logs[t,s]) for s in seeds}
            for metric in ('weighted_f1','soft_cons','hard_cons'):
                vals=[float(logs[t,s][metric]) for s in seeds]
                scores.append(dict(track=t,metric=metric,seed42=vals[0],seed43=vals[1],seed44=vals[2],
                                   mean=mean(vals),sample_sd=stdev(vals)))
            if t==1:
                x=Counter(r['words1'] for r in tr.values())
                y=Counter(r['words2'] for r in tr.values())
                for n in range(1,max(max(x),max(y))+1):
                    by_length.append(dict(words=n,premise=x[n],hypothesis=y[n],total=x[n]+y[n]))
                for lab in labels:
                    words=[r[k] for r in tr.values() if r['label']==lab for k in ('words1','words2')]
                    q1,q2,q3=quantiles(words,n=4,method='inclusive')
                    by_label.append(dict(label=lab,n=len(words),minimum=min(words),q1=q1,median=q2,q3=q3,maximum=max(words)))
            for s in seeds:
                checks.append(dict(track=t,seed=s,dev_n=len(ref),errors=logs[t,s]['item_errors'],prediction_ids_matched=len(predictions[s]),
                                   confusion_cells_checked=16,pair_errors_checked=logs[t,s]['hard_incorrect_pairs']))
            for k,r in ref.items():
                r['errors']=sum(predictions[s][k]!=r['label'] for s in seeds)
                for s in seeds:r['pred_'+str(s)]=predictions[s][k]
                if t==1 and r['pair_id'][-7:] in ['0001069','0000994','0001781','0001949','0001103','0001551']:
                    examples.append(r)
            if a.items:save(out/f'track{t}_joined.csv',list(ref.values()))
            for key in ['all','label','length','overlap','overlap_label']:
                groups=defaultdict(list)
                for r in ref.values():
                    v='ALL' if key=='all' else r['overlap']+'_'+r['label'] if key=='overlap_label' else r[key]
                    groups[v].append(r)
                for v,g in groups.items():
                    counts=[sum(r['pred_'+str(s)]!=r['label'] for r in g) for s in seeds]
                    n=len(g)
                    stats.append(dict(track=t,feature=key,group=v,dev_n=n,predictions=n*3,
                                 errors=sum(counts),error_rate=sum(counts)/(n*3),
                                 seed_rate_sd=stdev(c/n for c in counts),errors42=counts[0],errors43=counts[1],errors44=counts[2],
                                 always_wrong=sum(r['errors']==3 for r in g)))
    for name,rows in [('group_rates',stats),('eda',eda),('examples',examples),('checks',checks),('round3_scores',scores),('train_length',by_length),('train_quartiles',by_label)]:
        save(out/(name+'.csv'),rows)
    # 離線可開啟的統計表和橫條圖。所有圖用同一個 0 至 100% 比例尺。
    parts=['<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><title>DiCo-NLI 分組錯誤率</title>',
           '<style>body{max-width:980px;margin:40px auto;font:17px/1.6 system-ui;color:#173734}table{width:100%;border-collapse:collapse}th,td{text-align:right;padding:6px 12px;border-bottom:1px solid #ddd}th{background:#20584c;color:white}td:first-child,th:first-child{text-align:left}td:last-child{width:32%}div{background:#ac4068;height:16px}h2{margin-top:50px}</style>',
           '<h1>DiCo-NLI 第三輪驗證集分組錯誤率</h1><p>蔡育維 B1328007　各組錯誤率＝誤判次數 ÷（樣本數 × 3）。英文共同詞比例按交集與聯集計算。跨語言組的詞形重疊不代表語意相似。</p>']
    parts.append('<p>英文驗證集共 660 筆，三個種子各預測一次。下方誤判率按所有預測次數計算。各軌 WF1、SoftCons、HardCons 收錄於 round3_scores.csv。</p>')
    for t in range(1,5):
        parts.append(f'<h2>Track {t}</h2>')
        for key,title,order in [('label','真實標籤',labels),('length','兩段片語的總詞數',['1-4','5-7','8+']),('overlap','共同詞比例',['low','mid','high'])]:
            parts.append(f'<h3>{title}</h3><table><tr><th>分組</th><th>樣本數</th><th>誤判／預測</th><th>錯誤率</th><th>0 至 100%</th></tr>')
            for r in sorted([r for r in stats if r['feature']==key and r['track']==t],key=lambda x:order.index(x['group'])):
                v=r['group']
                name={'low':'低（小於 1/3）','mid':'中（1/3 至未滿 2/3）','high':'高（至少 2/3）'}.get(v,v)
                rate=r['error_rate']
                parts.append(f'<tr><td>{html.escape(name)}</td><td>{r["dev_n"]}</td><td>{r["errors"]} / {r["predictions"]}</td><td>{rate:.1%}</td><td><div style="width:{rate:.3%}"></div></td></tr>')
            parts.append('</table>')
    (out/'charts.html').write_text(''.join(parts)+'</html>',encoding='utf-8')
    print('12 組比對成功，已輸出至',out)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    # 整組版共用評分 ZIP 和官方資料，個人版仍可讀取 eda 目錄內的檔案。
    group_audit = BASE.parent / 'evaluation' / 'input' / 'transformer_round3_evaluation_results.zip'
    group_predictions = group_audit.with_name('transformer_round3_predictions.zip')
    p.add_argument('--predictions',type=Path,default=group_predictions if group_predictions.is_file() else BASE/'transformer_round3_predictions.zip')
    group_data = BASE.parent / 'official-dico-nli' / 'final_data'
    has_group_data = all((group_data / f'final_data_{part}.zip').is_file() for part in ('train', 'dev'))
    p.add_argument('--audit', type=Path, default=group_audit if group_audit.is_file() else BASE / 'transformer_round3_evaluation_results.zip')
    p.add_argument('--data', type=Path, default=group_data if has_group_data else BASE / 'data')
    p.add_argument('--out',type=Path,default=BASE/'results')
    p.add_argument('--items',action='store_true',help='另存四軌完整合併明細')
    main(p.parse_args())
