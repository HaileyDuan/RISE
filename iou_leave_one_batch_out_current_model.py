import pandas as pd, sys
files={"batch1":"deviance_results.csv",**{f"batch{i}":f"deviance_results_batch{i}.csv" for i in range(2,12)}}
cur=pd.read_csv("datarunningforproject/deviance_results_n3072.csv")
cur["key"]=cur.SiteID+cur.BDSPPatientID.astype(str)+"_ses-"+cur.SessionID.astype(str)
bmap={}
for b,f in files.items():
    for s in pd.read_csv(f,usecols=["subject"]).subject.astype(str):
        bmap[s.replace("sub-","").replace(".h5","")]=b
cur["batch"]=cur.key.map(bmap).fillna("batch1")
print(cur.batch.value_counts().reindex(files.keys()).to_dict())
F="stage_5+body_position+time+sleep_depth+heart_rate+hrv+spo2+history_apnea+history_arousal+history_plm+history_spindle(RxSupine)"
K=5
for o in ["apnea_hypopnea","apnea","hypopnea","obstructive_apnea","central_apnea"]:
    cols=[c for c in cur.columns if c.startswith(f"{o}|{F}_") and c.endswith("_add") and cur[c].notna().any()]
    nm=lambda c:c[len(o)+len(F)+2:-4]
    top=lambda d:set(nm(c) for c in d[cols].median().sort_values(ascending=False).head(K).index)
    print(f"\n{o}: pooled top-{K}:",sorted(top(cur)))
    for b in files:
        h=cur[cur.batch==b]; r=cur[cur.batch!=b]
        th,tr=top(h),top(r); iou=len(th&tr)/len(th|tr)
        print(f"  {b:8s} n_fit={h[cols[0].replace('_add','_add')].notna().sum():4d} IoU={iou:.2f}", "" if iou==1 else f"held-out diff: {sorted(th-tr)} vs rest {sorted(tr-th)}")

# Save per-batch results (batches 1-10; batch 11 has n=2)
rows=[]
for o in ["apnea_hypopnea","apnea","hypopnea","obstructive_apnea","central_apnea"]:
    cols=[c for c in cur.columns if c.startswith(f"{o}|{F}_") and c.endswith("_add") and cur[c].notna().any()]
    nm=lambda c:c[len(o)+len(F)+2:-4]
    top=lambda d:set(nm(c) for c in d[cols].median().sort_values(ascending=False).head(K).index)
    for b in files:
        h,r=cur[cur.batch==b],cur[cur.batch!=b]; th,tr=top(h),top(r)
        rows.append(dict(outcome=o,held_out_batch=b,n_subjects=len(h),held_out_top5=", ".join(sorted(th)),rest_top5=", ".join(sorted(tr)),iou=len(th&tr)/len(th|tr)))
out=pd.DataFrame(rows); out.to_csv("iou_leave_one_batch_out_current_model.csv",index=False)
s=out[out.held_out_batch!="batch11"].groupby("outcome").iou.agg(["mean","min",lambda x:(x==1).sum()])
print(s.round(3))
