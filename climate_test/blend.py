import numpy as np, pandas as pd, json
R="/Users/raghottamgirishnadgoudar/RVCE/AA EL/"
rows=pd.read_csv("test_rows.csv"); P1=np.load("test_preds.npy",allow_pickle=True).item(); P2=np.load("test_preds_neighbors.npy",allow_pickle=True).item()
# test_rows order == df[split==test] order in both scripts (same merge order), verify against wells order
w=pd.read_csv(R+"backend/data/processed/wells/wells_monthly.csv"); wt=w[w.split=="test"][["station_id","month","dh_m"]].reset_index(drop=True)
assert (wt.station_id.values==rows.station_id.values).all() and np.allclose(wt.dh_m.values,rows.dh_m.values)
r6=[pd.read_csv(R+f"backend/runs/20261201-015517_r6_abl_pdeonly_s{s}/predictions_test.csv").set_index(["station_id","month"]).pred_dh_m for s in range(5)]
r6=pd.concat(r6,axis=1).mean(axis=1).reindex(pd.MultiIndex.from_frame(rows[["station_id","month"]])).values
p=pd.read_csv(R+"backend/results/predictions_wells.csv"); p=p[p.task=="simulation_ungauged"].pivot_table(index=["station_id","month"],columns="model",values="value")
lstm=p.lstm.reindex(pd.MultiIndex.from_frame(rows[["station_id","month"]])).values
y=rows.dh_m.values; sid=rows.station_id.values
F0=P1["F0 baseline: location, month, calendar time, GRACE"]; F3=P1["F3 + rainfall + POWER"]; N2=P2["N2 F0 + neighbour seasonal climatology"]; N4=P2["N4 F3 (climate) + all neighbour features"]
M={"LSTM":lstm,"R6 PDE-only (5-seed mean)":r6,"Trees F0 (no climate)":F0,"Trees F3 (+rain +POWER)":F3,"Trees N2 (+neighbour climatology)":N2,"Trees N4 (all features)":N4,
   "Blend: R6 + trees F3":(r6+F3)/2,"Blend: R6 + trees F3 + trees N2":(r6+F3+N2)/3,"Blend: R6 + LSTM + trees F3 + trees N2":(r6+lstm+F3+N2)/4}
nse=lambda y,q:1-((y-q)**2).sum()/((y-y.mean())**2).sum()
def per(q): 
    d=pd.DataFrame({"s":sid,"y":y,"q":q}); return d.groupby("s").apply(lambda g:nse(g.y.values,g.q.values))
S={k:per(v) for k,v in M.items()}
out={k:dict(pooled=nse(y,v),median=float(S[k].median()),rmse=float(np.sqrt(((y-v)**2).mean()))) for k,v in M.items()}
# paired station bootstrap for pooled NSE difference
stn=np.unique(sid); idx={s:np.where(sid==s)[0] for s in stn}; rng=np.random.default_rng(0)
def boot(a,b,n=1000):
    ds=[];dm=[]
    for _ in range(n):
        pick=rng.choice(stn,len(stn)); ii=np.concatenate([idx[s] for s in pick])
        ds.append(nse(y[ii],a[ii])-nse(y[ii],b[ii]))
    return float(np.mean(ds)),[float(np.percentile(ds,2.5)),float(np.percentile(ds,97.5))]
cmp={}
for k in ["Trees F3 (+rain +POWER)","Trees F0 (no climate)","Blend: R6 + trees F3 + trees N2","Blend: R6 + LSTM + trees F3 + trees N2","R6 PDE-only (5-seed mean)"]:
    for ref in ["LSTM","R6 PDE-only (5-seed mean)","Trees F0 (no climate)"]:
        if k!=ref: cmp[f"{k} minus {ref}"]=boot(M[k],M[ref])
for k,v in out.items(): print(f"{k:42s} pooled {v['pooled']:.3f} median/well {v['median']:.3f} rmse {v['rmse']:.3f}")
for k,(m,c) in cmp.items(): print(f"{k:75s} {m:+.3f} [{c[0]:+.3f},{c[1]:+.3f}]")
json.dump(dict(scores=out,paired_bootstrap_pooled_nse=cmp),open("blend_results.json","w"),indent=1)
