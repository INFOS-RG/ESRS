"""Writes LaTeX table bodies from one results folder.

    python -m esrs.esrs_make_tables [results_folder]   (default: esrs/results/offline)

The table bodies are written to <results_folder>/../tables/. Figures: python -m esrs.esrs_make_figures."""
import json, glob, os, sys, numpy as np
from scipy import stats
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "offline")
R=[json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES,'seed*.json')), key=lambda s:int(s.split('seed')[-1].split('.')[0]))]
n=len(R); TAB=os.path.join(os.path.dirname(os.path.abspath(RES)),"tables")+os.sep
os.makedirs(TAB, exist_ok=True)
def ms(v): v=np.array(v,float); return v.mean(), v.std(ddof=1)
def f(m,s,d=3): return f"{m:.{d}f}\\,$\\pm$\\,{s:.{d}f}"
# ---------- Table: dataset
S=[r['stats'] for r in R]; cats=["Electronics","Home goods","Clothing"]
rows=[]
for c in range(3):
    rows.append(f"{cats[c]} & {S[0]['items'][c]:,} & {np.mean([s['interactions_by_cat'][c] for s in S]):,.0f} & {np.mean([s['avg_eco_by_cat'][c] for s in S]):.2f} & {np.mean([s['gir_by_cat'][c] for s in S]):.2f} \\\\")
rows.append(f"\\midrule\nTotal & {sum(S[0]['items']):,} & {np.mean([s['interactions'] for s in S]):,.0f} & {np.mean([s['avg_eco'] for s in S]):.2f} & {np.mean([s['gir'] for s in S]):.2f} \\\\")
open(TAB+"tab_dataset_body.tex","w").write("\n".join(rows)+"\n")
# ---------- Table: offline main (test users)
sysn=[("Std RS","Std RS"),("PostFilter","PostFilter"),("ESRS","Sust RS / ESRS")]
keys=[("P","P@10"),("R","R@10"),("NDCG","NDCG@10"),("AvgEco","Avg. eco-score"),("GIR","GIR")]
rows=[]
for k,lab in sysn:
    cells=[f(*ms([r['test'][k][m] for r in R])) for m,_ in keys]
    rows.append(lab+" & "+" & ".join(cells)+" \\\\")
open(TAB+"tab_offline_body.tex","w").write("\n".join(rows)+"\n")
# paired differences (transposed)
rows=[]
for m,lab in keys:
    cells=[]
    for base in ["Std RS","PostFilter"]:
        d=np.array([r['test']['ESRS'][m]-r['test'][base][m] for r in R]); t,p=stats.ttest_1samp(d,0)
        ci=stats.t.interval(0.95,len(d)-1,d.mean(),d.std(ddof=1)/np.sqrt(len(d)))
        ptxt="$<$.001" if p<.001 else f"{p:.3f}".lstrip("0")
        cells.append(f"{d.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]; {ptxt}")
    rows.append(f"{lab} & "+" & ".join(cells)+" \\\\")
open(TAB+"tab_paired_body.tex","w").write("\n".join(rows)+"\n")
# ---------- Table: alpha sweep (validation users)
rows=[]
for i,a in enumerate(np.arange(0,1.01,0.1)):
    cells=[f(*ms([r['sweep']['val'][i][m] for r in R]),3) for m in ["P","NDCG","AvgEco","GIR"]]
    line=f"{a:.1f} & "+" & ".join(cells)+" \\\\"
    if abs(a-0.6)<1e-9: line="\\rowcolor{gray!20} "+line
    rows.append(line)
open(TAB+"tab_alpha_body.tex","w").write("\n".join(rows)+"\n")
# ---------- Table: category-wise
rows=[]
for c,name in zip(["Electronics","Home","Clothing"],cats):
    def g(sysn,m): 
        v=[r['category'][c][sysn][m] for r in R if r['category'][c][sysn][m] is not None]; return np.mean(v)
    nn=np.mean([r['category'][c]['n'] for r in R])
    rows.append(f"{name} ({nn:.0f}) & {g('Std RS','NDCG'):.2f} & {g('ESRS','NDCG'):.2f} & {g('Std RS','GIR'):.2f} & {g('ESRS','GIR'):.2f} \\\\")
open(TAB+"tab_category_body.tex","w").write("\n".join(rows)+"\n")
# ---------- Table: relevance sources (original eco-score, then eco-score permuted within category)
def src_row(lab, key, block):
    P0=np.array([r[block][key]['rel_only']['P'] for r in R]); P1=np.array([r[block][key]['alpha06']['P'] for r in R])
    G0=np.mean([r[block][key]['rel_only']['GIR'] for r in R]); G1=np.mean([r[block][key]['alpha06']['GIR'] for r in R])
    d=P1-P0; ci=stats.t.interval(0.95,len(d)-1,d.mean(),d.std(ddof=1)/np.sqrt(len(d)))
    return f"{lab} & {P0.mean():.3f} & {P1.mean():.3f} & {d.mean():+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] & {G0:.3f} & {G1:.3f} \\\\"
rows=["\\multicolumn{6}{@{}l}{\\emph{Eco-score as recorded}} \\\\"]
for name,lab in [("Content (raw cosine)","Content (raw cosine)"),("Content (per-user min-max)","Content (per-user min to max scaled)"),("Popularity","Popularity"),("Matrix factorization","Matrix factorization")]:
    rows.append(src_row(lab,name,'sources'))
rows.append("\\midrule")
rows.append("\\multicolumn{6}{@{}l}{\\emph{Eco-score permuted within category}} \\\\")
for name,lab in [("Content (no sustainability inputs)","Content (no sustainability inputs)"),("Popularity","Popularity"),("Matrix factorization","Matrix factorization")]:
    rows.append(src_row(lab,name,'control_eco_permuted'))
open(TAB+"tab_sources_body.tex","w").write("\n".join(rows)+"\n")
# ---------- Table: sensitivity
rows=[]
def sens(label,A,B,keyP="P",keyG="GIR"):
    return f"{label} & {np.mean([a[keyP] for a in A]):.3f} & {np.mean([b[keyP] for b in B]):.3f} & {np.mean([a[keyG] for a in A]):.3f} & {np.mean([b[keyG] for b in B]):.3f} \\\\"
rows.append(sens("Default encoder and weights",[r['test']['Std RS'] for r in R],[r['test']['ESRS'] for r in R]))
if all(r.get('enc_no_sust') for r in R):
    rows.append(sens("Encoder without sustainability inputs",[r['enc_no_sust']['rel_only'] for r in R],[r['enc_no_sust']['alpha06'] for r in R]))
rows.append("\\midrule")
for key,lab in [("0.5/0.3/0.2 (default)","Weights 0.5/0.3/0.2 (default)"),("equal","Equal weights"),("0.2/0.3/0.5","Weights 0.2/0.3/0.5"),("carbon only","Carbon footprint only")]:
    rows.append(sens(lab,[r['eco_weights'][key]['rel_only'] for r in R],[r['eco_weights'][key]['alpha06'] for r in R]))
open(TAB+"tab_sens_body.tex","w").write("\n".join(rows)+"\n")
# ---------- numbers quoted in the text
S=[r['stats'] for r in R]
with open(TAB+"text_numbers.txt","w") as fh:
    fh.write(f"seeds {n}\n")
    for k in ["spearman_eco_interactions","spearman_price_interactions","share_items_interacted","q75","corr_eco_price","n_green_users","share_sav_gt_theta","share_pops_gt_theta","min_distinct_items"]:
        fh.write(f"{k} {np.mean([s[k] for s in S]):.4f}\n")
    fh.write("spearman_eco_index_by_cat "+" ".join(f"{np.mean([s['spearman_eco_index_by_cat'][c] for s in S]):.3f}" for c in range(3))+"\n")
    for t in ["expl_types","expl_types_std"]:
        keys=sorted({k for r in R for k in r[t]})
        fh.write(t+" "+" ".join(f"{k}={np.mean([r[t].get(k,0) for r in R]):.4f}" for k in keys)+"\n")
    fh.write(f"inference_ms_median {np.median([r['inference_ms_median'] for r in R]):.3f}\n")
    fh.write("split "+" ".join(f"{k}={np.mean([r['split'][k] for r in R]):.1f}" for k in ['train','val','test'])+"\n")
    for sysn in ["Std RS","ESRS"]:
        fh.write(f"full_catalog {sysn} "+" ".join(f"{m}={ms([r['full_catalog'][sysn][m] for r in R])[0]:.4f}+-{ms([r['full_catalog'][sysn][m] for r in R])[1]:.4f}" for m in ['P','AvgEco','GIR'])+"\n")
print("table bodies written")
