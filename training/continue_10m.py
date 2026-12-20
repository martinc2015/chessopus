"""Checkpointed supervised training on recorded human moves. Never writes production."""
import argparse,collections,datetime,hashlib,json,math,multiprocessing,os,random,time
from pathlib import Path

import chess
import chess.pgn
import numpy as np

from engine.training_baseline_511 import PersonalEngine,position_key
from training.style_extended import CAP,WIDTH,design

D=Path(__file__).resolve().parent
USER='nk_martin'
BASE='c109279b12b8c43acf6ff07c3a6f403367a20b32a149b99bc6fe44b11db8bd63'
NEW='2381b92ba7269e83029f5ac2f60833b36284aab3a6c20904916c9a56f49ec6e2'
PROFILES=[('neutral',.018,.012),('balanced',.018,.020),('recent',.014,.021),
          ('conservative',.012,.042),('decisive',.015,.018),('explore',.022,.024)]
def write(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    os.replace(tmp,path)

def parse():
    groups={};ingest={}
    global_seen=set()
    for src in ('chesscom','lichess'):
        records=[];counts=collections.Counter()
        for p in sorted((D/'corpus'/src).glob('*.pgn')):
            with p.open(encoding='utf-8',errors='replace') as f:
                while (g:=chess.pgn.read_game(f)) is not None:
                    counts['exported_games']+=1
                    hdr=g.headers
                    name=[hdr.get(c,'').strip().lower() for c in ['White','Black']]
                    if USER not in name:
                        counts['other_account']+=1;continue
                    try:b=g.board()
                    except ValueError:
                        counts['other_variants']+=1;continue
                    if b.uci_variant!='chess' or b.chess960:
                        counts['other_variants']+=1;continue
                    seq=tuple(m.uci() for m in g.mainline_moves())
                    if g.errors or len(seq)<8 or not b.is_valid():
                        counts['ineligible_short_or_invalid']+=1;continue
                    d=hdr.get('UTCDate',hdr.get('Date','')).replace('.','-')
                    try:date=datetime.date.fromisoformat(d).toordinal()
                    except ValueError:
                        counts['invalid_date']+=1;continue
                    stamp=hdr.get('UTCTime','')
                    sig=(date,tuple(name),seq)
                    if sig in global_seen:counts['duplicates']+=1;continue
                    global_seen.add(sig);counts['eligible']+=1
                    ident=hashlib.sha256(repr((src,sig,stamp)).encode()).hexdigest()[:18]
                    records.append(dict(id=ident,source=src,day=date,stamp=stamp,color=(name[0]==USER),
                                        start=b.fen(),moves=seq,draw=hdr.get('Result')=='1/2-1/2'))
        groups[src]=sorted(records,key=lambda g:(g['day'],g['stamp'],g['id']));ingest[src]=dict(counts)
    assert all(len(g)>60 for g in groups.values()),ingest
    tr=[];val=[];test=[]
    for src,gs in groups.items():
        n=min(42,max(22,int(len(gs)*.075)))
        tr.extend(gs[:-2*n]);val.extend(gs[-2*n:-n]);test.extend(gs[-n:])
        ingest[src].update(training_games=len(gs)-2*n,validation_games=n,holdout_games=n)
    fingerprint=hashlib.sha256('|'.join(g['id'] for g in tr+val+test).encode()).hexdigest()
    return tr,val,test,ingest,fingerprint

ENG=None
def worker_init():
    global ENG
    ENG=PersonalEngine()
    if ENG.sha256!=BASE or ENG.style_adjustment!='personal-extra-v1':
        raise RuntimeError("Wrong 5.1.1 baseline")
def board_rows(g,epoch,limit):
    b=chess.Board(g['start'])
    choices=[j for j in range(7,len(g['moves'])) if (j%2==0)==(b.turn==g['color'])]
    if len(choices)>limit:
        rng=random.Random(f"{g['id']}:{epoch}")
        edges=np.linspace(0,len(choices),num=limit+1,dtype=int)
        choices=[choices[rng.randrange(edges[i],edges[i+1])] for i in range(limit)]
    plies=set(choices);rows=[]
    for ply,uci in enumerate(g['moves']):
        m=chess.Move.from_uci(uci)
        if ply in plies and b.legal_moves.count()>2:
            legal,p,book=ENG.probabilities(b)
            if not book:rows.append((position_key(b.fen()),g['source'],int(g['day']),g['draw'],
                       np.log(np.maximum(p,1e-14)),design(b,legal),legal.index(m)))
        b.push(m)
    return rows
def evaluate_rows(pool,games,epoch,limit):
    for block in range(0,len(games),12):
        yield from pool.starmap(board_rows,[(g,epoch,limit) for g in games[block:block+12]])
def update_batch(w,steps,rows,source_counts):
    if not rows:return w,steps
    n=len(rows);k=len(PROFILES);m=max(len(r[4]) for r in rows)
    prior=np.full((n,m),-1e6);X=np.zeros((n,m,WIDTH));y=np.zeros(n,dtype=int)
    gw=np.ones((n,k))
    for i,(_,src,date,draw,l,x,j) in enumerate(rows):
        prior[i,:len(l)]=l;X[i,:len(l),:]=x;y[i]=j
        balanced=(sum(source_counts.values())/(2*source_counts[src]))**.55
        recency=math.exp(-max(0,739969-date)/900)
        gw[i]=[1,balanced,max(.35,recency)*balanced,1,1 if draw else 1.28,balanced**.5]
    shift=X @ w.T
    logits=prior[:,:,None]+np.clip(shift,-CAP,CAP)
    p=np.exp(logits-logits.max(axis=1,keepdims=True))
    p/=p.sum(axis=1,keepdims=True)
    p[np.arange(n),y,:]-=1
    grad=np.einsum('nmk,nmd->kd',p*(np.abs(shift)<CAP)*gw[:,None,:],X)/gw.sum(axis=0)[:,None]
    new=np.array(w)
    for i,(_,lr,pen) in enumerate(PROFILES):
        rate=lr/(1+.012*steps)**.42
        new[i]=np.clip(w[i]-rate*(grad[i]+pen*w[i]),-1.3,1.3)
    return new,steps+1
def evaluate(rows,weights):
    choices={}
    for i, key in enumerate(('5.1.1',)+tuple(p[0] for p in PROFILES)):
        totals=collections.defaultdict(lambda:[0,0,0.0])
        w=(np.zeros(WIDTH) if i==0 else weights[i-1])
        for fp,src,day,draw,base,x,y in rows:
            z=base+np.clip(x@w,-CAP,CAP)
            logp=z[y]-float(np.log(np.exp(z-z.max()).sum())+z.max())
            for group in ('all',src):
                v=totals[group];v[0]+=1;v[1]+=int(int(np.argmax(z))==y);v[2]-=logp
        choices[key]={src:{'positions':v[0],'correct':v[1],'log_loss':v[2]/max(1,v[0])} for src,v in totals.items()}
    return choices
def uniq(groups,excluded=()):
    seen=set(excluded);result=[]
    for group in groups:
        for r in group:
            if r[0] not in seen:result.append(r);seen.add(r[0])
    return result,seen

def train(target,workers):
    if target!=22500:raise ValueError('Only the ten-minute continuation is supported')
    tr,val,test,ingest,fp=parse()
    sfile=D/'state_10m.json'
    parent_file=D.parent/'data/nk_martin/style-v2/personal_extra_6h05_v1.json'
    if sfile.exists():
        s=json.loads(sfile.read_text())
    else:
        s=json.loads((D/'checkpoint_6h05.json').read_text())
        active=json.loads(parent_file.read_text())
        assert s['state']=='complete' and s['seconds']==active['elapsed_seconds']==21900
        assert active['candidate']=='balanced' and s['fingerprint']==active['dataset_fingerprint']
        s['weights'][1]=active['weights']
        s.update(state='training',origin_seconds=21900,origin_positions=s['seen_positions'],target=22500)
    if s.get('state')=='complete':return
    if s['fingerprint']!=fp:raise ValueError('Corpus fingerprint changed; refusal to mix datasets')
    s['target']=target
    model=Path(ENG_MODEL_PATH())
    addon=model.with_name('personal_extra_v1.json')
    assert hashlib.sha256(model.read_bytes()).hexdigest()==BASE
    assert hashlib.sha256(addon.read_bytes()).hexdigest()==NEW
    base_elapsed=s['seconds']; start=time.monotonic()
    print(json.dumps({'resumed_from':base_elapsed,'inventory':ingest,'fingerprint':fp}),flush=True)
    def checkpoint(status):
        s.update(state=status,seconds=min(target,base_elapsed+time.monotonic()-start),
                 updated_utc=time.strftime('%FT%TZ',time.gmtime()))
        write(sfile,s)
    census=collections.Counter(g['source'] for g in tr)
    s.update(state='preparing-holdouts',updated_utc=time.strftime('%FT%TZ',time.gmtime()));write(sfile,s)
    with multiprocessing.get_context('spawn').Pool(workers,initializer=worker_init) as pool:
        # Keep held-out moves out of fitting, even if a position repeats across games.
        observed=uniq(evaluate_rows(pool,val,0,12))
        val_rows, val_ids=observed
        test_rows,test_ids=uniq(evaluate_rows(pool,test,0,12),val_ids)
        forbidden=val_ids|test_ids
        start=time.monotonic()  # No time spent preparing data is billed as training.
        checkpoint('training')
        holdout_count=len(test_rows)
        assert min(len(val_rows),holdout_count)>100,(len(val_rows),holdout_count)
        print('Reserved positions',len(val_rows),holdout_count,flush=True)
        best=s.get('best_valid_loss',float('inf'))
        best_name=s.get('best_name',PROFILES[0][0])
        best_w=s.get('best_weights',s['weights'][0])
        last_eval=s['seconds']-600
        while s['seconds']<target:
            epoch=s['epoch']; order=list(tr);random.Random(20261219+epoch).shuffle(order)
            subset=order[s['cursor']:s['cursor']+14]
            limit=(16,22,28,34,40)[epoch%5]
            batch=pool.starmap(board_rows,[(g,epoch,limit) for g in subset])
            nrows,_=uniq(batch,forbidden)
            w,steps=update_batch(np.asarray(s['weights']),s['steps'],nrows,census)
            s['weights']=w.tolist();s['steps']=steps;s['seen_positions']+=len(nrows)
            s['cursor']+=len(subset)
            if s['cursor']>=len(order):s['epoch']+=1;s['cursor']=0
            if base_elapsed+time.monotonic()-start-last_eval>=600 or s['cursor']==0:
                val_metrics=evaluate(val_rows,w)
                def score(k):return np.mean([v['log_loss'] for src,v in val_metrics[k].items() if src!='all'])
                name=min((p[0] for p in PROFILES),key=score)
                if score(name)<best:
                    best=score(name);best_name=name;best_w=w[[p[0] for p in PROFILES].index(name)].tolist()
                s.update(best_valid_loss=float(best),best_name=best_name,best_weights=best_w,validation=val_metrics)
                last_eval=base_elapsed+time.monotonic()-start
                print('checkpoint',round(last_eval),s['epoch'],s['seen_positions'],best_name,round(best,5),flush=True)
            checkpoint('training')
        w=np.asarray(s['weights'])
        assert target==22500 and s['origin_seconds']==21900
        parent=json.loads(parent_file.read_text())
        assert parent['elapsed_seconds']==21900 and parent['dataset_fingerprint']==fp
        fixed=np.tile(np.asarray(parent['weights']),(len(PROFILES),1))
        before=evaluate(test_rows,fixed)['balanced']
        after=evaluate(test_rows,w)['balanced']
        assert not np.array_equal(w[1],fixed[1]), 'No training update'
        final={'id':'personal-extra-6h15-v1','additional_seconds':600,
               'additional_positions':s['seen_positions']-s['origin_positions'],
               'parent_candidate':parent['id'],'base_model_sha256':BASE,'base_adjustment_sha256':NEW,
               'weights':w[1].tolist(),'candidate':'balanced','elapsed_seconds':target,
               'seen_positions':s['seen_positions'],'epochs_finished':s['epoch'],'inventory':ingest,
               'dataset_fingerprint':fp,'held_out':{'5.1.5-unfiltered':before,'candidate':after},
               'width':WIDTH,'max_log_shift':CAP}
        write(D/'candidate_6h15.json',final)
        checkpoint('complete')
        print('FINAL',json.dumps(final),flush=True)
def ENG_MODEL_PATH():
    from engine.training_baseline_511 import ACTIVE
    return ACTIVE

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--seconds',type=int,default=22500);ap.add_argument('--workers',type=int,default=4)
    a=ap.parse_args();train(a.seconds,a.workers)
