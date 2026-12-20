"""Entrenamiento y comparación cronológica de las políticas personales."""
import io, json, math, os, pickle, random, sqlite3, zipfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import chess
import numpy as np
from scipy.optimize import minimize
from engine.habits import motifs, design
from engine.personal import PersonalEngine, position_key
from .dataset import decisions
from .archive import atomic_write, digest, write_json
from .importer import ROOT

BASE = ROOT / "style-v2"
OUT = BASE / "recent"
OUT.mkdir(exist_ok=True)
OLD = BASE / "previous.zip"
SPLIT = json.loads((ROOT/"splits.json").read_bytes())
historical = SPLIT["validation"]
previous_audit = set(json.loads((BASE/"comparison.json").read_bytes())["games"])
validation = [i for i in historical[-130:] if i not in previous_audit]
SPLIT = dict(train=SPLIT["train"]+SPLIT["calibration"]+historical[:-195],
             calibration=historical[-195:-130], validation=validation)



def learn():
    with sqlite3.connect(ROOT/"history.sqlite3") as db:
        dates = dict(db.execute("select id,end_time from games"))
        last = max(dates[i] for i in SPLIT["train"])
        seen, played = defaultdict(float), defaultdict(float)
        book = defaultdict(lambda: defaultdict(float))
        counts = defaultdict(lambda: defaultdict(int))
        for i in SPLIT["train"]:
            w = max(.015, 2**((dates[i]-last)/(90*86400)))
            for fen, actual, _ in decisions(db,i):
                board = chess.Board(fen)
                book[position_key(fen)][actual] += w
                counts[position_key(fen)][actual] += 1
                moves = list(board.legal_moves)
                for move, keys in zip(moves,motifs(board,moves)):
                    for k in keys:
                        seen[k] += w / len(moves)
                        if move.uci()==actual:
                            played[k] += w
    prefs = {k:math.log((played[k]+3)/(n+3)) for k,n in seen.items() if n>=.25}
    write_json(OUT/"preferences.json",dict(habits=prefs,recent_book=book,positions=counts))


@lru_cache(None)
def resources():
    return PersonalEngine(OLD), json.loads((OUT/"preferences.json").read_bytes())


def extract(task):
    ident, group = task
    path = OUT/"cache"/(ident+".pkl")
    if path.exists(): return
    clone, pref = resources()
    records=[]
    with sqlite3.connect(ROOT/"history.sqlite3") as db:
        rows=list(decisions(db,ident))
    for fen, actual, prev in rows:
        board=chess.Board(fen)
        # La decisiÃ³n de recapturar depende de la jugada precedente.
        previous = chess.Move.from_uci(prev) if prev else None
        key=position_key(fen)
        seen=clone.policy["positions"].get(key,{})
        trace={}
        moves,p,book=clone.probabilities(board,trace=trace,previous=previous)
        a=moves.index(chess.Move.from_uci(actual))
        seen=pref["positions"].get(key,{})
        if sum(seen.values())>=2:
            w=pref["recent_book"][key]
            new=np.array([w.get(m.uci(),0) for m in moves])
            records.append(("book",a,p,new/new.sum()))
        else:
            X=design(**trace,board=board,moves=moves,prefs=pref["habits"])
            loss=trace["loss"]
            kind=("forced" if len(moves)==1 else "singleton" if seen else
                  "choice" if sum(loss<=50)>=2 else "only_good")
            counts=np.array([seen.get(m.uci(),0) for m in moves])
            records.append((kind,a,p,X.astype("float32"),loss,counts,board.fullmove_number))
    atomic_write(path,pickle.dumps(records))


def load(ids):
    return [pickle.loads((OUT/"cache"/(i+".pkl")).read_bytes()) for i in ids]


def fit(records):
    rec=[r for game in records for r in game if r[0] in ("choice","only_good")]
    X=np.concatenate([r[3] for r in rec]).astype(float)
    sizes=np.array([len(r[2]) for r in rec])
    ix=np.r_[0,sizes.cumsum()[:-1]]
    chosen=ix+[r[1] for r in rec]
    prior=np.zeros(X.shape[1]); prior[0]=1
    losses=np.concatenate([r[4] for r in rec])
    style=np.column_stack((losses>=100,losses>=200,np.minimum(losses,500)/500,X[:,6:]))
    def objective(w):
        logits=X@w
        e=np.exp(logits-np.repeat(np.maximum.reduceat(logits,ix),sizes))
        p=e/np.repeat(np.add.reduceat(e,ix),sizes)
        gap=p@style/len(rec)-style[chosen].mean(axis=0)
        return -np.log(np.maximum(p[chosen],1e-50)).mean() - 4*p[chosen].mean()+30*sum(gap**2)+.012*sum((w-prior)**2)
    fits=[]
    for dims in (3,len(prior)):
        opt=minimize(objective,prior,method="L-BFGS-B",bounds=[(.5,2.8),(.05,2),(-2,2)]+[(-2,2) if j<dims else (0,0) for j in range(3,len(prior))])
        if not opt.success: raise RuntimeError(opt.message)
        fits.append((float(opt.fun),opt.x.tolist()))
    return fits


def evaluate(games,w):
    groups=defaultdict(list)
    profiles=[]
    for game in games:
        for r in game:
            kind,a,p,X=r[:4]
            if kind=="book": new=X
            else:
                logits=X@w
                new=np.exp(logits-logits.max()); new/=new.sum()
                if kind=="singleton": new=(new+r[5])/2
                if kind=="choice":
                    f=np.column_stack((X[:,6:],r[4]>=200))
                    profiles.append([f[a],p@f,new@f])
            obs=[p[a],new[a],float(p.argmax()==a),float(new.argmax()==a)]
            groups[kind].append(obs)
            if kind=="choice" and r[6]>10:
                groups["choice_after_move10"].append(obs)
    return {k:[len(v),*np.mean(v,axis=0).tolist()] for k,v in groups.items()},np.mean(profiles,axis=0).tolist()


def main():
    if not (OUT/"preferences.json").exists(): learn()
    val=SPLIT["validation"]
    write_json(OUT/"splits.json",SPLIT)
    tasks=[(i,"calibration") for i in SPLIT["calibration"]]+[(i,"validation") for i in val]
    with ProcessPoolExecutor(max_workers=8) as pool: list(pool.map(extract,tasks))
    fits=fit(load(SPLIT["calibration"])); w=min(fits)[1]
    validation,profiles=evaluate(load(val),w)
    clone,pref=resources()
    clone.policy.update(pref,habit_weights=w)
    out=io.BytesIO()
    with zipfile.ZipFile(OLD) as old,zipfile.ZipFile(out,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("model.cbm",old.read("model.cbm"))
        z.writestr("policy.json",json.dumps(clone.policy,separators=(",",":")))
    atomic_write(OUT/"candidate.zip",out.getvalue())
    write_json(OUT/"comparison.json",dict(games=val, fits=fits, metrics=validation,
        profile_human_old_new=profiles, old_sha256=digest(OLD.read_bytes()),new_sha256=digest(out.getvalue())))
    print(validation,flush=True)

if __name__=="__main__": main()
