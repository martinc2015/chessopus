"""Compara las decisiones difíciles y los hábitos durante partidas completas."""
import json
import sqlite3
import chess
import numpy as np
from engine.habits import flags
from engine.style_features import candidates, phase
from .recent import OUT, BASE, ROOT, load, SPLIT
from .dataset import decisions
from .archive import write_json


def summarize(games):
    rows=[]
    for board,move in games:
        if phase(board)==1 and board.legal_moves.count()>1:
            f=flags(np.asarray(candidates(board,[move],board.peek() if board.move_stack else None)))
            rows.append(f[0])
    return [len(rows),np.mean(rows,axis=0).tolist()]


def history_moves(ids):
    with sqlite3.connect(ROOT/"history.sqlite3") as db:
        for i in ids:
            board=chess.Board()
            for u,own in db.execute("select uci,own from moves where game_id=? order by ply",(i,)):
                move=board.parse_uci(u)
                if own: yield board,move
                board.push(move)


def match_moves(path):
    for g in json.loads(path.read_bytes())["games"]:
        board=chess.Board()
        for u in g["moves"].split():
            move=board.parse_uci(u)
            if g["clone_color"]==chess.COLOR_NAMES[board.turn]: yield board,move
            board.push(move)


def main():
    comp=json.loads((OUT/"comparison.json").read_bytes())
    groups=[]
    w=min(comp["fits"])[1]
    middle=[]
    with sqlite3.connect(ROOT/"history.sqlite3") as db:
        phases=[[phase(chess.Board(fen)) for fen,_,_ in decisions(db,i)] for i in comp["games"]]
        rating=db.execute("select mode,round(avg(rating)),count(*) from games where rated and id in (" + ",".join("?" for _ in SPLIT["calibration"]) + ") group by mode", SPLIT["calibration"]).fetchall()
    for game,stages in zip(load(comp["games"]),phases):
        obs=[]
        for (kind,a,old,*rest), stage in zip(game,stages):
            if kind!="choice": continue
            X,loss,_,_=rest
            v=X@w
            new=np.exp(v-v.max());new/=new.sum()
            if stage==1: middle.append([old[a],new[a],float(old.argmax()==a),float(new.argmax()==a)])
            obs.append([new[a]-old[a],float(loss[new.argmax()]>0),
                        float(loss[a]>0),new[loss>0].sum()])
        if obs: groups.append([len(obs),*np.sum(obs,axis=0)])
    arr=np.array(groups)
    rand=np.random.default_rng(111)
    boot=arr[rand.integers(len(arr),size=(2000,len(arr)))].sum(axis=1)
    stats=dict(calibration_ratings=rating,middle_choice=[len(middle),*np.mean(middle,axis=0).tolist()],paired_game_ci95=np.quantile(boot[:,1]/boot[:,0],[.025,.975]).tolist(),
               sf_disagreement_top1_human_sampled=(arr.sum(axis=0)[2:]/arr[:,0].sum()).tolist(),
               features="check king_zone material_offer capture recapture development passed_pawn doubled_pawn pawn equal_value_capture".split(),
               middle_game_human=summarize(history_moves(comp["games"])))
    for name in ("previous-match","candidate-match"):
        stats[name]=summarize(match_moves((BASE if name=="previous-match" else OUT)/(name+".json")))
    write_json(OUT/"trajectories.json",stats)
if __name__=="__main__": main()
