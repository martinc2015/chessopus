"""Fit a small endgame preference model from Chess.com and Lichess PGNs."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import chess.pgn
import numpy as np

from engine.queen_endgame import FEATURES, eligible, features


def corpus(root, player):
    rows = {'train': [], 'test': []}
    inventory = collections.Counter()
    seen = set()
    touched = collections.defaultdict(set)
    for source in ['chesscom','lichess']:
        for path in sorted((root / source).glob('*.pgn')):
            with path.open(encoding='utf-8-sig',errors='replace') as stream:
                while (g := chess.pgn.read_game(stream)) is not None:
                    names = [g.headers.get(k,'').casefold() for k in ['White','Black']]
                    if player not in names or g.errors:
                        continue
                    side = names[0] == player
                    if g.headers.get('Result') != ('1-0' if side else '0-1'):
                        continue
                    moves = list(g.mainline_moves())
                    key = hashlib.sha256((' '.join(m.uci() for m in moves)).encode()).digest()
                    if key in seen:
                        continue
                    seen.add(key)
                    split = 'test' if key[0] < 60 else 'train'
                    b = g.board()
                    if b.uci_variant != 'chess' or b.chess960:
                        continue
                    for m in moves:
                        if b.turn == side and eligible(b):
                            legal = list(b.legal_moves)
                            if len(legal) > 1:
                                x = np.asarray([features(b, v) for v in legal], dtype=np.float64)
                                rows[split].append((x,legal.index(m)))
                                inventory[f'{source}_{split}_positions'] += 1
                                touched[(source,split)].add(key)
                        b.push(m)
    inventory.update({f'{s}_{fold}_games':len(keys) for (s,fold),keys in touched.items()})
    return rows, dict(inventory)


def nll(weights, pairs):
    loss=0.0
    for x,y in pairs:
        logits=x @ weights
        loss+=float(np.logaddexp.reduce(logits)-logits[y])
    return loss / len(pairs)


def fit(rows):
    w=np.zeros(len(FEATURES))
    m=w.copy(); v=w.copy()
    for t in range(1,241):
        g=0.04*w
        for x,y in rows:
            logits=x@w
            p=np.exp(logits-logits.max())
            g+=(p@x/p.sum()-x[y])/len(rows)
        m=.9*m+.1*g
        v=.999*v+.001*g*g
        w-=.025*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
    return w


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--corpus', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--player', default='nk_martin')
    a=ap.parse_args()
    rows, inv=corpus(a.corpus,a.player.casefold())
    assert len(rows['train'])>=40 and len(rows['test'])>=10, inv
    w=fit(rows['train'])
    record={'id':'queen-endgame-v1','features':list(FEATURES),'weights':w.tolist(),
            'inventory':inv,'reserved':{'uniform_nll':nll(np.zeros(len(FEATURES)),rows['test']),
                                        'trained_nll':nll(w,rows['test'])}}
    a.output.write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in record.items() if k!='weights'},indent=2))


if __name__=='__main__':
    main()
