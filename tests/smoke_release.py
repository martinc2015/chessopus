import chess,json,numpy as np,time,threading,urllib.request
from engine.personal import PersonalEngine
from werkzeug.serving import make_server
from app import app, APP_VERSION
e=PersonalEngine(seed=19)
b=chess.Board('r4r2/2p1qpk1/2np1pp1/pB5P/4P1Q1/2P1P3/PP6/R4RK1 b - - 0 20')
moves,probs,book=e.probabilities(b)
assert not book and np.isclose(sum(probs),1)
bad=moves.index(chess.Move.from_uci('c6d4'))
def forced(population,weights=None,*,cum_weights=None,k=1):
    opts=list(population)
    if bad in opts and (weights is None or list(weights)[opts.index(bad)]>0):
        return [bad]
    return [opts[0] if weights is None else max(zip(opts,weights),key=lambda x:x[1])[0]]
e.rng.choices=forced
m=e.choose_move(b).move
assert m in b.legal_moves and m!=moves[bad]
srv=make_server('127.0.0.1',0,app,threaded=True)
threading.Thread(target=srv.serve_forever,daemon=True).start()
origin='http://127.0.0.1:'+str(srv.server_port)
def req(path,data=None,raw=False):
    request=urllib.request.Request(origin+path,data=None if data is None else json.dumps(data).encode(),headers={'Content-Type':'application/json'})
    with urllib.request.urlopen(request,timeout=12) as res:
        return res.read() if raw else json.load(res)
def ready(white):
    for _ in range(300):
        d=req('/api/game')
        assert d['status']!='engine_error'
        if chess.Board(d['fen']).turn==white:return d
        time.sleep(.075)
    raise RuntimeError('Engine did not reply')
try:
    meta=req('/api/clone')
    stamp=meta.pop('build')
    assert stamp['version']==APP_VERSION
    assert meta=={'application':'ChessOpus','version':APP_VERSION,'endgame_profile':'queen-endgame-v1','player':'nk_martin','model_sha256':'c109279b12b8c43acf6ff07c3a6f403367a20b32a149b99bc6fe44b11db8bd63','style_adjustment':'personal-extra-v1','style_adjustment_4h':'personal-extra-4h-v1','style_adjustment_6h':'personal-extra-6h-v1','style_adjustment_6h05':'personal-extra-6h05-v1','style_adjustment_6h15':'personal-extra-6h15-v1'},meta
    assert ('v'+APP_VERSION).encode() in req('/',raw=True)
    for color,mins in [('white',5),('black',10)]:
        req('/api/game/reset',{'color':color,'minutes':mins})
        d=ready(color=='white')
        assert d['clock']['minutes']==mins,d
        old=chess.Board(d['fen'])
        move=next(iter(old.legal_moves))
        req('/api/game/move',{'uci':move.uci(),'fen':d['fen'],'game_id':d['clock']['game_id']})
        d2=ready(color=='white')
        assert d2['fen']!=d['fen']
    print('LOCAL-HTTP-OK',APP_VERSION,'5/10 minutes, tactical',m,flush=True)
finally:
    srv.shutdown()