"""Third-layer move descriptors for the 4-hour trial, independent of production."""
import chess
import numpy as np
FEATURES=('capture','victim_value','check','castle','develop','recapture','pawn_push','center',
          'minor','queen','rook','danger','defended','promote','forward','edge')
WIDTH=len(FEATURES)*5
CAP=.72
P=(0,1,3,3,5,9,9)

def design(board, moves):
    material=board.occupied.bit_count()
    phase=2 if material<=12 else 0 if board.fullmove_number<=10 else 1
    color=board.turn; sign=1 if color else -1; home=0 if color else 7
    last=board.peek() if board.move_stack else None
    rows=[]
    for m in moves:
        src,dst=m.from_square,m.to_square
        piece=board.piece_type_at(src)
        cap=board.is_capture(m)
        victim=board.piece_type_at(dst) or int(board.is_en_passant(m))
        f,r=chess.square_file(dst),chess.square_rank(dst)
        vector=[
            float(cap),P[victim]/9,float(board.gives_check(m)),float(board.is_castling(m)),
            float(piece in (2,3) and chess.square_rank(src)==home),
            float(cap and last is not None and last.to_square==dst),
            float(piece==1),float(f in (3,4) and r in (3,4)),float(piece in (2,3)),
            float(piece==5),float(piece==4),float(board.is_attacked_by(not color,dst)),
            float(board.is_attacked_by(color,dst)),float(m.promotion is not None),
            sign*(r-chess.square_rank(src))/7,float(f in (0,7)),
        ]
        rows.append(vector+[v*(phase==j) for j in range(3) for v in vector]+[v*sign for v in vector])
    return np.asarray(rows,dtype=float)

def apply(board,moves,base,weights):
    if len(moves)<2:return np.asarray(base)
    p=np.asarray(base)*np.exp(np.clip(design(board,moves)@np.asarray(weights),-CAP,CAP))
    return p/p.sum()
