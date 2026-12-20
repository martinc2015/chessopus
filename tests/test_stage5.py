import sqlite3
import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np

from history.stage5 import assessment, policy, run, simulate


class Stage5Tests(unittest.TestCase):
    def test_schedule_balances_side_and_opponent(self):
        starts = {str(i): [{"phase": i}] for i in range(3)}
        total = dict(directo=0, historical=0, stockfish=0)
        from collections import Counter
        elo_counts = Counter()
        for block in range(2500):
            tasks = [simulate.spec(20*block+i, starts) for i in range(20)]
            for left, right in zip(tasks[::2],tasks[1::2]):
                self.assertEqual(left[:3], right[:3])
                self.assertEqual(left[3:5], right[3:5][::-1])
                self.assertEqual(left[-1], right[-1])
            self.assertEqual(tasks[12][:3], tasks[14][:3])
            self.assertEqual(tasks[16][:3], tasks[18][:3])
            for _, opponent, elo, _, _, _ in tasks:
                total[opponent if opponent in ("directo","stockfish") else "historical"] += 1
                if elo:
                    elo_counts[elo] += 1
        self.assertEqual(total,dict(directo=30_000,historical=10_000,stockfish=10_000))
        self.assertEqual(set(elo_counts.values()), {2500})

    def test_risk_mass_and_repertoire_are_preserved(self):
        board = chess.Board("6k1/5ppp/8/3p4/3P4/4KP2/6PP/8 w - - 0 47")
        moves = list(board.legal_moves)
        p = np.ones(len(moves))/len(moves)
        losses = np.zeros(len(moves))
        losses[0] = 130
        self.assertIsNone(policy.residual_design(board,moves,p,True,{"loss":losses}))
        self.assertIsNone(policy.residual_design(chess.Board(),moves,p,False,{"loss":losses}))
        design = policy.residual_design(board,moves,p,False,{"loss":losses})
        result = policy.tilt(p,design,np.linspace(-.05,.05,policy.WIDTH))
        self.assertEqual(result[0],p[0])
        self.assertAlmostEqual(result.sum(),1)
        self.assertTrue(np.all(result >= 0))

    def test_checkpoint_refuses_a_different_manifest(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        simulate.schema(db,dict(target=50_000,test="fixture"))
        simulate.schema(db,dict(target=50_000,test="fixture"))
        with self.assertRaises(ValueError):
            simulate.schema(db,dict(target=50_001,test="fixture"))

    def test_frozen_starts_compare_after_json_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "starts.json"
            run.freeze(path, {"1": [{"material": ("bn", "equal", 4)}]})
            run.freeze(path, {"1": [{"material": ("bn", "equal", 4)}]})
            with self.assertRaises(ValueError):
                run.freeze(path, {"1": [{"material": ("bn", "ahead", 4)}]})

    def test_paired_gates_fail_without_improvement(self):
        base = np.array([.35,.45,.65,1.7])
        neutral = assessment.summarize([({"all":[base,base,1]}, {}) for _ in range(60)])
        self.assertFalse(assessment.gate(neutral))
        gain = base + [.01,0,0,-.02]
        improved = assessment.summarize([({"all":[base,gain,1]}, {}) for _ in range(60)])
        self.assertTrue(assessment.gate(improved))

    def test_holdout_filters_overlap_variants_dates_and_duplicates(self):
        item = dict(url="https://www.chess.com/game/live/22",end_time=200,rules="chess",
                    white={"username":"nk_martin"},black={"username":"other"},
                    pgn='[Result "1-0"]\n\n1. e4 e5 2. Nf3 1-0')
        old = dict(item,url="https://www.chess.com/game/live/11",end_time=100)
        variant = dict(item,url="https://www.chess.com/game/live/33",rules="chess960")
        other = dict(item,url="https://www.chess.com/game/live/44")
        selected = assessment.eligible_holdout([item,item,old,variant,other],{"44"},100)
        self.assertEqual([g["id"] for g in selected],["22"])
