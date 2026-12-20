"""Piloto de ranking neuronal pequeño con pérdida por grupo legal."""

import time

import numpy as np

from history.archive import write_json
from . import OUT
from .data import arrays, ledger, read_games, repertoire, windows
from .evaluate import candidate_probabilities, labels, report
from .model import Candidate, PROFILES, calibration_matrix, grouped_softmax, learn_weights


class Neural:
    def __init__(self, width, columns, mean, scale, seed=31291):
        rng = np.random.default_rng(seed)
        self.in_weight = rng.normal(0, 1 / np.sqrt(columns), (columns, width)).astype(np.float32)
        self.out_weight = rng.normal(0, 1 / np.sqrt(width), width).astype(np.float32)
        self.bias = np.zeros(width, dtype=np.float32)
        self.mean, self.scale = mean, scale

    def forward(self, rows):
        x = np.clip((rows.astype(np.float32) - self.mean) / self.scale, -10, 10)
        hidden = np.tanh(x @ self.in_weight + self.bias)
        return x, hidden, hidden @ self.out_weight

    def predict(self, rows, **unused):
        return self.forward(rows)[2]


def fit(data, width, half, epochs=14):
    rng = np.random.default_rng(31125)
    x, lengths = data["rows"], data["sizes"]
    starts = np.r_[0, lengths.cumsum()[:-1]]
    sample = x[::11].astype(np.float32)
    network = Neural(width, x.shape[1], sample.mean(0), np.maximum(0.1, sample.std(0)))
    params = [network.in_weight, network.bias, network.out_weight]
    first, second = [np.zeros_like(w) for w in params], [np.zeros_like(w) for w in params]
    weight = np.maximum(0.015, np.exp2((data["dates"] - data["dates"].max()) / (half * 86400)))
    step = 0
    for epoch in range(epochs):
        groups = rng.permutation(len(lengths))
        for batch in np.array_split(groups, max(1, len(groups)//512)):
            sizes = lengths[batch]
            offsets = np.repeat(np.r_[0, sizes.cumsum()[:-1]], sizes)
            indices = np.arange(int(sizes.sum())) - offsets + np.repeat(starts[batch], sizes)
            actual = np.r_[0, sizes.cumsum()[:-1]] + data["chosen"][batch]
            values, hidden, scores = network.forward(x[indices])
            error = grouped_softmax(scores, sizes)
            error[actual] -= 1
            error *= np.repeat(weight[batch], sizes).astype(np.float32) / weight[batch].sum()
            hidden_error = (1 - hidden**2) * error[:, None] * network.out_weight
            grads = [values.T @ hidden_error, hidden_error.sum(axis=0), hidden.T @ error]
            step += 1
            for w, m, v, grad in zip(params, first, second, grads):
                grad += .0003 * w
                m *= .9
                m += .1 * grad
                v *= .999
                v += .001 * grad**2
                w -= .002 * (m / (1-.9**step)) / (np.sqrt(v / (1-.999**step)) + 1e-8)
        if epoch % 4 == 3:
            print(f"Neuronal {width}, semivida {half}, época {epoch+1}/{epochs}", flush=True)
    return network


def main():
    ledger_rows = ledger()
    for fold in windows(ledger_rows):
        out = OUT / f"pilot-neural-{fold['index']}.json"
        if out.is_file():
            continue
        train, cal, selection = (read_games(ledger_rows, fold[part]) for part in ("train", "calibration", "selection"))
        data = arrays(train)
        c, s = arrays(cal, True), arrays(selection, True)
        book = repertoire(train, 90)
        bucket_labels = list(labels(selection, book))
        attempts = []
        for width, half in ((24, 90), (48, 90), (48, 45)):
            began = time.monotonic()
            network = fit(data, width, half)
            raw_cal, raw_selection = network.predict(c["rows"]), network.predict(s["rows"])
            for name in ("raw", "stockfish", "specialized", "behavior"):
                profile = PROFILES[name]
                matrix, moments = calibration_matrix(raw_cal, c["rows"], c["sizes"], profile, c["loss"], c["tactical"])
                weights = learn_weights(matrix, c["sizes"], c["chosen"], moments, profile["moments"])
                candidate = Candidate([network], {"rich": True}, profile, weights, book)
                p = candidate_probabilities(candidate, s, raw_selection)
                metrics, _ = report(p, selection, s, book, bucket_labels)
                attempts.append(dict(width=width, half=half, profile=name, all=metrics["all"],
                    phases={k: metrics[k] for k in ("opening", "middle", "ending")},
                    elapsed_s=time.monotonic()-began))
            print(f"Ventana {fold['index']}, {width}×{half}, mejor Top-1 "
                f"{max(x['all']['top1'] for x in attempts):.5f}", flush=True)
        write_json(out, dict(fold=fold, scope="selection_only", attempts=attempts))


if __name__ == "__main__":
    main()
