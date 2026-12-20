"""Segunda ronda de la etapa 2: combinaciones sobre el mejor modelo validado.

Prueba interacciones no exploradas en la primera ronda (regularizacion de
habitos x momento/singleton/blends, CatBoost depth10 y ensamble con la
regularizacion ganadora). Aceptacion identica: solo calibracion para ajustar,
validacion reservada para decidir, sin tocar fold-C hasta el cierre.
"""

import copy
import zipfile
from types import SimpleNamespace

from engine.personal import PersonalEngine
from . import cycles as C
from .archive import atomic_write, digest
from .orchestrator import (
    CAND,
    Ensemble,
    Orchestrator,
    accepted,
    build_zip,
    eval_engine,
    fit_habits_param,
    model_bytes,
    refit_layers,
)


def main():
    orch = Orchestrator(budget_hours=48, sim_total=10000)
    best_engine = PersonalEngine(orch.best_path)
    print("base:", orch.best_name, orch.best_metrics["all"], flush=True)

    def evaluate_and_maybe_accept(name, engine, policy, payloads):
        if name in orch.state["done"]:
            print("ya hecho", name, flush=True)
            return
        metrics = eval_engine(orch.val, engine)
        ok = accepted(metrics, orch.best_metrics)
        record = dict(
            name=name, kind="round2",
            mean_p=metrics["all"]["mean_p"], top1=metrics["all"]["top1"],
            unseen={p: metrics.get(f"unseen_{p}", {}).get("mean_p")
                    for p in ("opening", "middle", "ending")},
            accepted=bool(ok))
        if ok:
            payload = build_zip(payloads, policy)
            path = CAND / f"{name}.zip"
            atomic_write(path, payload)
            atomic_write(CAND / "best.zip", payload)
            orch.best_metrics = metrics
            orch.best_path = str(path)
            orch.best_name = name
            record["sha256"] = digest(payload)
            try:
                orch.mini_sims(path)
            except Exception as exc:
                orch.state["errors"].append(dict(name=name + ":mini", error=str(exc)))
            orch.error_analysis(engine)
        orch.state["done"].append(name)
        orch.log(record)

    def habit_variant(name, **kw):
        ns = SimpleNamespace(model=best_engine.model,
                             policy=copy.deepcopy(best_engine.policy))
        w = fit_habits_param(ns, orch.cal, **kw)
        policy = copy.deepcopy(best_engine.policy)
        policy["habit_weights"] = w
        engine = SimpleNamespace(model=best_engine.model, policy=policy)
        evaluate_and_maybe_accept(name, engine, policy, [orch._v3_model_bytes()])

    habit_variant("r2_reg0001_singleton", reg=0.001, include_singleton=True)
    habit_variant("r2_reg0001_moment100", reg=0.001, moment_w=100.0)
    habit_variant("r2_reg0001_moment10", reg=0.001, moment_w=10.0)
    habit_variant("r2_reg0001_top0", reg=0.001, top1_w=0.0)
    habit_variant("r2_reg00003", reg=0.0003)
    habit_variant("r2_reg0003", reg=0.003)

    from .cycle1 import mean_p_subset

    scores = {}
    for beta in (0.5, 1.0, 2.0, 4.0, 8.0):
        probs = C.stack_probs(orch.cal, best_engine, best_engine.policy["habits"],
                              best_engine.policy["habit_weights"], extended=True,
                              singleton_beta=beta)
        scores[beta] = mean_p_subset((orch.cal, probs), "singleton")[0]
    beta = max(scores, key=lambda b: scores[b] or -1)
    policy = copy.deepcopy(best_engine.policy)
    policy["singleton_beta"] = beta
    with zipfile.ZipFile(orch.best_path) as z:
        payloads = [z.read("model.cbm")]
    evaluate_and_maybe_accept(
        "r2_best_singletonbeta",
        SimpleNamespace(model=best_engine.model, policy=policy), policy, payloads)

    model = orch.retrain(depth=10)
    ns, policy = refit_layers(model, orch.cal, reg=0.001)
    evaluate_and_maybe_accept("r2_depth10_reg0001", ns, policy, [model_bytes(model)])

    models = [orch.retrain(seed=s) for s in (42, 7, 123)]
    ns, policy = refit_layers(Ensemble(models), orch.cal, reg=0.001)
    evaluate_and_maybe_accept("r2_ensemble_reg0001", ns, policy,
                              [model_bytes(m) for m in models])

    orch.save()
    print("best final:", orch.best_name, orch.best_metrics["all"], flush=True)


if __name__ == "__main__":
    main()
