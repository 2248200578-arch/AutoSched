"""Run reproducible GA vs random-search experiments and save report metrics."""
from __future__ import annotations

import csv
import json
import platform
import statistics
from dataclasses import asdict
from pathlib import Path

from autosched import GeneticAlgorithm, TimetablingProblem, random_search, result_summary, write_timetable

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
RUNS = 30
SEEDS = list(range(101, 101 + RUNS))


def aggregate(results):
    costs = [r.best_score.cost for r in results]
    hard = [r.best_score.hard for r in results]
    soft = [r.best_score.soft for r in results]
    runtimes = [r.runtime_seconds for r in results]
    return {
        "runs": len(results),
        "feasible_runs": sum(value == 0 for value in hard),
        "success_rate_percent": 100.0 * sum(value == 0 for value in hard) / len(results),
        "mean_best_cost": statistics.mean(costs),
        "median_best_cost": statistics.median(costs),
        "min_best_cost": min(costs),
        "max_best_cost": max(costs),
        "mean_final_hard_violations": statistics.mean(hard),
        "median_final_hard_violations": statistics.median(hard),
        "mean_soft_penalty_feasible_runs": statistics.mean([s for s, h in zip(soft, hard) if h == 0]) if any(h == 0 for h in hard) else None,
        "mean_runtime_seconds": statistics.mean(runtimes),
        "median_runtime_seconds": statistics.median(runtimes),
        "min_runtime_seconds": min(runtimes),
        "max_runtime_seconds": max(runtimes),
    }


def downsample_history(result, points: int) -> list[float]:
    """Best-so-far cost after equally sized evaluation blocks."""
    block = max(1, len(result.history) // points)
    return [min(result.history[start:start + block]) for start in range(0, len(result.history), block)][:points]


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    problem = TimetablingProblem()
    ga = GeneticAlgorithm(problem)
    ga_results = []
    random_results = []
    for index, seed in enumerate(SEEDS, start=1):
        ga_results.append(ga.run(seed))
        random_results.append(random_search(problem, seed, ga.evaluation_budget))
        print(f"Run {index:02d}/{RUNS}: GA hard={ga_results[-1].best_score.hard}, "
              f"cost={ga_results[-1].best_score.cost:.2f}; random hard={random_results[-1].best_score.hard}")

    feasible = [r for r in ga_results if r.best_score.hard == 0]
    representative = min(feasible or ga_results, key=lambda r: (r.best_score.cost, r.runtime_seconds))
    write_timetable(OUTPUT / "best_timetable.csv", problem, representative.best_chromosome)

    ga_history = [statistics.mean(values) for values in zip(*(r.history for r in ga_results))]
    ga_hard_history = [statistics.mean(values) for values in zip(*(r.hard_history for r in ga_results))]
    random_histories = [downsample_history(r, len(ga_history)) for r in random_results]
    random_history = [statistics.mean(values) for values in zip(*random_histories)]
    with (OUTPUT / "convergence.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["generation", "ga_mean_best_cost", "ga_mean_hard_violations", "random_mean_best_cost"])
        for generation, values in enumerate(zip(ga_history, ga_hard_history, random_history)):
            writer.writerow([generation, *values])

    with (OUTPUT / "run_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "seed", "evaluations", "runtime_seconds", "initial_hard", "final_hard", "final_soft", "final_cost"])
        for method, results in (("GA", ga_results), ("Random search", random_results)):
            for r in results:
                writer.writerow([method, r.seed, r.evaluations, r.runtime_seconds, r.initial_score.hard,
                                 r.best_score.hard, r.best_score.soft, r.best_score.cost])

    payload = {
        "project": "AutoSched",
        "experiment_date": "2026-12-07",
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor() or "Not reported by Python platform module",
        },
        "dataset": {
            "status": "Synthetic teaching instance created for this project; not a real university dataset",
            "events": len(problem.events), "rooms": len(problem.rooms),
            "days": 5, "periods_per_day": 4, "timeslots": problem.slot_count,
            "student_groups": len({e.group for e in problem.events}),
            "lecturers": len({e.lecturer for e in problem.events}),
            "search_space_exact": problem.gene_count ** len(problem.events),
            "search_space_scientific": f"{problem.gene_count ** len(problem.events):.6e}",
        },
        "configuration": {
            "population_size": ga.population_size, "generations": ga.generations,
            "evaluation_budget_per_run": ga.evaluation_budget,
            "crossover_rate": ga.crossover_rate, "mutation_rate_per_gene": ga.mutation_rate,
            "tournament_size": ga.tournament_size, "elitism": ga.elitism,
            "hard_constraint_weight": problem.hard_weight,
            "seeds": SEEDS,
        },
        "ga": aggregate(ga_results),
        "random_search": aggregate(random_results),
        "representative_run": result_summary(representative),
        "representative_chromosome": representative.best_chromosome,
        "representative_history": representative.history,
        "representative_hard_history": representative.hard_history,
        "representative_soft_history": representative.soft_history,
        "individual_runs": {
            "ga": [result_summary(r) for r in ga_results],
            "random_search": [result_summary(r) for r in random_results],
        },
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({"ga": payload["ga"], "random_search": payload["random_search"],
                      "representative": payload["representative_run"]}, indent=2))


if __name__ == "__main__":
    main()
