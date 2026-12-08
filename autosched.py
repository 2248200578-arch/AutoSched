"""AutoSched: a dependency-free genetic algorithm for course timetabling.

The chromosome contains one gene per course event. Each gene encodes a
(timeslot, room) pair. Hard constraints protect feasibility; soft constraints
improve timetable quality. The random-search baseline uses the same evaluator.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
PERIODS = ("09:00–11:00", "11:00–13:00", "14:00–16:00", "16:00–18:00")


@dataclass(frozen=True)
class Room:
    code: str
    capacity: int
    kind: str


@dataclass(frozen=True)
class Event:
    code: str
    title: str
    group: str
    lecturer: str
    students: int
    kind: str


@dataclass
class Score:
    hard: int
    soft: float
    cost: float
    fitness: float
    room_clashes: int
    lecturer_clashes: int
    group_clashes: int
    capacity_violations: int
    room_type_violations: int
    availability_violations: int
    late_classes: int
    overloaded_group_days: int
    overloaded_lecturer_days: int
    seat_waste: float


@dataclass
class RunResult:
    seed: int
    best_chromosome: list[int]
    best_score: Score
    initial_score: Score
    history: list[float]
    hard_history: list[int]
    soft_history: list[float]
    evaluations: int
    runtime_seconds: float


class TimetablingProblem:
    def __init__(self) -> None:
        self.rooms = (
            Room("R101", 70, "lecture"),
            Room("R102", 45, "lecture"),
            Room("L201", 32, "lab"),
            Room("L202", 28, "lab"),
        )
        self.events = (
            Event("AI101", "Introduction to AI", "AI-2A", "Dr Lim", 42, "lecture"),
            Event("CS102", "Programming I", "AI-2A", "Dr Tan", 28, "lab"),
            Event("CS103", "Data Structures", "AI-2A", "Dr Tan", 28, "lab"),
            Event("MA101", "Discrete Mathematics", "AI-2A", "Dr Lim", 42, "lecture"),
            Event("CS201", "Database Systems", "AI-2B", "Dr Tan", 30, "lab"),
            Event("CS202", "Computer Networks", "AI-2B", "Dr Chen", 38, "lecture"),
            Event("CS203", "Operating Systems", "AI-2B", "Dr Chen", 38, "lecture"),
            Event("MA201", "Statistics", "AI-2B", "Dr Lim", 38, "lecture"),
            Event("CS301", "Machine Learning", "AI-3A", "Dr Lim", 30, "lab"),
            Event("CS302", "Computer Vision", "AI-3A", "Dr Chen", 30, "lab"),
            Event("CS303", "Software Engineering", "AI-3A", "Dr Tan", 40, "lecture"),
            Event("BA101", "Business Analytics", "BA-2A", "Dr Wong", 44, "lecture"),
            Event("BA102", "Programming for Business", "BA-2A", "Dr Wong", 26, "lab"),
            Event("BA103", "Information Systems", "BA-2A", "Dr Chen", 44, "lecture"),
            Event("ET101", "Embedded Systems", "ET-2A", "Dr Wong", 24, "lab"),
            Event("ET102", "Control Systems", "ET-2A", "Dr Chen", 35, "lecture"),
            Event("ET103", "Electronics Laboratory", "ET-2A", "Dr Wong", 24, "lab"),
            Event("GE101", "Technical Communication", "GE-1A", "Dr Lim", 60, "lecture"),
            Event("GE102", "Engineering Ethics", "GE-1A", "Dr Tan", 55, "lecture"),
        )
        self.slot_count = len(DAYS) * len(PERIODS)
        self.gene_count = self.slot_count * len(self.rooms)
        self.unavailable = {
            "Dr Lim": {0, 4},
            "Dr Tan": {3, 7, 11, 15, 19},
            "Dr Chen": {16},
            "Dr Wong": {4, 8},
        }
        self.hard_weight = 1000.0

    def random_gene(self, rng: random.Random) -> int:
        return rng.randrange(self.gene_count)

    def random_chromosome(self, rng: random.Random) -> list[int]:
        return [self.random_gene(rng) for _ in self.events]

    @staticmethod
    def _pair_count(counts: dict[object, int]) -> int:
        return sum(n * (n - 1) // 2 for n in counts.values() if n > 1)

    def evaluate(self, chromosome: Sequence[int]) -> Score:
        if len(chromosome) != len(self.events):
            raise ValueError("Chromosome length must match the number of events")
        room_time: dict[tuple[int, int], int] = {}
        lecturer_time: dict[tuple[str, int], int] = {}
        group_time: dict[tuple[str, int], int] = {}
        group_day: dict[tuple[str, int], int] = {}
        lecturer_day: dict[tuple[str, int], int] = {}
        capacity = room_type = availability = late = 0
        seat_waste = 0.0
        for gene, event in zip(chromosome, self.events):
            slot, room_index = divmod(int(gene), len(self.rooms))
            if not (0 <= slot < self.slot_count and 0 <= room_index < len(self.rooms)):
                raise ValueError(f"Invalid gene: {gene}")
            room = self.rooms[room_index]
            day, period = divmod(slot, len(PERIODS))
            room_time[(room_index, slot)] = room_time.get((room_index, slot), 0) + 1
            lecturer_time[(event.lecturer, slot)] = lecturer_time.get((event.lecturer, slot), 0) + 1
            group_time[(event.group, slot)] = group_time.get((event.group, slot), 0) + 1
            group_day[(event.group, day)] = group_day.get((event.group, day), 0) + 1
            lecturer_day[(event.lecturer, day)] = lecturer_day.get((event.lecturer, day), 0) + 1
            capacity += int(room.capacity < event.students)
            room_type += int(room.kind != event.kind)
            availability += int(slot in self.unavailable.get(event.lecturer, set()))
            late += int(period == len(PERIODS) - 1)
            seat_waste += max(0, room.capacity - event.students) / 10.0
        room_clashes = self._pair_count(room_time)
        lecturer_clashes = self._pair_count(lecturer_time)
        group_clashes = self._pair_count(group_time)
        hard = (
            room_clashes + lecturer_clashes + group_clashes + capacity
            + room_type + availability
        )
        overloaded_groups = sum(max(0, n - 2) for n in group_day.values())
        overloaded_lecturers = sum(max(0, n - 2) for n in lecturer_day.values())
        soft = 3.0 * late + 5.0 * overloaded_groups + 2.0 * overloaded_lecturers + seat_waste
        cost = self.hard_weight * hard + soft
        return Score(
            hard=hard,
            soft=soft,
            cost=cost,
            fitness=1.0 / (1.0 + cost),
            room_clashes=room_clashes,
            lecturer_clashes=lecturer_clashes,
            group_clashes=group_clashes,
            capacity_violations=capacity,
            room_type_violations=room_type,
            availability_violations=availability,
            late_classes=late,
            overloaded_group_days=overloaded_groups,
            overloaded_lecturer_days=overloaded_lecturers,
            seat_waste=seat_waste,
        )

    def timetable_rows(self, chromosome: Sequence[int]) -> list[dict[str, object]]:
        rows = []
        for gene, event in zip(chromosome, self.events):
            slot, room_index = divmod(gene, len(self.rooms))
            day, period = divmod(slot, len(PERIODS))
            rows.append({
                "day": DAYS[day], "period": PERIODS[period], "slot": slot,
                "course": event.code, "title": event.title, "group": event.group,
                "lecturer": event.lecturer, "room": self.rooms[room_index].code,
                "students": event.students, "room_type": self.rooms[room_index].kind,
            })
        return sorted(rows, key=lambda row: (int(row["slot"]), str(row["room"]), str(row["course"])))


class GeneticAlgorithm:
    def __init__(
        self, problem: TimetablingProblem, population_size: int = 80,
        generations: int = 250, crossover_rate: float = 0.85,
        mutation_rate: float = 0.04, tournament_size: int = 3, elitism: int = 2,
    ) -> None:
        self.problem = problem
        self.population_size = population_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.elitism = elitism

    @property
    def evaluation_budget(self) -> int:
        return self.population_size * (self.generations + 1)

    def _tournament(self, population: Sequence[list[int]], scores: Sequence[Score], rng: random.Random) -> list[int]:
        candidates = rng.sample(range(len(population)), self.tournament_size)
        winner = min(candidates, key=lambda index: scores[index].cost)
        return population[winner]

    def run(self, seed: int) -> RunResult:
        rng = random.Random(seed)
        started = time.perf_counter()
        population = [self.problem.random_chromosome(rng) for _ in range(self.population_size)]
        scores = [self.problem.evaluate(chromosome) for chromosome in population]
        evaluations = len(population)
        best_index = min(range(len(population)), key=lambda index: scores[index].cost)
        best = population[best_index][:]
        best_score = scores[best_index]
        initial_score = best_score
        history = [best_score.cost]
        hard_history = [best_score.hard]
        soft_history = [best_score.soft]
        for _ in range(self.generations):
            ranked = sorted(range(len(population)), key=lambda index: scores[index].cost)
            next_population = [population[index][:] for index in ranked[:self.elitism]]
            while len(next_population) < self.population_size:
                parent_a = self._tournament(population, scores, rng)
                parent_b = self._tournament(population, scores, rng)
                if rng.random() < self.crossover_rate:
                    child = [a if rng.random() < 0.5 else b for a, b in zip(parent_a, parent_b)]
                else:
                    child = parent_a[:]
                for index in range(len(child)):
                    if rng.random() < self.mutation_rate:
                        child[index] = self.problem.random_gene(rng)
                next_population.append(child)
            population = next_population
            scores = [self.problem.evaluate(chromosome) for chromosome in population]
            evaluations += len(population)
            generation_best = min(range(len(population)), key=lambda index: scores[index].cost)
            if scores[generation_best].cost < best_score.cost:
                best_index = generation_best
                best = population[best_index][:]
                best_score = scores[best_index]
            history.append(best_score.cost)
            hard_history.append(best_score.hard)
            soft_history.append(best_score.soft)
        return RunResult(
            seed=seed, best_chromosome=best, best_score=best_score,
            initial_score=initial_score, history=history, hard_history=hard_history,
            soft_history=soft_history, evaluations=evaluations,
            runtime_seconds=time.perf_counter() - started,
        )


def random_search(problem: TimetablingProblem, seed: int, evaluation_budget: int) -> RunResult:
    rng = random.Random(seed)
    started = time.perf_counter()
    best = problem.random_chromosome(rng)
    best_score = problem.evaluate(best)
    initial_score = best_score
    history = [best_score.cost]
    hard_history = [best_score.hard]
    soft_history = [best_score.soft]
    for _ in range(1, evaluation_budget):
        candidate = problem.random_chromosome(rng)
        score = problem.evaluate(candidate)
        if score.cost < best_score.cost:
            best, best_score = candidate, score
        history.append(best_score.cost)
        hard_history.append(best_score.hard)
        soft_history.append(best_score.soft)
    return RunResult(
        seed=seed, best_chromosome=best, best_score=best_score,
        initial_score=initial_score, history=history, hard_history=hard_history,
        soft_history=soft_history, evaluations=evaluation_budget,
        runtime_seconds=time.perf_counter() - started,
    )


def write_timetable(path: Path, problem: TimetablingProblem, chromosome: Sequence[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = problem.timetable_rows(chromosome)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def result_summary(result: RunResult) -> dict[str, object]:
    return {
        "seed": result.seed, "evaluations": result.evaluations,
        "runtime_seconds": result.runtime_seconds,
        "initial": asdict(result.initial_score), "best": asdict(result.best_score),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an automated university timetable with a genetic algorithm")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--population", type=int, default=80)
    parser.add_argument("--generations", type=int, default=250)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    problem = TimetablingProblem()
    ga = GeneticAlgorithm(problem, population_size=args.population, generations=args.generations)
    result = ga.run(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    write_timetable(args.output / "best_timetable.csv", problem, result.best_chromosome)
    payload = {
        "project": "AutoSched",
        "configuration": {
            "seed": args.seed, "population": args.population, "generations": args.generations,
            "crossover_rate": ga.crossover_rate, "mutation_rate": ga.mutation_rate,
            "tournament_size": ga.tournament_size, "elitism": ga.elitism,
        },
        "result": result_summary(result),
        "search_space": problem.gene_count ** len(problem.events),
    }
    (args.output / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("AutoSched — Genetic Algorithm Timetabling")
    print(f"Search space: {problem.gene_count:,}^(courses) = {problem.gene_count ** len(problem.events):.3e} candidates")
    print(f"Initial best cost: {result.initial_score.cost:.2f} ({result.initial_score.hard} hard violations)")
    print(f"Final best cost:   {result.best_score.cost:.2f} ({result.best_score.hard} hard violations)")
    print(f"Soft penalty: {result.best_score.soft:.2f}; runtime: {result.runtime_seconds:.3f} s")
    print(f"Timetable saved to: {args.output / 'best_timetable.csv'}")


if __name__ == "__main__":
    main()
