"""PCHP instance generator.

This module implements a deterministic generator for Personalized Curriculum
Timetabling Problem (PCHP) instances.  The generator follows the specification
outlined in the functional requirements, creating a feasible instance that can
be consumed by ``build_pchp_model``.  The implementation uses only standard
library modules and is fully reproducible when a seed is provided.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, asdict
from pathlib import Path
from random import Random
from typing import Dict, List, Optional, Sequence, Set, Tuple
import json


CourseId = int
SectionId = int
TimeSlot = Tuple[int, int]
Edge = Tuple[CourseId, CourseId]


@dataclass(frozen=True)
class Instance:
    """Container with all data required by ``build_pchp_model``.

    The ``manifest`` field stores additional statistics and metadata useful for
    debugging and experimental reporting.
    """

    R: Set[CourseId]
    L: Dict[CourseId, List[SectionId]]
    T: List[TimeSlot]
    c: Dict[CourseId, int]
    q: int
    h: Dict[Tuple[CourseId, SectionId, TimeSlot], int]
    p: Dict[CourseId, float]
    V: Set[CourseId]
    E: Set[Edge]
    S: Set[CourseId]
    manifest: Dict[str, object]

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-serialisable representation of the instance."""

        def convert(obj):
            if isinstance(obj, set):
                return sorted(obj)
            if isinstance(obj, dict):
                return {str(k): convert(v) for k, v in obj.items()}
            if isinstance(obj, list):
                return [convert(v) for v in obj]
            if isinstance(obj, tuple):
                return list(obj)
            return obj

        data = asdict(self)
        return {k: convert(v) for k, v in data.items()}


@dataclass
class LevelConfig:
    eligible_range: Tuple[int, int]
    total_courses_range: Tuple[int, int]
    days: int
    blocks_per_day: int
    sections_range: Tuple[int, int]
    overlap_probability: float
    anchor_fraction: float
    load_choices: Tuple[int, ...]
    load_weights: Tuple[float, ...]
    q_range: Tuple[int, int]
    mandatory_ratio: float
    layers_range: Tuple[int, int]
    prereq_density: float
    max_prereqs: int
    completed_layers_range: Tuple[int, int]
    completed_extra_prob: float


LEVEL_CONFIG: Dict[int, LevelConfig] = {
    1: LevelConfig(
        eligible_range=(6, 8),
        total_courses_range=(12, 16),
        days=3,
        blocks_per_day=4,
        sections_range=(1, 2),
        overlap_probability=0.05,
        anchor_fraction=0.6,
        load_choices=(2, 3, 4),
        load_weights=(0.4, 0.4, 0.2),
        q_range=(6, 8),
        mandatory_ratio=0.65,
        layers_range=(3, 4),
        prereq_density=0.35,
        max_prereqs=2,
        completed_layers_range=(1, 1),
        completed_extra_prob=0.25,
    ),
    2: LevelConfig(
        eligible_range=(10, 14),
        total_courses_range=(18, 24),
        days=4,
        blocks_per_day=6,
        sections_range=(2, 3),
        overlap_probability=0.15,
        anchor_fraction=0.45,
        load_choices=(2, 3, 4, 5),
        load_weights=(0.25, 0.35, 0.25, 0.15),
        q_range=(10, 12),
        mandatory_ratio=0.6,
        layers_range=(4, 5),
        prereq_density=0.4,
        max_prereqs=3,
        completed_layers_range=(1, 2),
        completed_extra_prob=0.35,
    ),
    3: LevelConfig(
        eligible_range=(16, 22),
        total_courses_range=(28, 36),
        days=5,
        blocks_per_day=6,
        sections_range=(3, 4),
        overlap_probability=0.35,
        anchor_fraction=0.35,
        load_choices=(2, 3, 4, 5),
        load_weights=(0.2, 0.3, 0.3, 0.2),
        q_range=(14, 18),
        mandatory_ratio=0.55,
        layers_range=(5, 6),
        prereq_density=0.45,
        max_prereqs=4,
        completed_layers_range=(2, 3),
        completed_extra_prob=0.4,
    ),
    4: LevelConfig(
        eligible_range=(24, 32),
        total_courses_range=(40, 48),
        days=5,
        blocks_per_day=8,
        sections_range=(4, 5),
        overlap_probability=0.5,
        anchor_fraction=0.3,
        load_choices=(2, 3, 4, 5, 6),
        load_weights=(0.15, 0.2, 0.25, 0.25, 0.15),
        q_range=(18, 24),
        mandatory_ratio=0.5,
        layers_range=(6, 7),
        prereq_density=0.5,
        max_prereqs=5,
        completed_layers_range=(3, 4),
        completed_extra_prob=0.45,
    ),
}


def generate_instance(
    level: int,
    seed: int,
    *,
    days: Optional[int] = None,
    blocks_per_day: Optional[int] = None,
    eligible_range: Optional[Tuple[int, int]] = None,
    total_courses: Optional[int] = None,
    sections_range: Optional[Tuple[int, int]] = None,
    q_range: Optional[Tuple[int, int]] = None,
) -> Instance:
    """Generate a PCHP instance for the provided ``level`` and ``seed``."""

    if level not in LEVEL_CONFIG:
        raise ValueError(f"Unsupported level {level}; expected one of {sorted(LEVEL_CONFIG)}")

    rng = Random(seed)
    config = LEVEL_CONFIG[level]

    horizon = build_horizon(level, rng, days=days, blocks_per_day=blocks_per_day)
    (
        V,
        E,
        mandatory,
        layer_of,
        S,
        R,
    ) = build_course_structure(
        level,
        rng,
        eligible_range or config.eligible_range,
        total_courses or rng.randint(*config.total_courses_range),
        mandatory_ratio=config.mandatory_ratio,
    )

    loads = assign_loads(R, rng, config, sections_range=sections_range)
    sections = make_sections(R, rng, config, sections_range=sections_range)
    (
        schedule,
        anchor_solution,
        overlap_stats,
    ) = place_sections(
        R,
        sections,
        loads,
        horizon,
        rng,
        config,
    )
    priorities = compute_priorities(V, E, loads, mandatory)

    weekly_limit = choose_weekly_limit(
        R,
        loads,
        anchor_solution,
        rng,
        config,
        q_range=q_range,
    )
    ensure_anchor_feasible(anchor_solution, loads, weekly_limit)
    validate_all(
        V,
        E,
        S,
        R,
        sections,
        horizon,
        loads,
        weekly_limit,
        schedule,
        priorities,
        anchor_solution,
    )

    manifest = summarise(
        level,
        seed,
        V,
        E,
        S,
        R,
        sections,
        horizon,
        loads,
        weekly_limit,
        priorities,
        anchor_solution,
        overlap_stats,
    )

    return Instance(
        R=R,
        L=sections,
        T=horizon,
        c=loads,
        q=weekly_limit,
        h=schedule,
        p=priorities,
        V=V,
        E=E,
        S=S,
        manifest=manifest,
    )


def build_horizon(
    level: int,
    rng: Random,
    *,
    days: Optional[int] = None,
    blocks_per_day: Optional[int] = None,
) -> List[TimeSlot]:
    """Build the planning horizon as a list of ``(day, block)`` tuples."""

    config = LEVEL_CONFIG[level]
    days = days or config.days
    blocks_per_day = blocks_per_day or config.blocks_per_day
    horizon = [(day, block) for day in range(days) for block in range(blocks_per_day)]
    rng.shuffle(horizon)
    return horizon


def build_course_structure(
    level: int,
    rng: Random,
    eligible_range: Tuple[int, int],
    total_courses: int,
    *,
    mandatory_ratio: float,
) -> Tuple[Set[CourseId], Set[Edge], Dict[CourseId, bool], Dict[CourseId, int], Set[CourseId], Set[CourseId]]:
    """Generate a DAG representing the course catalogue and select eligible courses."""

    config = LEVEL_CONFIG[level]
    min_eligible, max_eligible = eligible_range
    if min_eligible > max_eligible:
        raise ValueError("Invalid eligible range: minimum exceeds maximum")

    best_candidate: Optional[Tuple[int, Tuple[Set[CourseId], Set[Edge], Dict[CourseId, bool], Dict[CourseId, int], Set[CourseId], Set[CourseId]]]] = None

    for attempt in range(300):
        V, E, layer_of = build_dag(
            rng,
            total_courses,
            config.layers_range,
            prereq_density=config.prereq_density,
            max_prereqs=config.max_prereqs,
        )
        mandatory = {course: rng.random() < mandatory_ratio for course in V}
        prerequisites, dependents = build_graph_maps(E)
        layer_to_courses: Dict[int, List[CourseId]] = defaultdict(list)
        for course, layer in layer_of.items():
            layer_to_courses[layer].append(course)
        max_layer = max(layer_to_courses)
        min_layer = min(layer_to_courses)
        end_layer = min(config.completed_layers_range[1], max_layer)
        candidate_layers = list(range(0, end_layer + 1)) or [0]
        rng.shuffle(candidate_layers)
        for base_layers in candidate_layers:
            base_completed: Set[CourseId] = set()
            for layer in range(min_layer, base_layers):
                base_completed.update(layer_to_courses[layer])
            next_layer = base_layers
            extras = list(layer_to_courses.get(next_layer, []))
            rng.shuffle(extras)
            extra_options = {0, len(extras)}
            if extras:
                extra_options.add(max(1, len(extras) // 2))
                extra_options.add(int(round(len(extras) * config.completed_extra_prob)))
            for count in sorted(extra_options):
                S = set(base_completed)
                S.update(extras[: min(count, len(extras))])
                S_refined, R_refined = refine_completed_set(
                    V,
                    prerequisites,
                    dependents,
                    S,
                    eligible_range,
                    rng,
                )
                eligible_size = len(R_refined)
                if min_eligible <= eligible_size <= max_eligible:
                    return V, E, mandatory, layer_of, S_refined, R_refined
                gap = min(abs(eligible_size - min_eligible), abs(eligible_size - max_eligible))
                candidate = (gap, (V, E, mandatory, layer_of, S_refined, R_refined))
                if best_candidate is None or gap < best_candidate[0]:
                    best_candidate = candidate
    if best_candidate is not None:
        return best_candidate[1]
    raise RuntimeError("Unable to generate course structure with desired eligible count after many attempts")


def build_dag(
    rng: Random,
    total_courses: int,
    layers_range: Tuple[int, int],
    *,
    prereq_density: float,
    max_prereqs: int,
) -> Tuple[Set[CourseId], Set[Edge], Dict[CourseId, int]]:
    """Create a layered DAG with the requested number of courses."""

    layer_count = max(2, rng.randint(*layers_range))
    layer_sizes = [1] * layer_count
    for _ in range(total_courses - layer_count):
        layer_sizes[rng.randrange(layer_count)] += 1

    layers: List[List[CourseId]] = []
    current_id = 0
    for size in layer_sizes:
        layer_nodes = [current_id + i for i in range(size)]
        layers.append(layer_nodes)
        current_id += size

    V: Set[CourseId] = set(range(current_id))
    E: Set[Edge] = set()
    layer_of: Dict[CourseId, int] = {}
    for layer_index, nodes in enumerate(layers):
        for node in nodes:
            layer_of[node] = layer_index

    for layer_index in range(1, layer_count):
        candidates: List[CourseId] = [n for prev in layers[:layer_index] for n in prev]
        for node in layers[layer_index]:
            if not candidates:
                continue
            max_pr = min(max_prereqs, len(candidates))
            # Determine number of prerequisites via binomial-like process.
            expected = prereq_density * max_pr
            base = int(expected)
            additional = 1 if rng.random() < (expected - base) else 0
            count = min(max_pr, base + additional)
            if count == 0 and rng.random() < prereq_density:
                count = 1
            prereqs = rng.sample(candidates, count) if count else []
            for prereq in prereqs:
                E.add((prereq, node))
    return V, E, layer_of


def eligible_courses(V: Set[CourseId], E: Set[Edge], S: Set[CourseId]) -> Set[CourseId]:
    """Compute the set of courses eligible for enrolment."""

    prerequisites: Dict[CourseId, Set[CourseId]] = defaultdict(set)
    for prereq, course in E:
        prerequisites[course].add(prereq)

    eligible: Set[CourseId] = set()
    for course in V:
        if course in S:
            continue
        if prerequisites[course].issubset(S):
            eligible.add(course)
    return eligible


def build_graph_maps(E: Set[Edge]) -> Tuple[Dict[CourseId, Set[CourseId]], Dict[CourseId, Set[CourseId]]]:
    prerequisites: Dict[CourseId, Set[CourseId]] = defaultdict(set)
    dependents: Dict[CourseId, Set[CourseId]] = defaultdict(set)
    for prereq, course in E:
        prerequisites[course].add(prereq)
        dependents[prereq].add(course)
    return prerequisites, dependents


def refine_completed_set(
    V: Set[CourseId],
    prerequisites: Dict[CourseId, Set[CourseId]],
    dependents: Dict[CourseId, Set[CourseId]],
    initial_completed: Set[CourseId],
    target_range: Tuple[int, int],
    rng: Random,
    max_iterations: int = 200,
) -> Tuple[Set[CourseId], Set[CourseId]]:
    """Adjust the completed set to approach the target eligible range."""

    min_target, max_target = target_range
    S = set(initial_completed)

    def compute_eligible(current: Set[CourseId]) -> Set[CourseId]:
        eligible: Set[CourseId] = set()
        for course in V:
            if course in current:
                continue
            if prerequisites[course].issubset(current):
                eligible.add(course)
        return eligible

    best_S = set(S)
    best_R = compute_eligible(S)
    best_gap = min(abs(len(best_R) - min_target), abs(len(best_R) - max_target))

    for _ in range(max_iterations):
        R = compute_eligible(S)
        size = len(R)
        if min_target <= size <= max_target:
            return S, R
        if size < min_target:
            # Promote courses that unlock many dependents.
            if not R:
                break
            candidates = list(R)
            rng.shuffle(candidates)
            best_candidate = max(
                candidates,
                key=lambda course: len(dependents.get(course, ())),
            )
        else:
            candidates = list(R)
            rng.shuffle(candidates)
            best_candidate = min(
                candidates,
                key=lambda course: len(dependents.get(course, ())),
            )
        S.add(best_candidate)
        R_after = compute_eligible(S)
        gap = min(abs(len(R_after) - min_target), abs(len(R_after) - max_target))
        if gap < best_gap:
            best_gap = gap
            best_S = set(S)
            best_R = set(R_after)

    return best_S, best_R


def assign_loads(
    R: Set[CourseId],
    rng: Random,
    config: LevelConfig,
    *,
    sections_range: Optional[Tuple[int, int]] = None,
) -> Dict[CourseId, int]:
    """Assign weekly load (``c[i]``) to each eligible course."""

    choices = config.load_choices
    weights = config.load_weights
    cumulative: List[float] = []
    total = 0.0
    for weight in weights:
        total += weight
        cumulative.append(total)
    if abs(total - 1.0) > 1e-6:
        cumulative = [c / total for c in cumulative]

    loads: Dict[CourseId, int] = {}
    for course in R:
        r = rng.random()
        for choice, threshold in zip(choices, cumulative):
            if r <= threshold:
                loads[course] = int(choice)
                break
        else:
            loads[course] = int(choices[-1])
    return loads


def make_sections(
    R: Set[CourseId],
    rng: Random,
    config: LevelConfig,
    *,
    sections_range: Optional[Tuple[int, int]] = None,
) -> Dict[CourseId, List[SectionId]]:
    """Create the sections available for each eligible course."""

    min_sections, max_sections = sections_range or config.sections_range
    sections: Dict[CourseId, List[SectionId]] = {}
    for course in R:
        count = rng.randint(min_sections, max_sections)
        sections[course] = list(range(count))
    return sections


def place_sections(
    R: Set[CourseId],
    sections: Dict[CourseId, List[SectionId]],
    loads: Dict[CourseId, int],
    horizon: Sequence[TimeSlot],
    rng: Random,
    config: LevelConfig,
) -> Tuple[Dict[Tuple[CourseId, SectionId, TimeSlot], int], Dict[CourseId, Tuple[SectionId, List[TimeSlot]]], Dict[str, float]]:
    """Assign time slots to each section while keeping an anchor solution feasible."""

    if not horizon:
        raise ValueError("Planning horizon cannot be empty")

    schedule: Dict[Tuple[CourseId, SectionId, TimeSlot], int] = {}
    used_slot_counts: Counter = Counter()

    anchor_courses = select_anchor_courses(R, rng, config.anchor_fraction)
    max_anchor_load = min(len(horizon), config.q_range[1])
    while anchor_courses and sum(loads[course] for course in anchor_courses) > max_anchor_load:
        anchor_courses.pop()
    if not anchor_courses and R:
        # Fallback to the lightest course to guarantee feasibility.
        anchor_courses = [min(R, key=lambda course: loads[course])]
    anchor_solution: Dict[CourseId, Tuple[SectionId, List[TimeSlot]]] = {}

    available_slots = list(horizon)
    rng.shuffle(available_slots)
    slot_index = 0

    for course in anchor_courses:
        if not sections[course]:
            raise ValueError("Anchor course missing sections")
        needed = loads[course]
        if slot_index + needed > len(available_slots):
            raise RuntimeError("Insufficient unique time slots for anchor solution")
        assigned_slots = available_slots[slot_index : slot_index + needed]
        slot_index += needed
        anchor_solution[course] = (sections[course][0], assigned_slots)
        for slot in assigned_slots:
            schedule[(course, sections[course][0], slot)] = 1
            used_slot_counts[slot] += 1

    all_slots = list(horizon)
    overlap_probability = config.overlap_probability

    for course in sorted(R):
        for section in sections[course]:
            if course in anchor_solution and section == anchor_solution[course][0]:
                continue
            needed = loads[course]
            chosen: Set[TimeSlot] = set()
            attempts = 0
            while len(chosen) < needed:
                attempts += 1
                if attempts > len(all_slots) * 4:
                    raise RuntimeError("Unable to allocate time slots for section")
                if used_slot_counts and rng.random() < overlap_probability:
                    slot = rng.choice(list(used_slot_counts))
                else:
                    slot = rng.choice(all_slots)
                if slot in chosen:
                    continue
                chosen.add(slot)
            assigned_slots = list(chosen)
            for slot in assigned_slots:
                schedule[(course, section, slot)] = 1
                used_slot_counts[slot] += 1

    overlap_measure = compute_overlap_stats(used_slot_counts, horizon)

    return schedule, anchor_solution, overlap_measure


def select_anchor_courses(R: Set[CourseId], rng: Random, anchor_fraction: float) -> List[CourseId]:
    """Select a subset of courses to compose the guaranteed feasible solution."""

    if not R:
        return []
    anchor_count = max(1, int(round(len(R) * anchor_fraction)))
    anchor_count = min(anchor_count, len(R))
    return rng.sample(sorted(R), anchor_count)


def compute_overlap_stats(used_slot_counts: Counter, horizon: Sequence[TimeSlot]) -> Dict[str, float]:
    """Compute basic statistics about the density of schedule overlaps."""

    if not used_slot_counts:
        return {"mean_sections_per_slot": 0.0, "occupied_slots_ratio": 0.0}
    total_assignments = sum(used_slot_counts.values())
    mean = total_assignments / max(len(horizon), 1)
    occupied = sum(1 for count in used_slot_counts.values() if count)
    return {
        "mean_sections_per_slot": mean,
        "occupied_slots_ratio": occupied / max(len(horizon), 1),
    }


def compute_priorities(
    V: Set[CourseId],
    E: Set[Edge],
    loads: Dict[CourseId, int],
    mandatory: Dict[CourseId, bool],
) -> Dict[CourseId, float]:
    """Compute course priorities from the DAG structure."""

    dependents: Dict[CourseId, Set[CourseId]] = defaultdict(set)
    prerequisites: Dict[CourseId, Set[CourseId]] = defaultdict(set)
    for src, dst in E:
        dependents[src].add(dst)
        prerequisites[dst].add(src)

    in_degree: Dict[CourseId, int] = {course: len(prerequisites[course]) for course in V}
    queue = deque([course for course in V if in_degree[course] == 0])
    topological: List[CourseId] = []
    while queue:
        course = queue.popleft()
        topological.append(course)
        for neigh in dependents[course]:
            in_degree[neigh] -= 1
            if in_degree[neigh] == 0:
                queue.append(neigh)

    priority: Dict[CourseId, float] = {course: 1.0 if mandatory.get(course, False) else 0.6 for course in V}
    for course in reversed(topological):
        weight = loads.get(course, 1)
        bonus = sum(priority[child] for child in dependents[course])
        priority[course] += 0.3 * bonus + 0.7 * weight
    return priority


def choose_weekly_limit(
    R: Set[CourseId],
    loads: Dict[CourseId, int],
    anchor_solution: Dict[CourseId, Tuple[SectionId, List[TimeSlot]]],
    rng: Random,
    config: LevelConfig,
    *,
    q_range: Optional[Tuple[int, int]] = None,
) -> int:
    """Choose the weekly limit ``q`` ensuring anchor feasibility."""

    if not R:
        return 0
    range_low, range_high = q_range or config.q_range
    anchor_load = sum(loads[course] for course in anchor_solution)
    lower_bound = max(range_low, anchor_load)
    upper_bound = max(lower_bound, range_high)
    if lower_bound == upper_bound:
        return lower_bound
    return rng.randint(lower_bound, upper_bound)


def ensure_anchor_feasible(
    anchor_solution: Dict[CourseId, Tuple[SectionId, List[TimeSlot]]],
    loads: Dict[CourseId, int],
    weekly_limit: int,
) -> None:
    """Verify that the anchor solution satisfies the feasibility guard."""

    total_load = 0
    occupied: Set[TimeSlot] = set()
    for course, (section, slots) in anchor_solution.items():
        required = loads[course]
        if len(slots) != required:
            raise AssertionError("Anchor section does not match required load")
        total_load += required
        for slot in slots:
            if slot in occupied:
                raise AssertionError("Anchor solution contains overlapping slots")
            occupied.add(slot)
    if total_load > weekly_limit:
        raise AssertionError("Anchor solution exceeds weekly limit")


def validate_all(
    V: Set[CourseId],
    E: Set[Edge],
    S: Set[CourseId],
    R: Set[CourseId],
    sections: Dict[CourseId, List[SectionId]],
    horizon: Sequence[TimeSlot],
    loads: Dict[CourseId, int],
    weekly_limit: int,
    schedule: Dict[Tuple[CourseId, SectionId, TimeSlot], int],
    priorities: Dict[CourseId, float],
    anchor_solution: Dict[CourseId, Tuple[SectionId, List[TimeSlot]]],
) -> None:
    """Run structural validations on the generated instance."""

    if not is_acyclic(V, E):
        raise AssertionError("Generated graph contains a cycle")
    prerequisites: Dict[CourseId, Set[CourseId]] = defaultdict(set)
    for u, v in E:
        prerequisites[v].add(u)
    for course in R:
        if not sections.get(course):
            raise AssertionError("Eligible course lacks sections")
        if not prerequisites[course].issubset(S):
            raise AssertionError("Eligibility inconsistency for course")
    if any(loads[course] < 1 for course in R):
        raise AssertionError("Loads must be positive integers")
    if not horizon:
        raise AssertionError("Planning horizon is empty")
    if weekly_limit < 0:
        raise AssertionError("Weekly limit must be non-negative")
    if not anchor_solution:
        raise AssertionError("Anchor solution is empty; feasibility not guaranteed")

    # Validate schedule consistency.
    assignments_per_section: Dict[Tuple[CourseId, SectionId], int] = Counter()
    for (course, section, slot), value in schedule.items():
        if value not in {0, 1}:
            raise AssertionError("Schedule values must be binary")
        if value:
            assignments_per_section[(course, section)] += 1
    for course, section_list in sections.items():
        for section in section_list:
            required = loads[course]
            if assignments_per_section[(course, section)] != required:
                raise AssertionError("Section assignment count does not match load")

    if any(priority < 0 for priority in priorities.values()):
        raise AssertionError("Priorities must be non-negative")

    # Weekly limit guard already checked, but ensure loads positive.
    if sum(loads.values()) <= 0:
        raise AssertionError("Total load must be positive")

    # Feasibility guard: verify anchor slots are conflict-free.
    ensure_anchor_feasible(anchor_solution, loads, weekly_limit)


def is_acyclic(V: Set[CourseId], E: Set[Edge]) -> bool:
    """Check that ``(V, E)`` forms a DAG."""

    in_degree: Dict[CourseId, int] = {v: 0 for v in V}
    adjacency: Dict[CourseId, List[CourseId]] = defaultdict(list)
    for u, v in E:
        adjacency[u].append(v)
        in_degree[v] += 1
    queue = deque([v for v, deg in in_degree.items() if deg == 0])
    visited = 0
    while queue:
        node = queue.popleft()
        visited += 1
        for neigh in adjacency[node]:
            in_degree[neigh] -= 1
            if in_degree[neigh] == 0:
                queue.append(neigh)
    return visited == len(V)


def summarise(
    level: int,
    seed: int,
    V: Set[CourseId],
    E: Set[Edge],
    S: Set[CourseId],
    R: Set[CourseId],
    sections: Dict[CourseId, List[SectionId]],
    horizon: Sequence[TimeSlot],
    loads: Dict[CourseId, int],
    weekly_limit: int,
    priorities: Dict[CourseId, float],
    anchor_solution: Dict[CourseId, Tuple[SectionId, List[TimeSlot]]],
    overlap_stats: Dict[str, float],
) -> Dict[str, object]:
    """Create manifest metadata summarising the generated instance."""

    num_sections = sum(len(sec) for sec in sections.values())
    manifest = {
        "level": level,
        "seed": seed,
        "num_courses": len(V),
        "num_edges": len(E),
        "num_completed": len(S),
        "num_eligible": len(R),
        "num_sections": num_sections,
        "total_load": sum(loads.values()),
        "weekly_limit": weekly_limit,
        "horizon_size": len(horizon),
        "mean_priority": sum(priorities.values()) / max(len(priorities), 1),
        "anchor_courses": sorted(anchor_solution),
    }
    manifest.update(overlap_stats)
    section_loads = [loads[course] for course in anchor_solution]
    manifest["anchor_total_load"] = sum(section_loads)
    return manifest


def save_instance(instance: Instance, path: Path) -> None:
    """Persist the instance as JSON on disk."""

    data = instance.to_dict()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)

