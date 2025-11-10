# MILP PCHP Instance Generator

This repository provides a deterministic generator for instances of the
Personalized Curriculum Timetabling Problem (PCHP).  The generator produces
datasets compatible with the `build_pchp_model()` function described in the
project specification and supports controlled scaling of instance complexity.

```python
from pchp_instance_generator import generate_instance, save_instance

instance = generate_instance(level=2, seed=123456)
save_instance(instance, "instances/level2_seed123456.json")
```

## Features

- Four difficulty levels with gradually increasing catalogue size, number of
  sections, and schedule density.
- Deterministic output controlled by a user-provided seed.
- Validation guards that ensure the generated instance is feasible, respects the
  prerequisite DAG, and satisfies all hard constraints from the specification.
- Manifest metadata reporting statistics such as number of courses, conflict
  density, and the guaranteed feasible anchor solution.

## Repository structure

- `pchp_instance_generator/` – Python package containing the generator logic.
- `README.md` – this document.
- `LICENSE` – project license.

## Saving instances

Use `save_instance(instance, path)` to export all structures and metadata as a
JSON file.  The resulting file contains:

- `R, L, T, c, q, h, p` – data structures consumed by `build_pchp_model()`.
- `V, E, S` – the prerequisite graph, completed courses, and eligibility set.
- `manifest` – summary statistics and the configuration used to generate the
  instance.

The JSON output is deterministic and reproducible for a given `(level, seed)`
pair.
