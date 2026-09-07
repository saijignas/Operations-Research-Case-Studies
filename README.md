# Operations Research Case Studies

Three applied OR/simulation case studies, previously separate repositories, consolidated here (with full commit history preserved via `git subtree`) since they share a common thread: modeling a real operational system, then quantifying the trade-off between competing strategies rather than picking one by intuition.

## [Vehicle Routing](vehicle-routing/) — Google OR-Tools

Vehicle routing problem solved under distance, time-window, and capacity constraints, with both distance-matrix and time-matrix formulations compared.

## [Warehouse Slotting](warehouse-slotting/) — Simulation

Simulates Random vs. ABC vs. affinity-aware SKU slotting strategies, then a multi-objective layer trading off picker travel distance, picking time, throughput, congestion, and storage utilization across weighted scenarios.

## [Production Line Simulation](production-line-simulation/) — SimPy

Discrete-event simulation of a 4-stage production line: bottleneck identification (validated 3 independent ways), maintenance-policy comparison (corrective vs. preventive vs. risk-informed), and capacity/parameter sensitivity, with t-based confidence intervals throughout.

---

Each subdirectory is self-contained with its own README, dependencies, and test suite — see the linked READMEs above for setup instructions and full results for that case study.
