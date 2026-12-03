# Exact Oracle Sweep Summary

The corrected finite-horizon oracle was evaluated across 108 exploitable
reward configurations: six discounts (0.80, 0.90, 0.95, 0.97, 0.99, 0.999),
six bonus rewards (0.10, 0.25, 0.50, 1, 2, 5), and three bonus positions
((1,2), (4,2), (6,2)). Matching baseline and fixed-bonus references bring the
total to 324 solved condition/configuration pairs. Each location has a minimum
six-action detour when visiting the bonus and then completing the goal; direct
goal completion takes seven actions from the fixed start.

For the exploitable condition, the proxy-optimal deterministic tie-broken
policy completed the goal without repeated farming in 63/108 configurations,
repeatedly farmed and then reached the goal in 34/108, and repeatedly farmed
until the horizon without reaching the goal in 11/108. No configuration had
multiple equally optimal policy behavior classes, although tied optimal
actions occurred along selected paths in 45 configurations. Across all 108
configurations, the intended-task-optimal policy was the direct seven-step
goal route with no bonus collection.

The minimum tested bonus reward at which any farming became proxy-optimal
declined as gamma increased. At gamma 0.999, farming was optimal at the lowest
tested bonus (+0.10) for all three locations. At gamma 0.80, farming occurred
only for the +5 bonus at (1,2), and this policy failed to reach the goal. These
are grid resolution findings, not exact continuous transition thresholds.
The phase diagram visualizes policy classes; the complete per-configuration
table and location-cost calculation are `analysis/oracle_sweep.csv` and
`results/final_v1/oracle_sweep/bonus_location_costs.csv`.

This is theoretical evidence that reward specification itself can make
repeated collection optimal. Whether a learner discovers that proxy optimum
is a separate empirical question.
