# Joint-space motion planner: design

Status: **approved 2026-12-23**, final check added and approved the same day. Target release: ManipulaPy 1.6.0.
Several goals and `attempts` were added after the first version.

## Why

`manipulapy_ros` needs a trajectory action where ManipulaPy searches the path and times it,
and MoveIt only answers "is this joint configuration valid?". ManipulaPy 1.5.0 has nothing
that can do this: `plan_trajectory()` interpolates between start and goal in five steps,
and it compares obstacle points directly with joint angles, so obstacles in metres have no
meaning to it.

## Goals

- One public function that finds a collision-free joint motion around obstacles and returns
  it with timing.
- The caller supplies the validity check. ManipulaPy does not need to know the scene.
- The returned motion follows exactly the geometry that was checked, every returned sample has
  itself passed the check, and the given velocity and acceleration limits are never exceeded.
- No new dependency.

## Non-goals

- Built-in collision checking, for the robot itself or for obstacles. It can be added later
  behind the same function argument.
- Cartesian goals and path constraints. Callers solve IK first.
- Shortest or fastest possible paths, jerk limits, torque limits, moving obstacles.
- GPU, PyTorch or JAX execution. The search is sequential and calls a Python function.

**It would be a failure if** the planner returned a motion that differs from what it checked,
or reported success when the check failed or was never asked.

## Approaches considered

| | Trade-off | |
|---|---|---|
| A. Own RRT-Connect search, rounded corners, own timing | Smooth, no dependency, most work | **Chosen by the owner** |
| B. Same search, full stop at every corner | Simplest, but stop-and-go | Used by A where a corner cannot be rounded |
| C. OMPL and TOPP-RA libraries | Proven and fast, but two dependencies without Windows wheels, and MoveIt already plans with OMPL | Rejected |

Optimization-based planners (CHOMP, TrajOpt) need distances to obstacles. The validity check
only answers yes or no.

## Public interface

New module `ManipulaPy/motion_planner.py`, used as
`from ManipulaPy.motion_planner import plan_motion`. That is the only import path for the three
names. `ManipulaPy.motion_planner` is also added to the package's lazy module list.

It is deliberately not inside `ManipulaPy.planning`: importing that package loads Numba and
Matplotlib (0.85 s, against 0.1 s for NumPy and SciPy alone), and
`test_planning_restructure_compat.py` freezes its exact list of names.

```python
def plan_motion(
    start,                    # (n,) rad
    goal,                     # (n,) rad, or (m, n) alternatives
    is_valid,                 # Callable[[np.ndarray], bool]; gets a float64 (n,) array, rad
    *,
    joint_limits,             # n pairs (lower, upper), rad
    velocity_limits,          # (n,) rad/s, positive
    acceleration_limits,      # (n,) rad/s^2, positive
    max_joint_step=0.05,      # rad; largest change of any joint between two checks
    timeout=5.0,              # s, for the whole call
    attempts=1,               # int >= 1; return the shortest of up to this many motions
    sample_period=0.01,       # s; largest time between two returned samples
    seed=None,                # int for repeatable searches
) -> MotionPlan

@dataclass(frozen=True)
class MotionPlan:
    waypoints: np.ndarray      # (m, n) corners of the path before rounding, rad
    times: np.ndarray          # (k,) s, starts at 0, strictly increasing
    positions: np.ndarray      # (k, n) rad
    velocities: np.ndarray     # (k, n) rad/s
    accelerations: np.ndarray  # (k, n) rad/s^2

class PlanningError(RuntimeError):
    reason: str                # "start_invalid", "goal_invalid" or "timeout"
```

Behaviour the caller can rely on:

- **Bad arguments raise `ValueError`** before `is_valid` is called: wrong shapes, non-finite
  numbers, start or any goal outside `joint_limits`, limits that are not positive, `attempts`
  that is not an integer of at least 1.
- **No solution raises `PlanningError`.** RRT-Connect cannot prove that no path exists, so an
  impossible problem ends as `"timeout"`.
- **Every returned position has passed `is_valid`**, exactly as returned. If that cannot be
  achieved in time, the call ends as `"timeout"`. Between two samples, contact is still possible
  in theory, so real robots also need a safety margin in the check.
- **Anything falsy from `is_valid` means "blocked"**, including `None`.
- **Exceptions from `is_valid` are passed on unchanged.** This is also how a caller cancels:
  raise from the check.
- `is_valid` gets its own copy each time, so it may modify the array.
- The deadline is tested before every check. One slow check can overrun it; the planner cannot
  interrupt the caller's code.
- The motion starts and ends at rest, exactly at `start` and at one goal; `positions[-1]` says
  which. There is no extra field for it.
- Blocked goals are dropped. `"goal_invalid"` means that all are blocked.
- `start` equal to a goal returns one sample at time 0, after checking `start`.
- With one goal and `attempts=1`, the checks and the result for a seed are those of the first
  version, bit for bit.
- `attempts` counts confirmed motions only. The one with the shortest `times[-1]` is returned.
  If the deadline passes after at least one, the best of them is returned; `"timeout"` means
  there is none.
- The same `seed` and answers give the same plan, unless the deadline cuts the search or the
  smoothing short.
- Joints move between their limits and never wrap around. Continuous joints need finite limits.
- Host NumPy, `float64`, whatever backend is active. This matches `MPCController`.

URDFs have no acceleration limits, so the caller must supply them. There is no default,
because a guessed value would be unsafe.

## How it works

1. **Check** start and every goal, and drop the blocked goals.
2. **Try the straight lines** first, the fastest straight-line motion first, until one is
   confirmed. It is the common case and needs no search.
3. **Search** with RRT-Connect: two trees, grown from start and goals with steps of at most
   0.5 rad (Euclidean), until they meet. The goal tree has every free goal as a root.
4. **Shorten** the path: up to 60 times, pick two random points on it and replace what lies
   between them by a straight line if that line is valid. Stop early when smoothing runs out of time.
5. **Round the corners.** Each corner becomes a parabola that starts and ends a distance `d`
   from it, first with `d` = half of the shorter neighbouring piece. The rounded piece is
   checked like any other. If it is blocked, halve `d` and try again, at most four times. After
   that, or when smoothing runs out of time, the corner stays sharp and the arm stops there.
6. **Time** the finished geometry, and sample it.
7. **Check every sample** that would be returned, start and goal included. If one is blocked,
   go back to step 3. Every second time, halve `max_joint_step` first, at most four times in
   total: another path at the same step is often enough, and finer steps cost more checks.
   The rejected straight line is not tried again: it would give the same samples. Straight
   lines to other goals that are still untried come before the search. Every rejected motion
   counts for halving the step.
8. **Repeat** from step 3 while fewer than `attempts` motions are confirmed. Stop early if the
   best motion cannot be beaten: it is a straight line that takes no longer than the slowest
   joint needs on its own to reach any goal. The straight line itself is not such a bound: when
   one joint limits its speed and another its acceleration, a path on which the joints move
   out of step can be faster (1.04 s against 1.25 s for limits of (1, 10) rad/s and
   (100, 4) rad/s^2 and a move of 1 rad in both joints). Timing can make a very short move much
   slower than its ideal duration, so other straight lines that could still be faster are tried
   before stopping.

Steps 4 and 5 may use at most half of the time that is left when a path has been found, so that
time remains for step 7. Step 4 gets at most half of that, so that time remains for step 5: every
corner that is not rounded is a full stop. If the deadline passes before step 7 is complete, the call ends as
`"timeout"`; an unconfirmed motion is never returned.

A segment or rounded corner is checked at points where no joint moves more than
`max_joint_step` from one to the next, both ends included. **An obstacle thinner than such a
step can be missed.** The docs must say so.

### Timing

The geometry is a curve `q(s)`. On a straight piece `q'(s)` is a constant unit vector. On a
rounded corner from direction `u1` to `u2` it is `q'(s) = u1 + (u2 - u1) s / 2d`, so direction
is continuous and `q''` is constant within each piece.

The curve is split into small intervals with constant `s̈`, with a boundary at every piece end.
Within an interval both `q'` and `ṡ²` are linear in `s`, therefore:

- joint acceleration `q' s̈ + q'' ṡ²` is linear in `s`, so meeting the limit at both ends of an
  interval, with that interval's own `q''`, means meeting it everywhere inside;
- joint speed is bounded by the larger `|q'|` times the larger `ṡ` of the two ends, and that
  product is what is limited.

The fastest `ṡ` profile comes from one backward and one forward pass over the intervals, as in
TOPP-RA (Pham and Pham, 2018). `ṡ` is 0 at the start, the goal and every sharp corner. Each
backward step is a linear problem in two variables, solved directly with NumPy.

Joint accelerations jump at piece ends, because jerk is not limited.

## Evidence so far

Throwaway scripts, not product code:

- **Search:** Panda with a pillar blocking the straight line, MoveIt answering every check from
  Python (0.36 ms each): 40 of 40 seeds solved. Search plus shortening took 0.52 s in the median
  and 1.61 s at most, with a median of 1332 checks. One scene only.
- **Timing:** 60 random 7-joint paths. The highest acceleration was 1.000000 times the limit,
  tested densely inside every interval. The highest speed was only 0.64 times the limit, so the
  speed limit still needs a test with long moves. Computation took 10 ms in the median.
- **Benefit of rounding:** median duration 3.37 s with stops, 2.23 s fully rounded. That is a
  third less, not the factor of five that the speed limits alone suggested; short pieces are
  limited by acceleration.

- **`attempts`** (20 seeds, simulated 0.4 ms per check): median duration for 1, 4 and 8 attempts
  was 3.36, 3.11 and 3.08 s (two-link) and 3.14, 2.60 and 2.38 s (Panda with pillar), with
  roughly proportionally more checks.
- **Several goals** (Panda, 7 IK goals without a free line): median 2.58 s with 1 attempt and
  2.22 s with 4; each goal alone ranged from 2.30 to 3.81 s.

- **Grazing contacts** (pillar scene, finished code without step 7, 40 seeds): MoveIt rejected at
  least one returned sample in 12 plans, up to 3.5 mm deep. Finer steps alone left 2 of 22, a
  5 mm margin alone left 3 of 40. With the re-check and finer steps on a retry, 38 of 38 plans
  were accepted, also halfway between samples; 0.91 s in the median, 2.90 s at most.

- **When to halve the step:** halving on every retry needed more than 5 s for 5 of 120 seeds (13446
  checks at most), halving on every second retry for 1 of 120 (9195 checks at most, 0.57 ms per
  check with several MoveIt instances running). One of these 120 plans had a contact halfway
  between two samples, which is why real robots need a margin.

## Tests and acceptance

Ground truth must not come from the planner itself.

- **Required detour:** a planar two-link arm and a round obstacle, with the distance computed
  from the arm's geometry in the test. The straight line is asserted to be blocked first. The
  planner's `is_valid` uses the obstacle enlarged by the most any point of the arm can move
  within half a `max_joint_step`. Every returned plan is then re-checked ten times finer against
  the true obstacle, and must never touch it.
- **Geometry:** every returned sample lies on the checked curve. A corner next to an obstacle
  gets less rounding, and one that cannot be rounded gets a full stop.
- **Limits:** random paths plus long moves that reach the speed limit; velocity and acceleration
  stay within the limits up to rounding error, and integrating them reproduces the positions.
- **Final check:** a thin obstacle that the path checks step over but a sample hits is never in
  the returned motion, also when it lies on the straight line; the planner finds the way around
  it. Every returned sample is one of the configurations `is_valid` accepted, bit for bit.
- **Honest failure:** blocked start, blocked goal, a sealed-off goal (timeout within the limit
  plus one check), `is_valid` that raises, returns `None`, or modifies its argument.
- **Edge cases:** `start == goal`, one joint, start on a joint limit, a path that reverses
  direction, every bad argument.
- **Repeatability:** same seed, same plan.
- **Before release, by hand:** the pillar scene with MoveIt, seeds 0 to 39, all solved within
  5 s. `/check_state_validity` accepts every returned sample. The planner's own time, without the
  checks, stays below 0.2 s in the median. This runs in the `manipulapy_ros` container with a
  throwaway script, and is not part of ManipulaPy or its CI.
  - Pillar: box 0.1 x 0.1 x 0.8 m, centred at (0.45, 0, 0.4) m in `panda_link0`.
  - Start: (-0.8, 0, 0, -2.0, 0, 2.0, 0.785) rad. Goal: the same with joint 1 at +0.8 rad.

## Changes outside the new module

- `plan_trajectory()` keeps its behaviour. Its docstring and the two planning guides say that it
  does not avoid obstacles in the workspace, and point to `plan_motion`.
- The new names are added to the public API golden file, the API reference, the planning guide
  and the changelog. One runnable example is added: the two-link arm from the tests, with a plot.
- `CollisionChecker` gets a warning, see below.

### `CollisionChecker` (found while preparing this)

With either bundled URDF parser it looks for mesh data under attribute names that the parsed
shapes do not have. It then has no shapes and reports every configuration as free: 58 of
58 colliding Panda poses were missed.

**It must not simply be repaired in this release.** It compares bounding boxes, so with the
attribute fixed it flagged all 342 free poses as well. `joint_trajectory()` moves every point it
flags, so the repair alone would silently distort existing users' trajectories.

In 1.6.0 it logs one warning when no shapes could be loaded, saying that `check_collision()`
will always return `False`, and the guide says the same. Return values do not change. A real
repair needs proper shape-to-shape checks and its own design.

## Left to the builder

Names of private helpers, the interval length for timing, the number of samples used to solve
each backward step, and how the tests are split into files.

## After this

1. Release 1.6.0 (the owner decides when).
2. Write the spec for `PlanTrajectory.action` in `manipulapy_ros`. `is_valid` will call MoveIt's
   `/check_state_validity`. Cancellation, stale scenes and a safety margin belong there. So does
   the controller's interpolation: a cubic spline through the returned positions and velocities
   (0.01 s apart) reached 1.66 times the acceleration limit where the acceleration jumps, although
   it strayed only 2e-5 rad. Send the accelerations too, and measure what the controller makes of
   them.
