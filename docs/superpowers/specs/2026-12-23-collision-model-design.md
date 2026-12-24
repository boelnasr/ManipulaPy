# Built-in collision check for `plan_motion`

## Status
Approved by the owner on 2026-12-23, with the recommended answers to the open questions.

## Why
`plan_motion` needs `is_valid(q) -> bool`, and ManipulaPy ships none that works.
`potential_field.CollisionChecker` reports every pose as free with the bundled
parsers and compares bounding boxes (see the motion planner design).

## Goals
- Robot against box, sphere, cylinder and convex-mesh obstacles, posed in the base
  (URDF root link) frame, metres.
- Self-collision, with a list of allowed pairs.
- A safety margin in metres.
- About 2000 checks in a few seconds on CPU.
- No new mandatory dependency (NumPy and SciPy only). Works on Windows.
- Never say "free" about geometry it could not load.

## Non-goals
- Continuous (swept) checking; the planner samples at `max_joint_step`.
- Concave exactness, point clouds, height fields, attached payloads.
- GPU batching, distance gradients, repairing `CollisionChecker`.

## Approaches
| | Accuracy | Speed (Panda) | Dependencies |
|---|---|---|---|
| A. Own GJK (NumPy) on convex hulls, bounding-sphere culling | Exact on hulls; fills concavities | 0.75 ms full check (measured) | none new |
| B. Spheres fitted to meshes, vectorised NumPy | No misses seen; 19-39 % of hull-free poses rejected | 0.4-4.6 ms self; boxes under 0.1 ms (measured) | none new |
| C. `python-fcl` (optional) | Exact, also triangle meshes | not measured | extra package |
| D. SciPy LP per hull pair | Hulls only, no margin | 1.25 ms per pair (measured) | none new |

PyPI files, checked 2026-12-23:
- `python-fcl` 0.7.0.11: wheels for Windows amd64, Linux x86_64/aarch64 and macOS,
  Python 3.11 to 3.14.
- `coal` 3.0.3: Linux and macOS wheels only. **No Windows wheel.** Rejected.
- `pybullet` 3.2.7 (already optional): Linux wheels and an sdist only.

## Recommendation
**A.** It is fast enough, exact on a clearly stated shape (the hull), needs nothing
new, and one routine covers self-collision, all obstacle types and the margin.
B is rejected: its inflation (median 19-23 mm, up to 53-68 mm) blocks valid poses.
C can be added later behind the same interface if concave parts matter.

### Prototype numbers (throwaway, one shared CPU)
- Forward kinematics, `URDF.link_fk`, all Panda links: 103-120 us per pose.
- Panda hulls: 18 to 152 vertices per link.
- Self + 5 boxes, 1 cm margin: 0.75 ms mean over 1000 random poses (about 1.5 s
  per 2000 checks).
- After sphere culling: 3.1 self pairs per pose, 120-150 us per GJK pair.
- GJK against SciPy LP: 0 disagreements in 929 overlap tests.
- Margin against analytic box-box distance, +-1 um: 0 wrong of 5398.
- Self only, other arms: crx5ia 0.8, iiwa7 0.7, ur5 1.6, xarm6 with gripper
  3.1 ms (4 runs in parallel).

## Bundled robots
28 URDFs under `ManipulaPy_data` (excluding `_source`). Collision meshes that all load:
- **9 with a plain `URDF.load`**: Panda, 5 Fanuc CRX, 3 xArm.
- **9 more if the mesh directory is found one level up** (`mesh_dir=` the parent):
  7 Universal Robots, `iiwa7.urdf`, `iiwa14.urdf`. The same `mesh_dir` breaks two
  xArm files, so it cannot be a blanket default.
- **10 not usable**: ABB, 2 Fanuc, both Jaco, both Robotiq,
  `lbr_iiwa_14_r820.urdf`, `gen3_v12.urdf`, and `gen3.urdf`.
  `gen3/meshes/EndEffector_Link.STL` is 80 bytes (truncated): `load_mesh` logs a
  warning and returns `None`. Some of the 10 have files under other paths.

The PyPI wheel has no meshes, so pip users must supply them.

## Public interface
New module `ManipulaPy/collision.py`:

```python
@dataclass(frozen=True)
class Box:      size: ArrayLike; pose: np.ndarray; name: str        # m, full sides
@dataclass(frozen=True)
class Sphere:   radius: float; center: ArrayLike; name: str
@dataclass(frozen=True)
class Cylinder: radius: float; length: float; pose: np.ndarray; name: str  # axis = z
@dataclass(frozen=True)
class ConvexMesh: vertices: ArrayLike; pose: np.ndarray; name: str  # hull is used

class CollisionModel:
    def __init__(
        self,
        urdf: URDF | str | Path,
        joint_names: Sequence[str],               # order of q
        *,
        fixed_positions: Mapping[str, float] | None = None,  # e.g. fingers
        obstacles: Sequence[Obstacle] = (),
        allowed_pairs: Iterable[tuple[str, str]] = (),  # link or obstacle names
        margin: float = 0.0,                      # m
        mesh_dir: str | Path | None = None,
    ) -> None: ...

    def is_valid(self, q: np.ndarray) -> bool: ...
    def colliding_pairs(self, q: np.ndarray) -> list[tuple[str, str]]: ...
```

Use: `plan_motion(start, goal, model.is_valid, joint_limits=...)`.
Obstacles are fixed after construction; build a new model when the scene changes.

## How it works
1. Construction: load every `<collision>` element (the builtin parser; never
   visuals). One hull per element, in the link frame (`scipy.spatial.ConvexHull`).
   Primitives keep their exact support function, no tessellation.
2. Pairs: every link against every obstacle, and every link pair, minus
   - links joined by fixed joints (one body),
   - bodies joined by one moving joint,
   - `allowed_pairs`.
3. Check: FK once; bounding-sphere test; GJK on the pairs that are left, stopping at
   the first pair with distance <= `margin`.
4. GJK that does not converge (iteration cap, degenerate simplex) counts as
   **in collision**.

The margin applies to self pairs and obstacles alike.

## Failure modes
All raise at construction, naming the link and file:
- mesh file missing, unreadable, truncated or empty (`load_mesh` returns `None`);
- unresolved `package://` path;
- `.dae` without `trimesh`;
- no collision geometry on the whole robot;
- degenerate (flat) mesh that has no 3-D hull;
- unknown joint, link or obstacle name; duplicate names;
- an actuated, non-mimic joint in neither `joint_names` nor `fixed_positions`;
- negative margin, non-positive size, pose that is not a rigid transform.

At check time, a wrong shape or non-finite `q` raises `ValueError`.
Links with no `<collision>` element are not checked; the docs must say so.

Known limits to document:
- Hulls over-report near concave parts. On the xArm gripper 4 finger-knuckle pairs
  touch in over 95 % of random poses, so users must list them in `allowed_pairs`.
  Without that, `plan_motion` says `start_invalid`; `colliding_pairs` shows why.
- A thin obstacle can slip between two path samples. Use a margin.
- The check is only as good as the URDF's collision meshes.

## Tests and acceptance
Ground truth comes from mathematics or independent code, not from this module.
- Box-box, sphere-box, sphere-sphere, cylinder-plane face, cylinder-cylinder
  (parallel): closed-form distance; decision flips within 1 um of it.
- Random convex hulls: overlap agrees with a SciPy LP feasibility test.
- A 2-link test URDF of boxes: hand-computed angles where it hits an obstacle and
  itself.
- Panda against PyBullet closest points on the same collision meshes, skipped if
  PyBullet is absent; disagreements only within a stated tolerance of contact.
- Every error in "Failure modes" has a test, including an 80-byte STL.
- The robot list above is a test, so a broken mesh cannot go unnoticed.
- `plan_motion` around a box on the Panda returns a plan; a fine independent check
  (LP or PyBullet) finds no contact at the returned samples.
- Speed: count checks in tests; a benchmark script, not CI, reports ms per check.
- Tests that need meshes skip when meshes are not installed.

## Measured on the implementation (CPU, 2026-12-23; timings are wall clock on a shared machine, so noisy)
- `Benchmark/collision_benchmark.py`, Panda, 2000 poses: 0.21 ms per check (self), 0.23 ms (self + 5 boxes, 1 cm).
- Review, `plan_motion` past a pillar, 1 cm margin, 10 seeds each on Panda, CRX10iA, CRX5iA, xArm6 (with and without gripper): 50/50 plans, median 0.62-1.06 s; between samples at least 9.58 mm clear.
- Review against own FK, SciPy hulls and NNLS distance: 0 pose differences on Panda, CRX10iA, xArm6 (100 each), xArm6 with gripper (60);
  Panda floor slabs placed down to 10 nm from the margin 0 wrong of 1080, spheres and cylinders 0 wrong of 2542 pair decisions (98 within 30 um of the margin skipped).

## Not verified
- `python-fcl` speed and licence; Windows and macOS runs of the prototype.
- Curved shapes (sphere, cylinder) in GJK: the prototype tested hulls and boxes.
- Prototype obstacles against ground truth on the full robot, and a real plan.
- Concave error of the hull on any robot, apart from the gripper count above.

## Open questions for the owner
1. Hulls only, or `python-fcl` too? **Recommend hulls only now**; same interface
   can take a backend later.
2. Allowed pairs: manual, or sampled automatically as MoveIt's setup does?
   **Recommend manual** plus `colliding_pairs`; sampling can hide real collisions.
3. Fix the UR and iiwa mesh paths and the truncated Gen3 file? **Recommend yes,
   as a separate change**, so all 7 UR, both iiwa and Gen3 work with no `mesh_dir`.
4. Default margin? **Recommend 0.0**, with 0.01 m in every example.
5. Name `ManipulaPy.collision.CollisionModel`? **Recommend yes**, and point the old
   `CollisionChecker` warning to it.
