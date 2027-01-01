# ManipulaPy Robot Data Manifest

This directory contains URDF models for 25+ robot manipulators from 7 manufacturers.

> **PyPI wheel note:** The `pip install ManipulaPy` wheel ships **URDF
> descriptions only**. Mesh files (`.stl`, `.dae`, `.obj`, `.mesh`) are
> **NOT bundled** in it, to keep it small. Install them with
> `pip install "ManipulaPy[meshes]"` (the separate data package
> `manipulapy-meshes`), or clone the repository. Without them, loading a mesh
> warns, and the collision check and the simulation of a bundled robot do not
> work.

**Repository size (with meshes):** ~177 MB
**Wheel sizes:** ManipulaPy ~440 KB, manipulapy-meshes ~55 MB
**Last Updated:** 2026-05-10

---

## 📁 Directory Structure

### Production URDFs (Ready to Use)

These folders contain compiled URDF files ready for immediate use with ManipulaPy.

```
ManipulaPy_data/
├── __init__.py          # Robot database API
├── MANIFEST.md          # This file
│
├── abb/                 # ABB industrial robots (1.1 MB)
│   ├── irb2400.urdf
│   └── meshes/
├── fanuc/               # Fanuc industrial robots (2.8 MB)
│   ├── lrmate200ib.urdf
│   ├── m16ib.urdf
│   └── meshes/
├── fanuc_crx/           # Fanuc CRX collaborative robots (42 MB)
│   ├── crx5ia.urdf, crx10ia.urdf, crx10ia_l.urdf
│   ├── crx20ia_l.urdf, crx30ia.urdf
│   └── meshes/
├── franka_panda/        # Franka Emika Panda (11 MB)
│   ├── panda.urdf
│   └── meshes/
├── kinova/              # Kinova Gen3 and Jaco (18 MB)
│   ├── gen3/, jaco/
│   └── gen3/meshes/, jaco/meshes/
├── kuka_iiwa/           # KUKA LBR iiwa robots (28 MB)
│   ├── iiwa7/, iiwa14/
│   └── meshes/
├── robotiq/             # Robotiq grippers (4.5 MB)
│   ├── robotiq_2f_85.urdf
│   ├── robotiq_2f_140.urdf
│   └── meshes/
├── universal_robots/    # Universal Robots UR series (59 MB)
│   ├── ur3/, ur5/, ur10/, ur3e/, ur5e/, ur10e/, ur16e/
│   └── meshes/
├── xarm/                # UFactory xArm series (5.2 MB)
│   ├── xarm6_robot.urdf
│   ├── xarm6_robot_white.urdf
│   ├── xarm6_with_gripper.urdf
│   ├── xarm_description/meshes/
│   └── xarm_gripper/meshes/
│
└── _source/             # ROS source packages (for developers)
    └── (see below)
```

### Source Packages (Xacro/ROS Developers)

The `_source/` directory contains ROS package structures with xacro source files for developers who need to customize robot models.

```
_source/
├── fanuc_crx_description/      # CRX series xacro sources (560 KB)
│   ├── urdf/*.xacro            # Xacro macro files
│   ├── robot/*.urdf.xacro      # Top-level robot definitions
│   ├── launch/, rviz/          # ROS launch and visualization configs
│   ├── meshes/                 # Meshes (smaller, symbolic copies)
│   └── package.xml             # ROS package metadata
├── fanuc_lrmate_description/   # LRMate series xacro sources (212 KB)
├── fanuc_m10_description/      # M10 series xacro sources (128 KB)
├── fanuc_m20_description/      # M20 series xacro sources (212 KB)
├── fanuc_r1000ia_description/  # R1000iA series xacro sources (128 KB)
├── fanuc_r2000_description/    # R2000 series xacro sources (128 KB)
├── ur_description/             # UR masses and inertias (BSD-3-Clause)
├── franka_description/         # Panda and hand masses and inertias (Apache-2.0)
├── xarm_description/           # xArm6 masses and inertias (BSD-3-Clause)
├── kortex_description/         # Gen3 masses and inertias (BSD-3-Clause)
├── robotiq_description/        # 2F-85 masses and inertias (BSD-3-Clause)
├── robotiq_isaacsim_assets/    # 2F-140 masses and inertias (CC BY 4.0)
└── lbr_iiwa7_r800_description/ # iiwa 7 masses and inertias, CAD estimate by lbr-stack (Apache-2.0)
```

The last seven hold only the files that the masses and inertias of our URDFs come from, unchanged, with their licences. `tests/test_bundled_robot_data.py` compares the URDFs with them and names the vendor commits.

**Note:** The `_source/` folder contains ROS packages with xacro files. If you just need to use a robot, use the production URDFs above. If you need to modify or customize robot definitions, these packages provide the source files.

---

## 🤖 Available Robots

"No mass data" means that the vendor publishes none that we know of. Kinematics
work, but gravity, mass matrix, inverse and forward dynamics are not meaningful.
In Python, `get_robot_info(name).get('mass_data')` gives the same note.

### Universal Robots (7 models)
- **ur3** - 6-DOF, 3 kg payload, 500 mm reach
- **ur5** - 6-DOF, 5 kg payload, 850 mm reach
- **ur10** - 6-DOF, 10 kg payload, 1300 mm reach
- **ur3e** - 6-DOF e-Series, 3 kg payload, 500 mm reach
- **ur5e** - 6-DOF e-Series, 5 kg payload, 850 mm reach
- **ur10e** - 6-DOF e-Series, 12.5 kg payload, 1300 mm reach
- **ur16e** - 6-DOF e-Series, 16 kg payload, 900 mm reach

### Franka Emika (1 model)
- **panda** (alias: franka_panda) - 7-DOF, 3 kg payload, 855 mm reach

### KUKA (2 models)
- **iiwa7** - 7-DOF, 7 kg payload, 800 mm reach. The [lbr-stack CAD estimate](https://github.com/lbr-stack/lbr_iiwa7_r800_description/blob/88bd934/urdf/lbr_iiwa7_r800_macro.xacro) totals 23.9 kg. Agreement with the brochure does not establish the accuracy of individual link masses, centres of mass or inertias.
- **iiwa14** (alias: kuka_iiwa) - 7-DOF, 14 kg payload, 820 mm reach

The `effort` limits of the three iiwa files are the maximum joint torques in the
axis data of KUKA's [LBR iiwa brochure](https://www.croris.hr/oprema/oprema/file/4782/download),
A1 to A7: 176, 176, 110, 110, 110, 40, 40 Nm for the 7 R800 and 320, 320, 176,
176, 110, 40, 40 Nm for the 14 R820. Fraunhofer's robot profiles list the same
torques for the [iiwa 7](https://websites.fraunhofer.de/aroundrobots/wp-content/uploads/2021/03/robot_kuka_iiwa7.json)
and the [iiwa 14](https://websites.fraunhofer.de/aroundrobots/wp-content/uploads/2021/03/robot_kuka_iiwa_14.json).
The 200 Nm in lbr-stack's `joint_limits.yaml` files is the same for every joint
and is not used.

### Kinova (3 models)
- **gen3** (alias: kinova_gen3) - 7-DOF, 4 kg payload, 902 mm reach
- **jaco_6dof** - 6-DOF, 1.6 kg payload, 900 mm reach
- **jaco_7dof** - 7-DOF, 1.6 kg payload, 900 mm reach

Both Jaco files omit zero-size collision boxes on the fixed `root` and
`*_end_effector` frames. Kinova defines these as an [empty root](https://github.com/Kinovarobotics/kinova-ros/blob/924781d/kinova_description/urdf/j2s6s300_standalone.xacro)
and a [virtual link](https://github.com/Kinovarobotics/kinova-ros/blob/924781d/kinova_description/urdf/kinova_common.xacro).
The base, arm, hand and fingers retain their collision meshes.

### Fanuc (7 models)
- **fanuc_lrmate** - LR Mate 200iB, 6-DOF, 5 kg payload, 704 mm reach. **No mass data**
- **fanuc_m16ib** - M-16iB, 6-DOF, 16 kg payload, 1885 mm reach. **No mass data**
- **crx5ia** - CRX-5iA collaborative, 6-DOF, 5 kg payload, 994 mm reach
- **crx10ia** - CRX-10iA collaborative, 6-DOF, 10 kg payload, 1249 mm reach
- **crx10ia_l** - CRX-10iA/L long reach, 6-DOF, 10 kg payload, 1418 mm reach
- **crx20ia_l** - CRX-20iA/L, 6-DOF, 20 kg payload, 1418 mm reach
- **crx30ia** - CRX-30iA heavy payload, 6-DOF, 30 kg payload, 1756 mm reach (1889 mm at 25 kg)

### ABB (1 model)
- **abb_irb2400** - IRB 2400, 6-DOF, 7-20 kg payload, 1550 mm reach. **No mass data**

### UFactory (2 models)
- **xarm6** - xArm6, 6-DOF, 5 kg payload, 700 mm reach
- **xarm6_gripper** - xArm6 with gripper, 6-DOF, 5 kg payload, 700 mm reach

### Robotiq (2 models)
- **robotiq_2f_85** - 2F-85 adaptive gripper, 85 mm stroke
- **robotiq_2f_140** - 2F-140 adaptive gripper, 140 mm stroke. The links total 0.892 kg **without the coupling**. For the load on a robot wrist, add the weight of the coupling.

The mass tests use the [2019 e-Series manual, section 6.2.3](https://assets.robotiq.com/website-assets/support_documents/document/2F-85_2F-140_Instruction_Manual_e-Series_PDF_20190227.pdf#page=124).
It gives 0.925 kg for the 2F-85 and 1.025 kg for the 2F-140, each with coupling.
The [2021 manual](https://assets.robotiq.com/website-assets/support_documents/document/2F-85_2F-140_General_PDF_20210623.pdf#page=82)
gives 0.921 kg and 1.013 kg respectively. Both editions describe whole assemblies.
The masses and inertias of the 2F-140 are Robotiq's own, from its
[Isaac Sim asset](https://github.com/robotiq/isaacsim_assets/tree/e06a104a4f0f34540ef3bab7e55526d64ac3604c/grippers/Robotiq_2F_140),
computed from the CAD assembly without the coupling, with the flat overmolded
fingertips. They are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (`Copyright (c) 2026,
ROBOTIQ`, text in `_source/robotiq_isaacsim_assets/LICENSE`), not under ManipulaPy's
AGPL licence. ManipulaPy moved them from Robotiq's base frame into its own link
frames, wrote the principal axes as tensors, put the fingertips on the
`*_inner_finger_pad` links and rounded the numbers. Together they total 0.892 kg,
13 % below the 1.025 kg of the manual, which includes the coupling. No mass of the
coupling alone was found, so none is modelled and the datasheet check keeps an
exception for this file.

---

## 📖 Usage

### Basic Usage

```python
from ManipulaPy.ManipulaPy_data import get_robot_urdf, list_robots

# List all available robots
print(list_robots())

# Get path to a robot's URDF
urdf_path = get_robot_urdf('ur5')
urdf_path = get_robot_urdf('panda')
urdf_path = get_robot_urdf('iiwa14')

# Load robot directly with ManipulaPy
from ManipulaPy.urdf_processor import load_robot
robot = load_robot(get_robot_urdf('ur5'))
```

### Load with Native URDF Parser

```python
from ManipulaPy.urdf import URDF
from ManipulaPy.ManipulaPy_data import get_robot_urdf

# Load URDF
robot = URDF.load(get_robot_urdf('panda'))

# Access robot properties
print(f"DOF: {robot.num_dofs}")
print(f"Joints: {robot.actuated_joint_names}")

# Forward kinematics
fk = robot.link_fk([0.0] * robot.num_dofs)

# Convert to SerialManipulator
manipulator = robot.to_serial_manipulator()
```

### Query Robot Information

```python
from ManipulaPy.ManipulaPy_data import (
    get_robot_info,
    list_manufacturers,
    get_robots_by_dof,
    print_robot_catalog
)

# Get robot details
info = get_robot_info('ur5')
print(f"Name: {info['name']}")
print(f"DOF: {info['dof']}, Payload: {info['payload']}")

# Filter by manufacturer
ur_robots = list_robots('Universal Robots')
fanuc_robots = list_robots('Fanuc')

# Filter by DOF
six_dof = get_robots_by_dof(6)
seven_dof = get_robots_by_dof(7)

# Print full catalog
print_robot_catalog()
```

---

## 🔧 Mesh Path Resolution

### Mesh Sources

These meshes are unchanged vendor files, except for one KUKA file and the
derived STL collision meshes (see below). Each folder holds the licence, and a
`NOTICE` file where there is something to note. ManipulaPy's AGPL licence does
not cover them.

| Folder | Source | Licence | Copyright |
|---|---|---|---|
| `abb/meshes/` | ros-industrial/abb `45f4769` | Apache-2.0 | see `LICENSE` |
| `fanuc/meshes/lrmate200ib/` | ros-industrial/fanuc `d8f42bd` | BSD-3-Clause | see `LICENSE` |
| `fanuc/meshes/m16ib20/` | ros-industrial/fanuc `6a710f5` | BSD-3-Clause | see `LICENSE` |
| `fanuc_crx/meshes/` | FANUC-CORPORATION/fanuc_description `0474be51dd` | Apache-2.0 | 2025, FANUC America Corporation; 2025, FANUC CORPORATION |
| `franka_panda/meshes/` | frankaemika/franka_ros `a7ef064` | Apache-2.0 | 2017 Franka Emika GmbH (`NOTICE`) |
| `kinova/jaco/meshes/` | Kinovarobotics/kinova-ros `924781d` | BSD-3-Clause | see `LICENSE` |
| `kinova/gen3/meshes/` (without `v12/`) | Kinovarobotics/ros_kortex `831d8d9303` | BSD-3-Clause | 2018, Kinova inc. |
| `kinova/gen3/meshes/v12/` | Kinovarobotics/ros2_kortex `b2aa46b` | BSD-3-Clause | see `LICENSE` |
| `kuka_iiwa/meshes/iiwa7/`, `iiwa14/` | IFL-CAMP/iiwa_stack `44f9d13c1b` | BSD-2-Clause | see `LICENSE` |
| `kuka_iiwa/meshes/lbr_iiwa_14_r820/` | ros-industrial/kuka_experimental `8d9292b` | Apache-2.0 | see `LICENSE` |
| `robotiq/meshes/` | ros-industrial/robotiq `45196f6` | BSD-2-Clause | see `LICENSE` |
| `universal_robots/meshes/` | ros-industrial/universal_robot `39ad110` | BSD-3-Clause | none named in the licence file |
| `xarm/xarm_description/meshes/xarm6/visual/` | xArm-Developer/xarm_ros `64ee0e91d4` | BSD-3-Clause | 2018, UFACTORY Inc. |
| `xarm/xarm_description/meshes/xarm6/collision/` | bulletphysics/bullet3 `83fbd60`; the shapes presumably come from UFACTORY's meshes | zlib (`LICENSE`), and UFACTORY's BSD-3-Clause (`LICENSE.ufactory`) | see the licence files |
| `xarm/xarm_gripper/meshes/` | xArm-Developer/xarm_ros `93f22e0` | BSD-3-Clause | 2018, UFACTORY Inc. |

- `lbr_iiwa_14_r820/visual/base_link.dae` had null bytes and leftover text after
  its end, so no XML parser could read it. They were cut off.
- The STL files in `kinova/jaco/meshes/collision/` and the four
  `robotiq/meshes/collision/robotiq_arg2f_85_*.stl` files are derived from the
  `.dae` files of the same name, so that `CollisionModel` needs no `pycollada`.
  The vendors' licences apply to them too. Only the `<collision>` entries of the
  URDFs use them; the `.dae` files are kept.
  - Binary STL with every triangle, not simplified, the vertices bit for bit as
    float32. Face normals are computed from the triangles.
  - The node transforms (all identity) and the units (1, so the 2F-85 files stay
    in millimetres, with `scale="0.001"` in the URDF) are applied.
  - `<up_axis>` is not applied, although four Jaco files and the four 2F-85
    files declare `Y_UP`. Their coordinates are already in the link frames: they
    end at the next joint, and match the `Z_UP` visual meshes of the 2F-85.
- `gen3_v12.urdf` shares six meshes with `gen3.urdf`. They match Kinova's own
  files for this version to about 1 mm.

`scripts/build_mesh_wheel.py` builds `manipulapy-meshes` from the mesh files that
the URDFs here use, with their licence and notice files.

### Universal Robots URDFs

Universal Robots URDFs use `package://` URIs for mesh references:

```xml
<mesh filename="package://ur_description/meshes/ur5/visual/base.dae"/>
```

**Resolution:** When the meshes are there, the native ManipulaPy URDF parser's
`PackageResolver` resolves these paths automatically:

```python
from ManipulaPy.urdf import URDF
from ManipulaPy.ManipulaPy_data import get_robot_urdf

# Works in a repo checkout and with `pip install "ManipulaPy[meshes]"`.
# Without the meshes the URDF still loads, but `package://...` references
# resolve to nothing, and each one is reported in a warning.
robot = URDF.load(get_robot_urdf('ur5'))
```

The resolver searches:
1. Explicit package map
2. Environment variables (ROS_PACKAGE_PATH, AMENT_PREFIX_PATH, MANIPULAPY_PACKAGE_PATH)
3. Parent directories of the URDF file
4. ROS package discovery (rospack/ament_index if available)

### Custom Package Mapping

If needed, you can configure custom package paths:

```python
from ManipulaPy.urdf import URDF, PackageResolver

# Create custom resolver
resolver = PackageResolver()
resolver.add_package('ur_description', '/path/to/ur_description')

# Load with custom resolver
robot = URDF.load(urdf_path, resolver=resolver)
```

---

## 📝 Adding New Robots

To add a new robot to the database:

1. **Add robot files:**
   ```
   ManipulaPy_data/
   └── manufacturer_name/
       ├── model_name/
       │   └── model_name.urdf
       └── meshes/
           ├── visual/
           └── collision/
   ```

2. **Update database in `__init__.py`:**
   ```python
   ROBOT_DATABASE = {
       'robot_key': {
           'name': 'Robot Full Name',
           'manufacturer': 'Manufacturer Name',
           'dof': 6,
           'payload': '10 kg',
           'reach': '1000 mm',
           'urdf': 'manufacturer_name/model_name/model_name.urdf',
           'description': 'Brief description',
       },
       # ... existing robots
   }
   ```

3. **Test availability:**
   ```python
   from ManipulaPy.ManipulaPy_data import check_robot_available
   assert check_robot_available('robot_key')
   ```

---

## 🧪 Validation

Validate all robot assets:

```python
from ManipulaPy.ManipulaPy_data import ROBOT_DATABASE, check_robot_available

# Check all robots
for robot in ROBOT_DATABASE:
    status = "✓" if check_robot_available(robot) else "✗"
    print(f"{status} {robot}")
```

---

## 📊 Statistics

| Category | Count | Size |
|----------|-------|------|
| **Manufacturers** | 7 | - |
| **Robot Models** | 25 | - |
| **URDF Files** | 69 | - |
| **Total Size** | ~177 MB | - |

### Breakdown by Manufacturer

| Manufacturer | Models | Size |
|--------------|--------|------|
| Universal Robots | 7 | 59 MB |
| Fanuc | 7 | 45 MB |
| KUKA | 2 | 28 MB |
| Franka Emika | 1 | 11 MB |
| UFactory | 2 | 5.2 MB |
| Kinova | 3 | 18 MB |
| Robotiq | 2 | 4.5 MB |
| ABB | 1 | 1.1 MB |

---

## 🔍 Troubleshooting

### Robot Not Found

```python
ValueError: Unknown robot: 'myrobot'
```

**Solution:** Check available robots:
```python
from ManipulaPy.ManipulaPy_data import list_robots
print(list_robots())
```

### URDF File Not Found

```python
FileNotFoundError: URDF file not found: /path/to/robot.urdf
```

**Solution:** Verify the file exists:
```python
from ManipulaPy.ManipulaPy_data import get_robot_info
info = get_robot_info('ur5')
print(f"Available: {info['available']}")
print(f"Path: {info['urdf_path']}")
```

### Mesh Files Not Found

On a PyPI install, first install the meshes: `pip install "ManipulaPy[meshes]"`.
For your own robots, ensure the URDF file's parent directory is in your search path, or use the native parser which handles this automatically:

```python
from ManipulaPy.urdf import URDF
robot = URDF.load(urdf_path)  # Automatically sets up mesh paths
```

---

## 📚 Related Documentation

- **URDF Parser:** `/ManipulaPy/urdf/README.md`
- **URDF Troubleshooting:** `/ManipulaPy/urdf/TROUBLESHOOTING.md`
- **Examples:** `/Examples/intermediate_examples/`

---

## 🎯 Best Practices

1. **Use the database API** instead of hardcoding paths:
   ```python
   from ManipulaPy.ManipulaPy_data import get_robot_urdf

   # ✓ Good
   urdf_path = get_robot_urdf('ur5')

   # ✗ Avoid
   urdf_path = 'ManipulaPy_data/universal_robots/ur5/ur5.urdf'
   ```

2. **Check availability** before loading:
   ```python
   from ManipulaPy.urdf import URDF
   from ManipulaPy.ManipulaPy_data import get_robot_urdf, check_robot_available

   if check_robot_available('ur5'):
       robot = URDF.load(get_robot_urdf('ur5'))
   ```

3. **Use the native parser** for best compatibility:
   ```python
   from ManipulaPy.urdf import URDF
   from ManipulaPy.ManipulaPy_data import get_robot_urdf
   robot = URDF.load(get_robot_urdf('panda'))  # NumPy 2.0+ compatible
   ```

4. **For production:** Use compiled URDFs from production folders
5. **For development:** Use xacro sources from `_source/*_description` packages

---

**Maintained by:** ManipulaPy Team
**License:** See individual robot packages for specific licenses
