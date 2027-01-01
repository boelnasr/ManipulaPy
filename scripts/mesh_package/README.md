# manipulapy-meshes

The mesh files of the robots that [ManipulaPy](https://github.com/boelnasr/ManipulaPy)
bundles. The ManipulaPy package on PyPI holds the URDF files only. This package adds
the meshes next to them, so that you can show a robot, check it for collisions and
simulate it without a clone of the repository.

```bash
pip install "ManipulaPy[meshes]"
```

The package holds data only, no Python code. It has to be in the same `site-packages`
folder as ManipulaPy. If ManipulaPy is installed for the whole system and the meshes only
for your user, or in a virtual environment that uses the system's packages, the meshes
are not found. Install both in one virtual environment instead.

## Licences

The meshes are not part of ManipulaPy's AGPL-3.0-or-later licence. The licence
differs per robot: Apache-2.0, BSD-3-Clause, BSD-2-Clause or zlib. Each mesh folder,
or a folder above it, holds a `LICENSE` file, and some also a `NOTICE` file. They are
below `ManipulaPy/ManipulaPy_data/` in `site-packages`. The
[data manifest](https://github.com/boelnasr/ManipulaPy/blob/main/ManipulaPy/ManipulaPy_data/MANIFEST.md)
lists the source of every folder.

The robot makers did not publish this package and do not endorse it.
