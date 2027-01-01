.. _installation-guide:

==================
Installation Guide
==================

ManipulaPy 1.5.3 ships with a **lightweight default install** and a set
of **optional extras** that pull in heavy or platform-specific
dependencies on demand. Most workflows only need one or two extras.

System Requirements
===================

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Component
     - Requirement
   * - Python
     - 3.11 -- 3.14 (3.13 and 3.14 added, 3.9 and 3.10 dropped in v1.5.0)
   * - OS
     - Linux, macOS, Windows
   * - GPU (optional)
     - NVIDIA CUDA 11.x (driver >= 470) or 12.x (driver >= 525)
   * - PyBullet (optional)
     - Required only for simulation; CPU-only, no GPU needed

Default install
===============

.. code-block:: bash

   pip install ManipulaPy

This pulls in only **NumPy 2.x, SciPy, Matplotlib, Numba, Pillow, and
defusedxml** (the URDF/xacro XML parser's hardening layer).
Kinematics, dynamics, control, native URDF parsing, and CPU trajectory
generation work out of the box.

.. versionchanged:: 1.3.2
   The default install is now lightweight. Previous versions installed
   PyBullet, OpenCV, scikit-learn, and trimesh by default;
   these are now opt-in via extras.

Optional extras
===============

.. list-table::
   :header-rows: 1
   :widths: 22 53 25

   * - Extra
     - What it adds
     - Install
   * - ``[simulation]``
     - PyBullet physics simulation
     - ``pip install "ManipulaPy[simulation]"``
   * - ``[urdf]``
     - ``trimesh`` mesh loading for the native URDF backend
     - ``pip install "ManipulaPy[urdf]"``
   * - ``[meshes]``
     - Mesh files of the bundled robots (about 55 MB, licences differ per robot); without them, or a repository clone, no bundled robot can be shown, checked for collisions or simulated. Install them into the same environment as ManipulaPy itself: a ``--user`` install next to a system-wide ManipulaPy is not found
     - ``pip install "ManipulaPy[meshes]"``
   * - ``[vision]``
     - OpenCV, Ultralytics (YOLO), and PyTorch
     - ``pip install "ManipulaPy[vision]"``
   * - ``[vision-headless]``
     - ``opencv-python-headless`` + Ultralytics for CI/servers
     - ``pip install "ManipulaPy[vision-headless]"``
   * - ``[ml]``
     - PyTorch + scikit-learn (DBSCAN clustering for perception)
     - ``pip install "ManipulaPy[ml]"``
   * - ``[cuda]``
     - CuPy 13.x (``cupy-cuda12x``) for GPU-accelerated kernels (default, driver >= 525)
     - ``pip install "ManipulaPy[cuda]"``
   * - ``[gpu-cuda11]``
     - CuPy 13.x (``cupy-cuda11x``) for legacy CUDA 11.x toolchains (driver 470 - 524)
     - ``pip install "ManipulaPy[gpu-cuda11]"``
   * - ``[gpu-cuda12]``
     - Explicit CUDA 12.x alias for ``[cuda]``
     - ``pip install "ManipulaPy[gpu-cuda12]"``
   * - ``[gpu-rocm]``
     - CuPy ROCm 4.3 build for AMD GPUs
     - ``pip install "ManipulaPy[gpu-rocm]"``
   * - ``[gpu-pycuda]``
     - PyCUDA backend (alternative to CuPy)
     - ``pip install "ManipulaPy[gpu-pycuda]"``
   * - ``[pytorch]``
     - PyTorch compute backend (autodiff on the core math)
     - ``pip install "ManipulaPy[pytorch]"``
   * - ``[jax-cpu]``
     - JAX compute backend, CPU build (autodiff on the core math)
     - ``pip install "ManipulaPy[jax-cpu]"``
   * - ``[jax-cuda]``
     - JAX compute backend, CUDA 12 build (Linux only)
     - ``pip install "ManipulaPy[jax-cuda]"``
   * - ``[jax-tpu]``
     - JAX compute backend, TPU build (Linux, Python 3.12+ only)
     - ``pip install "ManipulaPy[jax-tpu]"``
   * - ``[all]``
     - All runtime extras, including CPU JAX; not the meshes
     - ``pip install "ManipulaPy[all]"``
   * - ``[minimal]``
     - Backwards-compatible pre-1.3.2 set (core + PyBullet)
     - ``pip install "ManipulaPy[minimal]"``
   * - ``[dev]``
     - Test, lint, and type-check tooling
     - ``pip install "ManipulaPy[dev]"``
   * - ``[docs]``
     - Sphinx + theme for building the documentation (needs Python 3.13+; building also needs pandoc)
     - ``pip install "ManipulaPy[docs]"``
   * - ``[ci]``
     - CI-only test deps (headless OpenCV, pytest plugins)
     - ``pip install "ManipulaPy[ci]"``

Combine extras with a comma:

.. code-block:: bash

   pip install "ManipulaPy[simulation,vision,cuda]"

GPU extras detail
=================

The default ``[cuda]`` extra installs ``cupy-cuda12x`` — the version
that ships with Ubuntu 22.04's NVIDIA apt repos. Every release
candidate runs the CuPy, PyTorch-CUDA and JAX-CUDA contracts on live
CUDA hardware before it can be published. CuPy compiles its kernels at run
time with NVRTC, so ``cupy-cuda12x`` also needs a system CUDA 12 toolkit
(12.8 or newer for Blackwell GPUs). The CI GPU runner uses the CUDA 12.9
toolkit; its PyTorch lock is built for CUDA 13.2, which needs driver 580 or
newer and a GPU of compute capability 7.5 (Turing) or newer. For older
CUDA 11.x toolchains (driver 470 – 524), use the ``[gpu-cuda11]`` extra:

.. code-block:: bash

   # CUDA 12.x (driver >= 525) -- the default `[cuda]` extra
   pip install "ManipulaPy[cuda]"

   # Legacy CUDA 11.x (driver 470 - 524)
   pip install "ManipulaPy[gpu-cuda11]"

   # AMD ROCm 4.3
   pip install "ManipulaPy[gpu-rocm]"

.. note::

   On macOS the CuPy wheels are skipped automatically
   (``sys_platform != 'darwin'``); install ManipulaPy without the GPU
   extras on Apple Silicon.

If GPU acceleration is unavailable, ManipulaPy automatically falls
back to NumPy/Numba CPU paths -- no code changes needed.

Compute backend extras
======================

.. versionadded:: 1.4.0

The core math dispatches through a single backend protocol, so these
extras select an *array library* rather than adding features. NumPy is
the default and the base install stays NumPy-only -- nothing is
imported until a backend is explicitly requested.

.. code-block:: bash

   pip install ManipulaPy                # NumPy only (default)
   pip install "ManipulaPy[pytorch]"     # + PyTorch >= 2.7.1
   pip install "ManipulaPy[jax-cpu]"     # + JAX >= 0.6 (CPU)
   pip install "ManipulaPy[jax-cuda]"    # + JAX >= 0.6 (CUDA 12, Linux only)
   pip install "ManipulaPy[jax-tpu]"     # + JAX >= 0.11.2 (TPU, Linux, Python 3.12+)
   pip install "ManipulaPy[cuda]"        # + CuPy 13.x (CUDA 12)

The PyTorch and JAX backends make ``utils``, ``kinematics``, ``dynamics``
and ``singularity`` differentiable; the remaining modules run under every
backend through host-boundary conversion and carry no gradient
guarantee. See :doc:`user_guide/Backends` for the full contract.

TPU extra
=========

.. versionadded:: 1.5.0

The ``[jax-tpu]`` extra installs ``jax[tpu]>=0.11.2``, which pins
``libtpu==0.0.48.*``. Its marker is
``sys_platform == 'linux' and python_version >= '3.12'``, so it is for
Linux and Python 3.12 or newer only; elsewhere it installs no JAX.
``[all]`` keeps CPU JAX only.

.. code-block:: bash

   pip install "ManipulaPy[jax-tpu]"

It is validated on Google Cloud TPU v5e; TPU v6e is not validated. The
float64 API is unchanged, but float64 is emulated on TPU, so TPU results
carry accuracy tiers. Error grows with the condition number; the
near-singular tier is weaker than on CPU or GPU. The Backends guide
lists :ref:`the tiers <tpu-accuracy-tiers>` and the inputs each one
covers.

Apple Silicon (M1 / M2 / M3)
============================

The default ``pip install ManipulaPy`` installs cleanly on macOS ARM --
all CPU features (kinematics, IK, dynamics, trajectory planning, native
URDF parsing, perception clustering) work natively.

PyPI does not ship a ``pybullet`` wheel for Apple Silicon, so a plain
``pip install "ManipulaPy[simulation]"`` triggers a from-source Clang
build that fails on some macOS ARM toolchains. If you need the
``[simulation]`` extra, install PyBullet from conda-forge first (it
provides prebuilt ARM64 wheels):

.. code-block:: bash

   conda create -n manipulapy python=3.11
   conda activate manipulapy
   conda install -c conda-forge pybullet
   pip install ManipulaPy            # pybullet already satisfied -- no compile

Alternatively, run ManipulaPy inside a Linux container on Apple Silicon;
installation succeeds there, including the simulation extra.

.. note::

   CUDA / GPU acceleration is not available on macOS by design -- the
   ``[cuda]`` extra is skipped automatically (``sys_platform != 'darwin'``)
   and ManipulaPy falls back to the NumPy / Numba CPU paths.

Development install
===================

.. code-block:: bash

   git clone https://github.com/boelnasr/ManipulaPy.git
   cd ManipulaPy
   pip install -e ".[dev]"

For documentation work, add ``[docs]``; for the full feature set while
developing, combine extras as needed (for example
``pip install -e ".[dev,all]"``).

Upgrading
=========

.. code-block:: bash

   pip install --upgrade ManipulaPy
   pip install --upgrade "ManipulaPy[cuda]"   # if you already use the cuda extra

When upgrading from 1.3.1 or earlier, run
``ManipulaPy.check_dependencies()`` after install to see which extras
you may now need to request explicitly -- several previously bundled
dependencies (PyBullet, OpenCV, scikit-learn, trimesh) are now
opt-in.

Verifying the install
=====================

.. code-block:: python

   import ManipulaPy
   ManipulaPy.check_dependencies()

This prints a per-feature availability table and the exact
``pip install`` command for any missing extra.

See also
========

- :doc:`getting_started/index` -- quick-start tutorial.
- :doc:`user_guide/Backends` -- choosing and using a compute backend.
- :doc:`api/index` -- full API reference.
