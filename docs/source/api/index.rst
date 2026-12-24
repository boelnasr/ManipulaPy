.. _api-index:

===================
API Reference Guide
===================

Look up class constructors, method signatures, parameters, and return values.
For runnable examples, see the :doc:`tutorials <../tutorials/index>`.
For implementation details, browse the :ref:`user_guide_index`.

---------------
Module Overview
---------------

.. toctree::
   :maxdepth: 1
   :caption: Core Modules

   kinematics
   dynamics
   path_planning
   motion_planner
   collision
   control
   trac_ik
   ik_helpers
   utils
   backend
   urdf
   urdf_processor

.. toctree::
   :maxdepth: 1
   :caption: Planning & Simulation

   simulation
   potential_field
   cuda_kernels

.. toctree::
   :maxdepth: 1
   :caption: Perception Modules

   perception
   vision

.. toctree::
   :maxdepth: 1
   :caption: Analysis Tools

   singularity

-------------------------
How to Use This Reference
-------------------------

- **Module headers** show the import path: e.g., ``ManipulaPy.control.ManipulatorController``

- **Function signatures** are exact and include optional/default parameters

- **Class attributes** and properties are listed, with docstrings if provided

- **Backend compatibility** (NumPy / CuPy / PyTorch / JAX) is noted where applicable — see :doc:`backend`

- **Examples** may be included for select methods/classes

----------------
Quick Navigation
----------------

- :ref:`genindex` – Alphabetical list of all documented symbols
- :ref:`modindex` – Index of Python modules
- :ref:`search` – Full-text search across the documentation
