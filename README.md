# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/boelnasr/ManipulaPy/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                                            |    Stmts |     Miss |   Branch |   BrPart |     Cover |   Missing |
|------------------------------------------------ | -------: | -------: | -------: | -------: | --------: | --------: |
| ManipulaPy/backend/jax\_backend.py              |      269 |      269 |       46 |        0 |      0.0% |    38-701 |
| ManipulaPy/backend/torch\_backend.py            |      327 |      327 |      112 |        0 |      0.0% |    38-732 |
| ManipulaPy/urdf/visualization/pybullet\_viz.py  |        8 |        8 |        0 |        0 |      0.0% |      9-46 |
| ManipulaPy/urdf/visualization/trimesh\_viz.py   |       95 |       86 |       54 |        0 |      6.0% |22-24, 33-66, 75-112, 121-122, 132-189 |
| ManipulaPy/urdf/geometry/primitives.py          |       59 |       53 |        8 |        0 |      9.0% |27-67, 87-125, 143-199, 206-241 |
| ManipulaPy/urdf/visualization/\_\_init\_\_.py   |       22 |       18 |        0 |        0 |     18.2% |30-47, 63-80 |
| ManipulaPy/urdf/scene.py                        |      157 |      101 |       52 |        1 |     29.2% |45-46, 51-52, 110, 137-141, 153-155, 186-199, 248-261, 276-305, 320-350, 368-389, 408-418, 443-473, 493-511 |
| ManipulaPy/cuda\_kernels/memory.py              |       49 |       33 |        8 |        1 |     29.8% |35-45, 55-143, 162 |
| ManipulaPy/cuda\_kernels/registry.py            |      338 |      214 |       94 |        5 |     31.2% |99-122, 132-135, 137-140, 208-265, 286-337, 345-347, 363-682, 695, 699, 766-\>exit, 814-820, 831, 889-891 |
| ManipulaPy/planning/benchmarks.py               |       83 |       53 |       24 |        2 |     31.8% |105, 121, 166-238, 263-325 |
| ManipulaPy/urdf/\_pybullet.py                   |       67 |       39 |       26 |        4 |     34.4% |35-37, 62-76, 95, 105-108, 133-150 |
| ManipulaPy/cuda\_kernels/trajectory\_kernels.py |      160 |      102 |       28 |        1 |     34.6% |92-1092, 1141, 1247-1299 |
| ManipulaPy/urdf/xacro.py                        |       77 |       44 |       18 |        1 |     37.9% |54-76, 107-\>135, 169-187, 215-270, 283-284 |
| ManipulaPy/\_\_init\_\_.py                      |      145 |       76 |       62 |        6 |     40.1% |59-65, 223-\>228, 273-\>275, 275-\>277, 277-\>280, 307-332, 342-343, 353-354, 371-379, 395-412, 423-477, 482, 491-\>exit |
| ManipulaPy/planning/\_plotting.py               |      123 |       65 |       20 |        3 |     45.5% |51-56, 62, 98-146, 172-176, 218-297 |
| ManipulaPy/urdf/modifiers.py                    |      296 |      135 |      142 |       32 |     48.6% |85-98, 115-126, 155, 157-\>159, 159-\>161, 162, 164, 186-212, 237, 258-268, 285-296, 319-340, 361, 364-\>359, 401-405, 426, 440-444, 459-473, 498, 504, 505-\>510, 527-533, 540-\>557, 576-\>587, 581-\>583, 583-\>585, 587-\>595, 596, 606-624, 646, 650-\>654, 654-\>exit, 655-\>exit, 664, 668-\>exit, 689-695, 701-\>703, 703-\>705, 707-\>exit, 710-\>exit, 720-721, 748-766, 780-795 |
| ManipulaPy/planning/\_host.py                   |       64 |       23 |       26 |        3 |     53.3% |50-56, 67-79, 93, 103, 105 |
| ManipulaPy/backend/cupy\_backend.py             |       85 |       36 |        0 |        0 |     57.6% |56, 59, 62, 65, 68, 71, 75, 78, 81, 84, 87, 92, 95, 99, 102, 105, 108, 111, 114, 117, 120, 123, 126, 129, 132, 136, 139, 142, 145, 148, 151, 154, 157, 161, 167, 171 |
| ManipulaPy/sim/\_safety.py                      |      213 |       77 |       66 |       15 |     57.7% |33-34, 37-40, 48, 61, 89-\>98, 94-95, 154-167, 172, 189, 194-224, 229-249, 272-283, 287-288, 290-291, 298-305, 322, 332-335, 348-351, 371-375, 406-409 |
| ManipulaPy/urdf\_processor.py                   |      163 |       61 |       30 |        5 |     58.5% |120-124, 144-145, 157, 165, 173-179, 225-232, 256-281, 300, 370, 387-415, 428-429, 441, 453, 559, 580-\>583, 584-587, 589, 668, 677-678, 719, 744 |
| ManipulaPy/vision.py                            |      317 |      101 |       74 |       10 |     67.0% |113-129, 154-165, 188-190, 342-347, 409-415, 543-560, 582, 593-\>607, 596, 695-696, 717-718, 724, 738, 741, 748, 782-835, 845-856, 864-882, 888-902, 915-918, 928-929 |
| ManipulaPy/cuda\_kernels/field\_kernels.py      |       55 |       18 |        6 |        2 |     67.2% |18, 149, 173-218 |
| ManipulaPy/cuda\_kernels/\_runtime.py           |       89 |       26 |       36 |        5 |     68.8% |50-72, 98-160, 332, 342-\>exit, 353, 492-\>475 |
| ManipulaPy/urdf/types.py                        |      318 |       76 |       34 |        4 |     73.3% |41-47, 152-166, 171, 175-177, 181, 216-239, 276-278, 283, 295-307, 325-327, 331, 370, 383, 403-406, 419-421, 425, 442-\>exit, 447-449, 457-458, 571, 575-577, 602-604, 727-733, 779-784, 849, 853-855 |
| ManipulaPy/sim/rendering.py                     |      116 |       23 |       34 |        7 |     77.3% |49, 56, 72-74, 136, 249-275, 288-\>exit, 326-343 |
| ManipulaPy/kinematics/ik.py                     |      249 |       38 |       90 |       15 |     80.2% |75, 319, 334, 446, 457, 459-464, 489, 499-527, 582, 592-595, 613, 631, 636-\>578, 648, 698-\>701 |
| ManipulaPy/sim/simulation.py                    |      238 |       36 |       44 |        9 |     81.2% |97, 155, 157, 216, 236-248, 266, 270-279, 414, 416-418, 468-470, 516-517, 549-\>554, 556-569, 572-573 |
| ManipulaPy/urdf/core.py                         |      482 |       86 |      138 |       18 |     81.9% |71-\>77, 140-144, 170-295, 309-\>319, 316, 357, 379, 386, 393, 422, 559, 590, 642-\>646, 676, 695-\>694, 704-\>703, 721, 777, 807, 842, 873-877, 1187-1189, 1205-1207, 1213, 1217, 1263-1271 |
| ManipulaPy/urdf/parser.py                       |      321 |       37 |      126 |       26 |     82.8% |102-104, 114-115, 116-\>119, 180, 186-\>184, 252-\>254, 262-265, 305, 322-335, 339, 352-356, 364, 477, 505-\>509, 512, 540, 546-\>550, 553, 805-808, 915, 922, 927-\>930, 942, 947-\>954 |
| ManipulaPy/cuda\_kernels/\_\_init\_\_.py        |       17 |        2 |        2 |        1 |     84.2% |     90-91 |
| ManipulaPy/urdf/resolver.py                     |      330 |       40 |      172 |       20 |     84.9% |97-98, 117-\>115, 122-125, 133-\>131, 139-161, 179, 189-\>exit, 191-\>193, 197-\>exit, 245, 441, 444, 459-460, 495-496, 514-515, 531-\>536, 546-549, 566, 606, 625, 633-634, 646-653, 675, 684 |
| ManipulaPy/planning/trajectory.py               |      279 |       36 |       76 |       11 |     85.1% |40-76, 100, 162-\>165, 253, 263, 269, 281, 392-\>400, 430, 700, 729-\>731, 731-\>733, 778 |
| ManipulaPy/urdf/validation.py                   |      367 |       38 |      208 |       22 |     86.8% |35, 183-191, 235-239, 251, 259, 268, 279-\>281, 288, 293, 300-\>311, 305, 313, 326-327, 343, 368-369, 424, 434, 441, 450-451, 466-485, 707, 763, 882-889, 914 |
| ManipulaPy/sim/\_runtime.py                     |       35 |        2 |       12 |        3 |     89.4% |60-\>62, 69, 75 |
| ManipulaPy/dynamics/cache.py                    |       31 |        3 |       10 |        1 |     90.2% |     41-44 |
| ManipulaPy/backend/\_\_init\_\_.py              |       83 |        6 |       22 |        4 |     90.5% |97, 99, 128, 147, 159, 179 |
| ManipulaPy/planning/trajectory\_planning.py     |      244 |       14 |       86 |       10 |     91.5% |103-\>105, 108-110, 285-287, 307, 406-\>412, 434, 436, 446, 527-528, 569, 698, 777 |
| ManipulaPy/planning/\_kernels.py                |       35 |        2 |        2 |        1 |     91.9% |     66-68 |
| ManipulaPy/urdf/geometry/mesh\_loader.py        |      104 |        7 |       46 |        5 |     92.0% |48-49, 61, 133-\>123, 137, 156, 193-195 |
| ManipulaPy/perception.py                        |       70 |        3 |       14 |        3 |     92.9% |216-217, 256, 279-\>exit |
| ManipulaPy/singularity/singularity\_analysis.py |       88 |        6 |       10 |        1 |     92.9% |225-238, 320 |
| ManipulaPy/kinematics/serial\_manipulator.py    |       47 |        2 |       10 |        2 |     93.0% |  105, 113 |
| ManipulaPy/kinematics/trac\_ik.py               |      275 |       10 |       76 |        9 |     94.6% |165-\>exit, 205-\>218, 209-\>205, 219-233, 263-271, 276, 341, 369-\>497, 560 |
| ManipulaPy/control/metrics.py                   |      154 |        5 |       42 |        5 |     94.9% |31, 35, 48, 172, 237 |
| ManipulaPy/planning/collision\_host.py          |       46 |        1 |       20 |        2 |     95.5% |76-\>86, 149 |
| ManipulaPy/utils/so3.py                         |      107 |        3 |        6 |        2 |     95.6% |115, 155-156 |
| ManipulaPy/potential\_field/collision.py        |       99 |        2 |       40 |        4 |     95.7% |99-\>102, 107, 114-\>116, 130 |
| ManipulaPy/utils/se3.py                         |       94 |        3 |        2 |        1 |     95.8% |26, 102-103 |
| ManipulaPy/kinematics/ik\_helpers.py            |      127 |        1 |       48 |        6 |     96.0% |68-\>72, 87-\>89, 89-\>91, 91-\>104, 95-\>97, 470 |
| ManipulaPy/sim/controllers.py                   |       74 |        2 |       12 |        1 |     96.5% |32-39, 68-\>exit |
| ManipulaPy/dynamics/forces.py                   |       49 |        2 |       10 |        0 |     96.6% |     23-24 |
| ManipulaPy/backend/numpy\_backend.py            |      100 |        3 |        4 |        0 |     97.1% |192, 208, 214 |
| ManipulaPy/control/manipulator\_controller.py   |       77 |        1 |       10 |        1 |     97.7% |       112 |
| ManipulaPy/control/robust\_adaptive.py          |       89 |        1 |       14 |        1 |     98.1% |        71 |
| ManipulaPy/control/\_\_init\_\_.py              |       52 |        0 |       14 |        1 |     98.5% | 125-\>127 |
| ManipulaPy/sim/joint\_mapping.py                |       55 |        0 |       16 |        1 |     98.6% | 120-\>122 |
| ManipulaPy/dynamics/mass\_matrix.py             |       56 |        0 |       16 |        1 |     98.6% | 129-\>132 |
| ManipulaPy/control/computed\_torque.py          |      111 |        0 |       16 |        1 |     99.2% | 279-\>283 |
| ManipulaPy/collision.py                         |      307 |        2 |       94 |        1 |     99.3% |200-\>206, 562-563 |
| ManipulaPy/motion\_planner.py                   |      347 |        1 |      104 |        1 |     99.6% |       431 |
| ManipulaPy/\_joint\_limits.py                   |        3 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/backend/\_platform.py                |        5 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/backend/base.py                      |        3 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/control/kalman.py                    |       65 |        0 |        4 |        0 |    100.0% |           |
| ManipulaPy/control/mpc.py                       |       88 |        0 |       14 |        0 |    100.0% |           |
| ManipulaPy/control/pid.py                       |       48 |        0 |        8 |        0 |    100.0% |           |
| ManipulaPy/dynamics/\_\_init\_\_.py             |        9 |        0 |        2 |        0 |    100.0% |           |
| ManipulaPy/dynamics/id\_fd.py                   |       30 |        0 |        4 |        0 |    100.0% |           |
| ManipulaPy/dynamics/manipulator\_dynamics.py    |       27 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/dynamics/rnea.py                     |       48 |        0 |        6 |        0 |    100.0% |           |
| ManipulaPy/ik\_helpers.py                       |        1 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/kinematics/\_\_init\_\_.py           |       11 |        0 |        2 |        0 |    100.0% |           |
| ManipulaPy/kinematics/fk.py                     |       33 |        0 |        8 |        0 |    100.0% |           |
| ManipulaPy/kinematics/jacobian.py               |       30 |        0 |       10 |        0 |    100.0% |           |
| ManipulaPy/kinematics/velocity.py               |       19 |        0 |        4 |        0 |    100.0% |           |
| ManipulaPy/path\_planning.py                    |        3 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/planning/\_\_init\_\_.py             |        6 |        0 |        2 |        0 |    100.0% |           |
| ManipulaPy/planning/trajectory\_dynamics.py     |      105 |        0 |       18 |        0 |    100.0% |           |
| ManipulaPy/potential\_field/\_\_init\_\_.py     |        4 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/potential\_field/adjacency.py        |       12 |        0 |        8 |        0 |    100.0% |           |
| ManipulaPy/potential\_field/fields.py           |       78 |        0 |        6 |        0 |    100.0% |           |
| ManipulaPy/sim/\_\_init\_\_.py                  |        5 |        0 |        2 |        0 |    100.0% |           |
| ManipulaPy/singularity/\_\_init\_\_.py          |        7 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/trac\_ik.py                          |        1 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/urdf/\_\_init\_\_.py                 |        8 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/urdf/\_\_main\_\_.py                 |       21 |        0 |        2 |        0 |    100.0% |           |
| ManipulaPy/urdf/geometry/\_\_init\_\_.py        |        3 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/utils/\_\_init\_\_.py                |        4 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/utils/screw.py                       |       57 |        0 |       16 |        0 |    100.0% |           |
| ManipulaPy/utils/time\_scaling.py               |        4 |        0 |        0 |        0 |    100.0% |           |
| **TOTAL**                                       | **9672** | **2459** | **2728** |  **297** | **72.0%** |           |


## Setup coverage badge

Below are examples of the badges you can use in your main branch `README` file.

### Direct image

[![Coverage badge](https://raw.githubusercontent.com/boelnasr/ManipulaPy/python-coverage-comment-action-data/badge.svg)](https://htmlpreview.github.io/?https://github.com/boelnasr/ManipulaPy/blob/python-coverage-comment-action-data/htmlcov/index.html)

This is the one to use if your repository is private or if you don't want to customize anything.

### [Shields.io](https://shields.io) Json Endpoint

[![Coverage badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/boelnasr/ManipulaPy/python-coverage-comment-action-data/endpoint.json)](https://htmlpreview.github.io/?https://github.com/boelnasr/ManipulaPy/blob/python-coverage-comment-action-data/htmlcov/index.html)

Using this one will allow you to [customize](https://shields.io/endpoint) the look of your badge.
It won't work with private repositories. It won't be refreshed more than once per five minutes.

### [Shields.io](https://shields.io) Dynamic Badge

[![Coverage badge](https://img.shields.io/badge/dynamic/json?color=brightgreen&label=coverage&query=%24.message&url=https%3A%2F%2Fraw.githubusercontent.com%2Fboelnasr%2FManipulaPy%2Fpython-coverage-comment-action-data%2Fendpoint.json)](https://htmlpreview.github.io/?https://github.com/boelnasr/ManipulaPy/blob/python-coverage-comment-action-data/htmlcov/index.html)

This one will always be the same color. It won't work for private repos. I'm not even sure why we included it.

## What is that?

This branch is part of the
[python-coverage-comment-action](https://github.com/marketplace/actions/python-coverage-comment)
GitHub Action. All the files in this branch are automatically generated and may be
overwritten at any moment.