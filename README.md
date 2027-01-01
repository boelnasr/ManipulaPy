# Repository Coverage

[Full report](https://htmlpreview.github.io/?https://github.com/boelnasr/ManipulaPy/blob/python-coverage-comment-action-data/htmlcov/index.html)

| Name                                            |    Stmts |     Miss |   Branch |   BrPart |     Cover |   Missing |
|------------------------------------------------ | -------: | -------: | -------: | -------: | --------: | --------: |
| ManipulaPy/backend/jax\_backend.py              |      269 |      269 |       46 |        0 |      0.0% |    38-701 |
| ManipulaPy/backend/torch\_backend.py            |      327 |      327 |      112 |        0 |      0.0% |    38-732 |
| ManipulaPy/urdf/visualization/trimesh\_viz.py   |       95 |       86 |       54 |        0 |      6.0% |22-24, 33-66, 75-112, 121-122, 132-189 |
| ManipulaPy/urdf/geometry/primitives.py          |       59 |       53 |        8 |        0 |      9.0% |27-67, 87-125, 143-199, 206-241 |
| ManipulaPy/urdf/visualization/\_\_init\_\_.py   |       22 |       18 |        0 |        0 |     18.2% |32-49, 67-84 |
| ManipulaPy/urdf/scene.py                        |      157 |      101 |       52 |        1 |     29.2% |45-46, 51-52, 110, 137-141, 153-155, 186-199, 248-261, 276-305, 320-350, 368-389, 408-418, 443-473, 493-511 |
| ManipulaPy/cuda\_kernels/memory.py              |       49 |       33 |        8 |        1 |     29.8% |35-45, 55-143, 162 |
| ManipulaPy/cuda\_kernels/registry.py            |      338 |      214 |       94 |        5 |     31.2% |99-122, 132-135, 137-140, 208-265, 286-337, 345-347, 363-682, 695, 699, 766-\>exit, 814-820, 831, 889-891 |
| ManipulaPy/planning/benchmarks.py               |       83 |       53 |       24 |        2 |     31.8% |107, 123, 168-240, 265-327 |
| ManipulaPy/cuda\_kernels/trajectory\_kernels.py |      164 |      103 |       28 |        1 |     35.4% |94-1098, 1147, 1255-1307 |
| ManipulaPy/urdf/xacro.py                        |       77 |       44 |       18 |        1 |     37.9% |54-76, 107-\>135, 169-187, 215-270, 283-284 |
| ManipulaPy/urdf/\_pybullet.py                   |       74 |       39 |       26 |        4 |     39.0% |45-47, 85-99, 118, 128-131, 156-173 |
| ManipulaPy/\_\_init\_\_.py                      |      145 |       76 |       62 |        6 |     40.1% |59-65, 223-\>228, 273-\>275, 275-\>277, 277-\>280, 307-332, 342-343, 353-354, 371-379, 395-412, 423-477, 482, 491-\>exit |
| ManipulaPy/planning/\_plotting.py               |      123 |       65 |       20 |        3 |     45.5% |51-56, 62, 98-146, 172-176, 218-297 |
| ManipulaPy/urdf/modifiers.py                    |      296 |      135 |      142 |       32 |     48.6% |85-98, 115-126, 155, 157-\>159, 159-\>161, 162, 164, 186-212, 237, 258-268, 285-296, 319-340, 361, 364-\>359, 401-405, 426, 440-444, 459-473, 498, 504, 505-\>510, 527-533, 540-\>557, 576-\>587, 581-\>583, 583-\>585, 587-\>595, 596, 606-624, 646, 650-\>654, 654-\>exit, 655-\>exit, 664, 668-\>exit, 689-695, 701-\>703, 703-\>705, 707-\>exit, 710-\>exit, 720-721, 748-766, 780-795 |
| ManipulaPy/planning/\_host.py                   |       64 |       23 |       26 |        3 |     53.3% |50-56, 67-79, 93, 103, 105 |
| ManipulaPy/backend/cupy\_backend.py             |       85 |       36 |        0 |        0 |     57.6% |56, 59, 62, 65, 68, 71, 75, 78, 81, 84, 87, 92, 95, 99, 102, 105, 108, 111, 114, 117, 120, 123, 126, 129, 132, 136, 139, 142, 145, 148, 151, 154, 157, 161, 167, 171 |
| ManipulaPy/urdf\_processor.py                   |      173 |       59 |       34 |        5 |     62.3% |120-124, 144-145, 157, 165, 173-179, 225-232, 256-281, 300, 370, 387-415, 428-429, 559, 580-\>583, 584-587, 589, 699, 708-709, 750, 775 |
| ManipulaPy/sim/\_safety.py                      |      238 |       75 |       68 |       14 |     62.4% |35-36, 39-42, 50, 91-\>100, 96-97, 156-169, 174, 191, 196-226, 231-251, 274-285, 289-290, 292-293, 300-307, 385-388, 401-404, 424-428, 459-462 |
| ManipulaPy/cuda\_kernels/field\_kernels.py      |       55 |       18 |        6 |        2 |     67.2% |18, 149, 173-218 |
| ManipulaPy/vision.py                            |      353 |      109 |       86 |       14 |     67.4% |90-95, 150-166, 191-202, 225-227, 394-399, 435, 447-\>459, 450-\>459, 477-483, 612-630, 652, 663-\>677, 666, 707, 790-791, 812-813, 819, 839, 842, 850, 889-944, 954-965, 973-991, 1001-1015, 1030-1033, 1043-1044 |
| ManipulaPy/cuda\_kernels/\_runtime.py           |       89 |       26 |       36 |        5 |     68.8% |50-72, 98-160, 332, 342-\>exit, 353, 492-\>475 |
| ManipulaPy/urdf/types.py                        |      319 |       70 |       34 |        4 |     75.6% |43-49, 154-168, 173, 177-179, 183, 218-241, 278-280, 285, 297-309, 327-329, 333, 372, 385, 406-409, 422-424, 428, 445-\>exit, 450-452, 460-461, 574, 578-580, 605-607, 730-736, 787, 852 |
| ManipulaPy/sim/rendering.py                     |      116 |       23 |       34 |        7 |     77.3% |49, 56, 72-74, 136, 249-275, 288-\>exit, 326-343 |
| ManipulaPy/kinematics/ik.py                     |      249 |       37 |       90 |       14 |     80.8% |319, 334, 446, 457, 459-464, 489, 499-527, 582, 592-595, 613, 631, 636-\>578, 648, 698-\>701 |
| ManipulaPy/sim/simulation.py                    |      238 |       36 |       44 |        9 |     81.2% |97, 155, 157, 216, 236-248, 266, 270-279, 414, 416-418, 468-470, 516-517, 549-\>554, 556-569, 572-573 |
| ManipulaPy/urdf/parser.py                       |      321 |       36 |      126 |       25 |     83.2% |102-104, 114-115, 116-\>119, 184, 190-\>188, 256-\>258, 266-269, 309, 326-339, 343, 356-360, 368, 481, 509-\>513, 544, 550-\>554, 557, 809-812, 919, 926, 931-\>934, 946, 951-\>958 |
| ManipulaPy/planning/trajectory.py               |      290 |       39 |       80 |       10 |     84.1% |41-82, 106, 179-\>182, 287, 293, 305, 411-\>419, 450, 726, 755-\>757, 757-\>759, 806 |
| ManipulaPy/cuda\_kernels/\_\_init\_\_.py        |       17 |        2 |        2 |        1 |     84.2% |     90-91 |
| ManipulaPy/urdf/core.py                         |      545 |       84 |      174 |       19 |     84.6% |76-\>82, 145-149, 175-300, 314-\>324, 321, 362, 384, 391, 398, 446, 640, 723-\>727, 757, 776-\>775, 785-\>784, 802, 873, 903, 936, 967-971, 1057, 1321-1323, 1339-1341, 1397-1405 |
| ManipulaPy/urdf/resolver.py                     |      332 |       40 |      172 |       20 |     84.9% |103-104, 123-\>121, 128-131, 139-\>137, 145-167, 185, 195-\>exit, 197-\>199, 203-\>exit, 251, 453, 456, 471-472, 507-508, 526-527, 543-\>548, 558-561, 578, 618, 637, 645-646, 658-665, 687, 696 |
| ManipulaPy/sim/\_runtime.py                     |       35 |        2 |       12 |        3 |     89.4% |60-\>62, 69, 75 |
| ManipulaPy/urdf/validation.py                   |      450 |       37 |      250 |       21 |     89.4% |51, 199-207, 251-255, 267, 275, 284, 295-\>297, 304, 309, 316-\>327, 321, 329, 342-343, 359, 384-385, 440, 450, 457, 466-467, 482-501, 794, 932, 1058-1065 |
| ManipulaPy/dynamics/cache.py                    |       31 |        3 |       10 |        1 |     90.2% |     41-44 |
| ManipulaPy/backend/\_\_init\_\_.py              |       83 |        6 |       22 |        4 |     90.5% |97, 99, 128, 147, 159, 179 |
| ManipulaPy/planning/trajectory\_planning.py     |      255 |       14 |       88 |       10 |     91.8% |103-\>105, 108-110, 320-322, 342, 441-\>447, 469, 471, 481, 562-563, 604, 733, 812 |
| ManipulaPy/planning/\_kernels.py                |       35 |        2 |        2 |        1 |     91.9% |     66-68 |
| ManipulaPy/perception.py                        |       70 |        3 |       14 |        3 |     92.9% |218-219, 258, 281-\>exit |
| ManipulaPy/singularity/singularity\_analysis.py |       88 |        6 |       10 |        1 |     92.9% |225-238, 320 |
| ManipulaPy/kinematics/serial\_manipulator.py    |       47 |        2 |       10 |        2 |     93.0% |  105, 113 |
| ManipulaPy/urdf/geometry/mesh\_loader.py        |      105 |        5 |       46 |        4 |     94.0% |63, 135-\>125, 139, 158, 195-197 |
| ManipulaPy/control/metrics.py                   |      154 |        5 |       42 |        5 |     94.9% |31, 35, 48, 172, 237 |
| ManipulaPy/potential\_field/collision.py        |      225 |        8 |       92 |        8 |     95.0% |61, 83-87, 154, 273-\>278, 275-\>278, 279, 290, 297-\>299, 315 |
| ManipulaPy/utils/so3.py                         |      107 |        3 |        6 |        2 |     95.6% |115, 155-156 |
| ManipulaPy/utils/se3.py                         |       94 |        3 |        2 |        1 |     95.8% |26, 102-103 |
| ManipulaPy/kinematics/ik\_helpers.py            |      127 |        1 |       48 |        6 |     96.0% |68-\>72, 87-\>89, 89-\>91, 91-\>104, 95-\>97, 470 |
| ManipulaPy/kinematics/trac\_ik.py               |      258 |        6 |       76 |        7 |     96.1% |164-\>exit, 204-\>217, 208-\>204, 218-232, 278, 351, 379-\>507 |
| ManipulaPy/backend/numpy\_backend.py            |      100 |        4 |        4 |        0 |     96.2% |98, 192, 208, 214 |
| ManipulaPy/sim/controllers.py                   |       74 |        2 |       12 |        1 |     96.5% |32-39, 68-\>exit |
| ManipulaPy/dynamics/forces.py                   |       49 |        2 |       10 |        0 |     96.6% |     23-24 |
| ManipulaPy/control/manipulator\_controller.py   |       77 |        1 |       10 |        1 |     97.7% |       112 |
| ManipulaPy/control/robust\_adaptive.py          |       89 |        1 |       14 |        1 |     98.1% |        71 |
| ManipulaPy/urdf/\_model\_check.py               |      196 |        2 |       64 |        3 |     98.1% |162-\>161, 208, 381 |
| ManipulaPy/dynamics/rnea.py                     |      113 |        1 |       16 |        1 |     98.4% |        90 |
| ManipulaPy/control/\_\_init\_\_.py              |       52 |        0 |       14 |        1 |     98.5% | 125-\>127 |
| ManipulaPy/sim/joint\_mapping.py                |       55 |        0 |       16 |        1 |     98.6% | 120-\>122 |
| ManipulaPy/dynamics/mass\_matrix.py             |       56 |        0 |       16 |        1 |     98.6% | 129-\>132 |
| ManipulaPy/planning/trajectory\_dynamics.py     |      132 |        1 |       26 |        1 |     98.7% |        64 |
| ManipulaPy/control/computed\_torque.py          |      111 |        0 |       16 |        1 |     99.2% | 279-\>283 |
| ManipulaPy/motion\_planner.py                   |      360 |        1 |      106 |        1 |     99.6% |       454 |
| ManipulaPy/collision.py                         |      413 |        0 |      134 |        1 |     99.8% | 216-\>222 |
| ManipulaPy/\_joint\_limits.py                   |        3 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/backend/\_platform.py                |        5 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/backend/base.py                      |        3 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/control/kalman.py                    |       65 |        0 |        4 |        0 |    100.0% |           |
| ManipulaPy/control/mpc.py                       |       88 |        0 |       14 |        0 |    100.0% |           |
| ManipulaPy/control/pid.py                       |       48 |        0 |        8 |        0 |    100.0% |           |
| ManipulaPy/dynamics/\_\_init\_\_.py             |        9 |        0 |        2 |        0 |    100.0% |           |
| ManipulaPy/dynamics/id\_fd.py                   |       30 |        0 |        4 |        0 |    100.0% |           |
| ManipulaPy/dynamics/manipulator\_dynamics.py    |       27 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/ik\_helpers.py                       |        1 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/kinematics/\_\_init\_\_.py           |       11 |        0 |        2 |        0 |    100.0% |           |
| ManipulaPy/kinematics/fk.py                     |       33 |        0 |        8 |        0 |    100.0% |           |
| ManipulaPy/kinematics/jacobian.py               |       30 |        0 |       10 |        0 |    100.0% |           |
| ManipulaPy/kinematics/velocity.py               |       19 |        0 |        4 |        0 |    100.0% |           |
| ManipulaPy/path\_planning.py                    |        3 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/planning/\_\_init\_\_.py             |        6 |        0 |        2 |        0 |    100.0% |           |
| ManipulaPy/planning/collision\_host.py          |      103 |        0 |       28 |        0 |    100.0% |           |
| ManipulaPy/potential\_field/\_\_init\_\_.py     |        4 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/potential\_field/adjacency.py        |       12 |        0 |        8 |        0 |    100.0% |           |
| ManipulaPy/potential\_field/fields.py           |       78 |        0 |        6 |        0 |    100.0% |           |
| ManipulaPy/sim/\_\_init\_\_.py                  |        5 |        0 |        2 |        0 |    100.0% |           |
| ManipulaPy/singularity/\_\_init\_\_.py          |        7 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/trac\_ik.py                          |        1 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/urdf/\_\_init\_\_.py                 |        8 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/urdf/\_\_main\_\_.py                 |       22 |        0 |        2 |        0 |    100.0% |           |
| ManipulaPy/urdf/geometry/\_\_init\_\_.py        |        3 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/urdf/visualization/pybullet\_viz.py  |        8 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/utils/\_\_init\_\_.py                |        4 |        0 |        0 |        0 |    100.0% |           |
| ManipulaPy/utils/screw.py                       |       57 |        0 |       16 |        0 |    100.0% |           |
| ManipulaPy/utils/time\_scaling.py               |       13 |        0 |        0 |        0 |    100.0% |           |
| **TOTAL**                                       | **10509** | **2450** | **3014** |  **301** | **74.3%** |           |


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