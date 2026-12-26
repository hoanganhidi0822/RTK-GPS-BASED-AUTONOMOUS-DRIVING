<div align="center">

# RTK-GPS-Based Autonomous Driving

### Monocular 3D obstacle perception and Frenet-frame planning on a real golf cart

**Phan Van Hoang Anh**<br><sub>Intelligent Systems Laboratory (ISLab), HCMUTE</sub>

<p>
<img src="https://img.shields.io/badge/IEEE%20HSI-2025-00629B?style=flat-square&logo=ieee&logoColor=white" alt="IEEE HSI: 2025">
<a href="https://arxiv.org/abs/2507.12449"><img src="https://img.shields.io/badge/arXiv-2507.12449-B31B1B?style=flat-square&logo=arxiv&logoColor=white" alt="arXiv: 2507.12449"></a>
<img src="https://img.shields.io/badge/ROS%202-Humble-22314E?style=flat-square&logo=ros&logoColor=white" alt="ROS 2: Humble">
<img src="https://img.shields.io/badge/PyTorch-deep%20learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch: deep learning">
<img src="https://img.shields.io/badge/STM32-actuation-03234B?style=flat-square&logo=stmicroelectronics&logoColor=white" alt="STM32: actuation">
</p>

</div>

---

<p align="center">
  <img src="assets/demo_citylane_1.gif" width="48%" alt="On-road demo, sequence 1">
  <img src="assets/demo_citylane_2.gif" width="48%" alt="On-road demo, sequence 2">
</p>

## TL;DR

A golf cart that drives itself around a university campus using **one camera and one RTK-GPS receiver, without LiDAR**. Obstacles are detected in the image, lifted to metric positions with monocular depth, placed in the global frame, and avoided by a local planner whose output is tracked on the real vehicle.

- **Perception.** YOLO11 detections combined with Depth Anything V2 give each obstacle a 3D position. SegFormer segments the drivable road.
- **Planning.** A* selects the route on the campus map. A Frenet optimal trajectory planner generates smooth, collision-checked local paths.
- **Control.** Pure Pursuit computes the steering command, which an STM32 board executes.
- **Two runtimes.** A threaded Python application with a PyQt5 GUI, and a ROS 2 package with one node per module.

<p align="center"><img src="assets/golfcart_hcmute.jpg" width="62%" alt="The golf cart platform on the HCMUTE campus"></p>

## Method

<p align="center"><img src="assets/system_architecture.png" width="88%" alt="System architecture"></p>

### 1. From pixels to obstacles in the world

Each frame is undistorted, then passed to the detector and the depth network. The obstacle depth is the **median depth inside its bounding box**, which tolerates background pixels at the box edges. The box is back-projected through the camera intrinsics and transformed to map coordinates with the vehicle's RTK pose.

<p align="center"><img src="assets/perception_examples.png" width="96%" alt="Detection, monocular depth and road segmentation"></p>

### 2. Frenet optimal trajectory

The reference route is fitted with a cubic spline. Candidate trajectories are sampled as polynomials over lateral offset $d$ and time horizon $T$, then scored by jerk, duration and deviation:

```math
C = K_{lat}\,\big(K_J J_d + K_T T + K_D d_T^2\big) + K_{lon}\,\big(K_J J_s + K_T T + K_D \Delta \dot s^2\big)
```

Candidates that violate the speed, acceleration, curvature or collision checks are rejected, and the cheapest survivor is tracked.

| Parameter | Value | | Parameter | Value |
|---|---|---|---|---|
| Target speed | 18 km/h | | Prediction horizon | 4–5 s |
| Maximum speed | 20 km/h | | Lateral range | 6 m |
| Maximum acceleration | 3 m/s² | | Lateral sampling step | 0.6 m |
| Collision radius | 2.2 m | | Weights $K_J, K_T, K_D$ | 0.1, 0.1, 1.0 |

<sub>Defaults in <a href="OPTIMAL_TRAJECTORY/frenet_optimal_trajectory.py"><code>frenet_optimal_trajectory.py</code></a>. The configured speed is not necessarily the speed used in every experiment.</sub>

## Results

Measured on the vehicle at the HCMUTE campus.

| Quantity | Result |
|---|---|
| Localization accuracy (RTK fix) | ± 10 cm |
| Obstacle position error, longitudinal | < 0.2 m |
| Obstacle position error, lateral | < 0.3 m |
| Mean trajectory tracking error | ≈ 0.20 m |
| Perception throughput (RTX 3050 Ti) | ≈ 20 FPS |

## Hardware

<p align="center"><img src="assets/hardware_stack.png" width="82%" alt="Hardware stack"></p>

| Component | Part |
|---|---|
| Vehicle | Electric golf cart |
| Compute | Onboard PC with an NVIDIA GPU |
| Camera | IMX335 USB, monocular |
| Positioning | Sino GNSS M900 RTK receiver, BNO055 compass support |
| Low-level control | STM32 over UART, 115200 baud |
| Actuators | Geared steering motor, brake motor |

## Getting started

### ROS 2

```bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/hoanganhidi0822/RTK-GPS-BASED-AUTONOMOUS-DRIVING.git
cd ~/ros2_ws
colcon build --packages-select autonomous_car
source install/setup.bash
ros2 launch autonomous_car bringup.launch.py
```

```mermaid
flowchart LR
  GPS[GPS_node] -- "/gps/fix · /gps/heading · /gps/speed" --> FOT[Fot_node]
  GPS -- "/gps/fix" --> MAP[map_planer_node<br/>A* route]
  CAM[perception_node] -- "/perception/obstacles<br/>/perception/persons" --> FOT
  MAP -- "/route_plan/done" --> FOT
  FOT -- "/frenet/optimal_path<br/>/frenet/car_pose" --> CTL[control_node<br/>Pure Pursuit]
  CTL -- UART --> MCU[STM32]
```

### API keys

The voice assistant and its test scripts read their keys from the environment:

```bash
export GEMINI_API_KEY="..."   # speech understanding
export FPT_API_KEY="..."      # FPT.AI text to speech
export OPENAI_API_KEY="..."   # Assistance_Astar/bin/test_openai.py
```

### Standalone Python

`run.sh` grants access to the serial ports and starts `main_seg.py`. Before running it:

1. Install PyTorch with CUDA, `ultralytics`, `opencv-python`, `pyserial`, `PyQt5` and `simpleaudio`.
2. Put `depth_anything_v2_vits.pth` in `OBSTACLES/checkpoints/`.
3. Provide a `config.py` module for shared state. It is imported by the entry points but is not tracked in this repository.
4. Set the serial ports and the map origin for your site.

> [!WARNING]
> This is research software that moves a real vehicle. Test with the wheels off the ground first, and always keep a safety driver and a hardware emergency stop.

## Repository structure

```
├── autonomous_car/        ROS 2 nodes: GPS, perception, A* route, Frenet planner, control, GUI
├── launch/                bringup.launch.py
├── OBSTACLES/             YOLO11, Depth Anything V2, SegFormer, TensorRT variant
├── OPTIMAL_TRAJECTORY/    Cubic spline and Frenet planner
├── CONTROLLER/            STM32 communication and PID
├── RTK_GPS/               Receiver and IMU drivers
├── HD_MAP/                Campus waypoints
├── Assistance_Astar/      Route search and voice assistant
├── VISUALIZATION/         PyQt5 interface
└── main_seg.py            Standalone entry point
```

## Limitations

- Monocular depth is relative. Metric scale depends on calibration for a specific camera and mounting pose.
- Obstacles are handled frame by frame, without multi-object tracking or motion prediction.
- Localization relies on an RTK fix and degrades under dense canopy or near tall buildings.

## Citation

If this work is useful in your research, please cite [our paper](https://arxiv.org/abs/2507.12449):

```bibtex
@inproceedings{phan2025vision,
  title     = {Vision-based perception for autonomous vehicles in obstacle avoidance scenarios},
  author    = {Phan, Van-Hoang-Anh and Nguyen, Chi-Tam and Duong, Minh-Thien and
               Phan, Thanh-Danh and Doan, Trung-Au and Le, My-Ha},
  booktitle = {IEEE International Conference on Human System Interaction (HSI)},
  year      = {2025},
  eprint    = {2507.12449},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## Related repositories

[Depth-map obstacle positioning](https://github.com/hoanganhidi0822/Depth-Map-Based-Obstacle-Position-Detection) · [A* on the campus map](https://github.com/hoanganhidi0822/ASTAR-HD-MAP) · [SICK TiM LiDAR driver](https://github.com/hoanganhidi0822/Sick-TiM310-Lidar-Sensor)

## Acknowledgements

Developed at the Intelligent Systems Laboratory (ISLab), HCMUTE. The ROS 2 package is maintained by Minh Tan. This project builds on [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2), [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [SegFormer](https://github.com/NVlabs/SegFormer) and [PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics), and on the planner of Werling et al., *Optimal Trajectory Generation for Dynamic Street Scenarios in a Frenet Frame*, ICRA 2010.

---

<div align="center"><sub>Maintained by <a href="https://github.com/hoanganhidi0822">Phan Van Hoang Anh</a> · Questions and bug reports are welcome in Issues.</sub></div>
