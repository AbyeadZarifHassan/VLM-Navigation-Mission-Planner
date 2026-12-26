# Advancing UAV Flight and Obstacle Avoidance with Cross-Modal Deep Learning Integration

> **B.Sc. Thesis**, Department of Robotics and Mechatronics Engineering, University of Dhaka (April 2026)

> **Release note.** This repository is the public release of the ground-station software, first published in August 2026 after the experimental campaigns. It implements the pipeline described in the thesis and the associated journal article, but it is a later version of the code used during the experiments. The wording of the VLM prompts, the output fields returned by each advisor (for example, the confidence score), the default DepthAnything-V2 checkpoint (`Small` in this release) and the logging format differ from the experimental version, and the heuristic controller in this release logs neither a latency nor a confidence value. Runs with this release are therefore not expected to reproduce the reported values exactly. The repository contains no experiment logs.

A cross-modal framework that integrates **Vision-Language Models (VLMs)** with **monocular depth estimation** to enable real-time, semantic obstacle avoidance and waypoint mission execution on a lightweight UAV. The system streams live FPV video from a Pixhawk 6C quadrotor to an off-board ground station, where a depth map and a structured textual prompt are jointly consumed by a VLM to produce MAVLink-compatible navigation commands.

This repository contains the **Mission Planner integration code, ground station application, depth and VLM reasoning pipeline, and MAVLink control layer** developed for the thesis.

---

## Authors

- **Abyead Zarif Hassan**  [@AbyeadZarifHassan](https://github.com/AbyeadZarifHassan)
- **Samiha Tarannum Noor**  [@Tarannum-Samiha](https://github.com/Tarannum-Samiha)

**Supervisor:** Dr. Md Mehedi Hasan, Assistant Professor, Department of Robotics and Mechatronics Engineering, University of Dhaka.

---

## Abstract

Unmanned Aerial Vehicles (UAVs) are increasingly deployed for surveillance, infrastructure inspection, and disaster response, yet classical GPS or geometry-based navigation methods provide only limited semantic understanding of unstructured environments. This thesis proposes an integrated cross-modal framework in which a UAV streams real-time video to an off-board ground station running a Vision-Language reasoning module fused with monocular depth estimation through **DepthAnything-V2**. The framework is validated through a two-phase research design: (i) a controlled Unity and ROS 2 simulation benchmark evaluating six contemporary VLMs across nine factorially-controlled scenes that vary obstacle density, lighting, weather, and obstacle behaviour, and (ii) a real-world deployment of the strongest cloud-based candidates on a physical Pixhawk 6C quadrotor on the University of Dhaka campus.

---

## Key Contributions

- A **two-phase evaluation framework** (simulation screening followed by real-world validation) for benchmarking foundation models in embodied UAV autonomy.
- A **multi-VLM benchmark** spanning six contemporary models across both proprietary and open-source deployment categories, the first reported in the literature for UAV obstacle avoidance.
- A **model-agnostic command-parsing layer** that uniformly translates VLM reasoning outputs into 11 discrete MAVLink-compatible motion primitives.
- A **ground station application with integrated Mission Planner** supporting QGC WPL 110 waypoint interchange, Leaflet map composition, and live obstacle-avoidance overlay during AUTO missions.
- A **finite state machine for obstacle avoidance** with hierarchical proximity thresholds, altitude safety envelope, VLM-timeout heuristic fallback, and operator manual override.

---

## System Architecture

The proposed pipeline consists of three primary stages executed off-board on a ground station:

1. **Depth Estimation Pipeline.** Live RGB frames from the FPV camera are processed by **DepthAnything-V2** (ViT-L/14 encoder with DPT decoder) to produce a dense pixel-wise depth map.
2. **Vision-Language Reasoning Framework.** The RGB frame and depth map are fused into a structured prompt over a 3 x 3 spatial grid. The active VLM applies Chain-of-Thought reasoning to produce a discrete navigation command.
3. **Navigation Override and MAVLink Control Loop.** The selected command is translated into a MAVLink message and transmitted to the Pixhawk 6C flight controller over a bidirectional telemetry link.

```
[FPV Camera] -> [DepthAnything-V2] -> [3x3 Depth Grid + RGB] -> [VLM Reasoning] -> [MAVLink Command] -> [Pixhawk 6C]
                                                                                          ^
                                                                    [Ground Station GUI + Mission Planner]
```

---

## Models Evaluated

| Category | Model | Purpose |
|---|---|---|
| Depth Estimation | DepthAnything-V2 (ViT-L/14 + DPT) | Monocular depth map generation |
| Cloud VLM | GPT-5 | Reasoning (highest-performing) |
| Cloud VLM | GPT-4o | Reasoning (environmental invariance) |
| Cloud VLM | Gemini 2.0 Flash | Reasoning (mid-tier) |
| Open-source VLM | LLaVA-7B | Local reasoning |
| Open-source VLM | Llama 3.2-Vision | Local reasoning |
| Open-source VLM | Qwen2.5-VL-3B | Local reasoning |

---

## Hardware Configuration

| Component | Specification |
|---|---|
| Flight Controller | Pixhawk 6C |
| Platform | Quadrotor UAV |
| Sensors | FPV camera (monocular RGB), onboard IMU, GPS |
| Communication | MAVLink over telemetry radio |
| Ground Station | Off-board PC with NVIDIA RTX-3050 (4 GB VRAM) |
| Simulation | Unity 2021.3+ with ROS 2 Humble bridge |

---

## Repository Structure

```
VLM-Navigation-Mission-Planner/
├── app/
│   ├── drone/                  # MAVLink communication, mission logic, avoidance FSM
│   ├── threads/                # Camera, drone, mission and avoidance worker threads
│   ├── vision/                 # Depth estimation and VLM reasoning modules
│   ├── widgets/                # Ground station GUI panels and Mission Planner view
│   ├── main_window.py          # Application shell
│   └── recorder.py             # Flight session recording
├── main.py                     # Entry point
├── app_config.example.json     # Configuration template
├── requirements.txt            # Python dependencies
├── .gitignore
├── LICENSE                     # MIT License
└── README.md
```

> **Companion repository:** The Unity simulation environment and standalone VLM agent scripts used in the simulation phase are maintained separately at [Drone-Sim-Thesis](https://github.com/AbyeadZarifHassan/Drone-Sim-Thesis).

---

## Results

The quantitative results of the simulation and real-world phases are reported in the thesis and in the associated journal article. The source data behind the article's tables and figures are provided with the article as its supporting dataset. Please refer to those documents rather than to this repository for reported values.

---

## Requirements

- Python 3.9+ (developed and tested on 3.12)
- PyTorch, for DepthAnything-V2 inference
- pymavlink, for MAVLink communication
- opencv-python, for frame processing
- PyQt5, for the ground station interface
- API keys for OpenAI (GPT-4o, GPT-5) and Google AI Studio (Gemini 2.0 Flash), as needed
- Mission Planner or a compatible ArduPilot ground station, for waypoint cross-verification
- For open-source VLMs: a local Ollama or HuggingFace Transformers setup

---

## Getting Started

### 1. Get the code

```bash
git clone https://github.com/AbyeadZarifHassan/VLM-Navigation-Mission-Planner.git
cd VLM-Navigation-Mission-Planner
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API keys

Copy the configuration template:

```bash
copy app_config.example.json app_config.json     # Windows
cp app_config.example.json app_config.json       # Linux / macOS
```

Then open `app_config.json` and fill in the keys for the models you intend to use:

```json
{
  "openai_api_key": "sk-...",
  "gemini_api_key": "AIza..."
}
```

Keys may also be entered directly in the API key fields of the control panel at
runtime; they are written back to `app_config.json` automatically. Either field
may be left empty if the corresponding model is not required.

> `app_config.json` is listed in `.gitignore` and is never tracked by version
> control, so credentials remain local to the machine.

### 4. Launch the ground station application

```bash
python main.py
```

> Refer to the in-app help and the thesis (Chapter 3.13) for detailed operator control channels and panel descriptions.

---

## Command Vocabulary

The VLM produces one of the following discrete navigation commands per decision cycle:

```
{ Forward, Left, Right, Up, Down,
  Upper Right, Upper Left, Lower Right, Lower Left,
  Yaw 90 Clockwise, Yaw 90 Anti-clockwise }
```

---

## Safety Notice

This software issues live flight commands to a physical airframe. Field trials
were conducted in an open, permissioned area with a qualified operator holding
manual override authority at all times. Anyone reproducing this work should
validate the pipeline in simulation first, maintain an accessible override
channel, and observe all local airspace regulations.

---

## Citation

If you reference this work in your research, please cite it as a B.Sc. thesis from the University of Dhaka:

> Hassan, A. Z., and  Noor, S. T. (2026). *Advancing UAV Flight and Obstacle Avoidance with Cross-Modal Deep Learning Integration* [B.Sc. Thesis, University of Dhaka]. Department of Robotics and Mechatronics Engineering.

BibTeX:

```bibtex
@mastersthesis{noor_hassan_2026_vlm_uav,
  author  = {Hassan, Abyead Zarif and Noor, Samiha Tarannum },
  title   = {Advancing UAV Flight and Obstacle Avoidance with Cross-Modal Deep Learning Integration},
  school  = {University of Dhaka},
  year    = {2026},
  type    = {B.Sc. Thesis},
  address = {Dhaka, Bangladesh}
}
```

> **Note:** This work is currently part of an undergraduate thesis submission. A peer-reviewed publication may follow. Please contact the authors before citing for substantial use.

---

## Acknowledgements

We extend our sincere gratitude to our supervisor, **Dr. Md Mehedi Hasan**, Assistant Professor, Department of Robotics and Mechatronics Engineering, University of Dhaka, for his invaluable guidance, intellectual rigour, and constant encouragement throughout this research. We also thank the faculty and staff of the department for providing the academic foundation, laboratory resources, and inspiring research environment that made this work possible.

---

## License

This project is released under the MIT License. See the [LICENSE](LICENSE) file for details. The academic work and findings remain the intellectual property of the authors and the University of Dhaka.

---

## Contact

- **Abyead Zarif Hassan**, abyeadzarif3139@gmail.com, [@AbyeadZarifHassan](https://github.com/AbyeadZarifHassan)
- **Samiha Tarannum Noor**, via GitHub [@Tarannum-Samiha](https://github.com/Tarannum-Samiha)
