# YOLOv11 on the Dragonwing IQ-9075: from first detection to 166 FPS on the NPU

Run YOLOv11 on the Dragonwing IQ-9075: from 4 FPS on the CPU to 166 FPS on the NPU, with every step verified on real hardware.

**Author:** Samuel Alexander  
**Target:** Qualcomm Dragonwing IQ-9075 EVK  
**Model:** YOLOv11n (Ultralytics, AGPL-3.0), compiled through Qualcomm AI Hub  
**Difficulty:** Beginner (Steps 1-7); Step 8 is optional and more advanced  
**Time:** About 2 hours, most of it downloads and waiting for cloud jobs  
**Repository:** https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu

By the end, you'll have a working object detector on your board, running on the CPU and on the NPU (a chip built just for AI), both on a video file and on a live webcam. Every command below is copy-paste ready and was tested on real hardware, except the updated export command in Step 1 (see the note there).

![YOLOv11 detecting a woman playing tennis on the IQ-9075](images/hero.gif)

## See it in action

The same model, the same board, two different scenes, straight off the board's NPU. A concert clip under stage lighting that trips up plenty of detectors:

![Band performance with three musicians boxed: singer 0.81, bassist 0.67, and a third performer 0.72](images/band-detection.jpg)

A basketball game, mid-dunk, with players, bench, and even the camera operator picked up:

![Basketball game with nine people boxed, including the dunker hanging on the rim at 0.49 and the courtside camera operator at 0.59](images/basketball-detection.jpg)

Both are stock video clips run through the exact pipeline this guide builds. Nothing is hand-tuned per scene. The full annotated videos these frames came from are in [`results/`](results/).

## How this works

Two ideas explain everything in this guide.

**1. You don't build or convert the model by hand.** Qualcomm AI Hub is a cloud service: you send it a model, it compiles a version optimized for your exact chip, and hands back a file you download.

```mermaid
flowchart TB
    A[Ultralytics YOLOv11n weights] --> B[qai-hub-models export<br/>on your computer]
    B --> C[AI Hub cloud:<br/>compile for QCS9075]
    C --> D[optimized .tflite file<br/>10.1 MB]
    D -->|copy to board| E[IQ-9075 board:<br/>runs the model]
```

**2. One model file can run on different chips.** The board has a general-purpose CPU and an NPU built just for AI. Which one actually runs your model is picked when you load it in Python, not when it's compiled:

```mermaid
flowchart TB
    A[yolov11n .tflite<br/>one file] --> B[Python: load the model]
    B -->|default| C[CPU]
    B -->|one setting different| D[NPU, the fast one]
```

## Terms used in this guide

Quick definitions so nothing below is a surprise. Each links to further reading if you want more depth.

| Term | Meaning |
|---|---|
| **NPU** | Neural Processing Unit. A chip built only to run AI models, faster than a CPU at that one job. This board's NPU is called "Hexagon." |
| **CPU** | The board's general-purpose processor (8 cores here). Runs any code, including AI models, just slower than the NPU. |
| **Delegate** | A plugin that tells the AI runtime which chip should run the model. Changing one setting swaps CPU for NPU. |
| **Backend** | Which chip a delegate targets: `cpu`, `gpu`, or `htp` (the NPU). |
| **Quantization** | Shrinking a model's numbers (e.g. 32-bit to 8-bit) so it runs faster, at a small accuracy cost. Optional, covered in Step 8. |
| **`.tflite`** | A file format for a compiled AI model, ready to run on a device. |
| **SSH** | Opens a terminal on another computer (your board) over the network, from your computer. [Beginner guide](https://www.digitalocean.com/community/tutorials/how-to-use-ssh-to-connect-to-a-remote-server). |
| **venv** | A virtual environment: an isolated folder of Python packages, so this project's dependencies don't clash with anything else on your machine. |

## What you'll build

- A model compiled for this exact board, via Qualcomm AI Hub
- Object detection on a single image, running on the CPU
- Object detection on a video file and a live webcam, running on the CPU
- The same detection running on the NPU instead, with one line of code changed
- (Optional) The model quantized to run even faster on the NPU

## Before you start

You'll need:

- A Dragonwing IQ-9075 EVK, already flashed with Ubuntu 24.04 and reachable over SSH. If you haven't done this yet, follow Qualcomm's own guides first: [flash Ubuntu using QDL](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/update-software/flash-using-qdl), then [set up the device](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/set-up-the-device).
- A USB webcam (any UVC webcam works; we used a Logitech C922 Pro Stream)
- A computer to work from (Mac or Linux; the steps below are the same on Windows via WSL)
- A free account at [aihub.qualcomm.com](https://app.aihub.qualcomm.com)

Check the board is reachable before doing anything else. `<user>` is `ubuntu` unless you changed it during setup:

```bash
ssh <user>@<board-ip> 'echo board is up'
```

Don't know your board's IP? Try `ssh <user>@ubuntu.local` first (the board announces itself on the local network under its hostname, `ubuntu` by default). Otherwise check your Wi-Fi router's list of connected devices.

**Install Python 3.12 on your computer.** AI Hub's tools need exactly this version, not newer, not older. Check what you have:

```bash
python3.12 --version
```

If that command isn't found, install it:
- **Mac:** `brew install python@3.12`
- **Linux (Ubuntu 24.04):** `sudo apt install python3.12 python3.12-venv`
- **Windows:** use [WSL](https://learn.microsoft.com/en-us/windows/wsl/install), then follow the Linux instructions inside it

Then create a virtual environment and install the AI Hub tools:

```bash
python3.12 -m venv ~/qai-hub-env
source ~/qai-hub-env/bin/activate
pip install "qai-hub-models[yolov11-det]==0.59.0"
```

> **Gotcha: keep the version.** Newer releases ignore the name in the square brackets, so `ultralytics` is not installed and the export in Step 1 can't load the model (0.70.0, checked 2026-12-26). On a Mac, this Python must also be an arm64 build: with an Intel build, such as Homebrew's under `/usr/local`, pip finds no matching `ai-edge-litert`.

Get your API token from [aihub.qualcomm.com](https://app.aihub.qualcomm.com) → Settings, then connect your computer to your account:

```bash
qai-hub configure --api_token YOUR_TOKEN
qai-hub list-devices | grep -i 9075
```

If `Dragonwing IQ-9075 EVK` shows up in the output, you're ready. Last, download this repo and stay in its folder. The steps below copy the scripts, models and test files from it (about 210 MB):

```bash
git clone https://github.com/SamuelAlexander/dragonwing-yolov11-cpu-to-npu.git
cd dragonwing-yolov11-cpu-to-npu
```

## Step 1: get the model from AI Hub

Run this in the same terminal as "Before you start," so the `qai-hub-env` virtual environment is still active. Opened a new terminal since then? Reactivate it first: `source ~/qai-hub-env/bin/activate`.

This one command uploads YOLOv11n and compiles it specifically for your board's chip:

```bash
qai-hub-models export yolov11_det --device "Dragonwing IQ-9075 EVK" \
    --runtime tflite --precision float \
    --skip-profiling --skip-inferencing --output-dir models/
```

> **Updated 2026-12-26:** the original command, `python -m qai_hub_models.models.yolov11_det.export`, was removed in `qai-hub-models` 0.64.0. We have not run a full YOLOv11 export with the new command. The YOLO26 version of it ran to the end on 0.59.0.

**If it finishes cleanly**, rename the downloaded file so the rest of the guide's commands match, then go to Step 2:

```bash
mv models/yolov11_det-tflite-float/yolov11_det.tflite models/yolov11n_det_qcs9075.tflite
```

**If it stops with this error, that's a known issue, not something you did wrong:**

```
Scheduled compile job (jg9xx7xqg) successfully. To see the status and results:
    https://workbench.aihub.qualcomm.com/jobs/jg9xx7xqg/
...
ValueError: QAIRT version 2.38 is not supported by AI Hub.
```

What happened: your job finished successfully in the cloud (the compile worked), but an older version of the tool can't download the result automatically. Fetch it yourself. Copy the job ID from your own output (it will differ from `jg9xx7xqg` above). Save the snippet below as `fetch_model.py` in this project's folder, next to the `models/` subfolder, then run `python fetch_model.py`:

```python
import qai_hub as hub
job = hub.get_job('jg9xx7xqg')  # <- replace with your job ID
job.wait()
print(job.get_status())
job.get_target_model().download('models/yolov11n_det_qcs9075.tflite')
```

![The finished compile job in the AI Hub workbench: Results Ready, target device Dragonwing IQ-9075 EVK, with the compiled model available under Target Model](images/aihub-job.png)

Either way, you now have `models/yolov11n_det_qcs9075.tflite`, a 10.1 MB file compiled specifically for this board.

**Stuck, or want to skip ahead?** Both compiled models (this one and the Step 8 one) are already included in this repo's `models/` folder. You can copy those straight to the board and skip to Step 2.

## Step 2: set up the board

The board already has the right Python version installed, no version check needed here like in Step 1. Create a project folder and a Python virtual environment on the board itself:

```bash
ssh <user>@<board-ip>
mkdir -p ~/projects/dragonwing-yolov11-cpu-to-npu/{scripts,models,results,test-data}
cd ~/projects/dragonwing-yolov11-cpu-to-npu
sudo apt update
sudo apt install -y python3-venv
python3 -m venv venv
./venv/bin/pip install "ai-edge-litert==2.1.6" "opencv-python==5.0.0.93" numpy pillow   # newer versions shift the Step 8 results
exit
```

Then, from your computer, copy the model, the scripts, and a test image to the board:

```bash
scp models/yolov11n_det_qcs9075.tflite <user>@<board-ip>:projects/dragonwing-yolov11-cpu-to-npu/models/
scp scripts/*.py <user>@<board-ip>:projects/dragonwing-yolov11-cpu-to-npu/scripts/
scp test-data/*.jpg test-data/*.mp4 <user>@<board-ip>:projects/dragonwing-yolov11-cpu-to-npu/test-data/
```

One thing to know: we install plain `opencv-python`, not `opencv-python-headless`. Step 5 opens a live window on the board's monitor, and the headless version can't do that at all. Everything before Step 5 works the same either way.

## Which script do I run?

Every command from here on is run on the board (`ssh` in, then `cd ~/projects/dragonwing-yolov11-cpu-to-npu/scripts`). Here's what each script does:

| Script | What it does | Which chip |
|---|---|---|
| `run_yolo11_litert.py` | Detect objects in one image (Step 3) | CPU |
| `video_demo.py` | Detect objects in a video file or live webcam (Steps 4-5) | CPU |
| `video_demo_npu.py` | Same as above, running on the NPU instead (Step 7) | NPU |
| `bench.py` | Measure and log inference speed on CPU and NPU (optional, for the curious) | any |
| `make_chart.py` | Draw the speed comparison chart from `bench.py`'s log (optional) | - |
| `delegate_probe.py` | Quick check: does a chip accept this model at all? Run it with a name, e.g. `delegate_probe.py htp_default` (optional/debug) | any |

## Step 3: detect objects in one image

```bash
../venv/bin/python run_yolo11_litert.py --model ../models/yolov11n_det_qcs9075.tflite \
    --image ../test-data/bus.jpg --out ../results/bus_annotated.jpg
```

```
inference: 234.7 ms/run (avg of 20, CPU via LiteRT)
detections (conf>=0.4):
  bus            0.91  [12,135,636,438]
  person         0.90  [530,235,640,521]
  person         0.89  [39,234,187,537]
  person         0.88  [176,240,270,510]
  person         0.71  [0,329,58,517]
```

![bus.jpg with one bus and four people boxed](images/bus-annotated.jpg)

One bus, four people, about 235 ms per image. If your output matches, everything from the cloud compile to the board is working. Remember that 235 ms number, by Step 8 the same model answers in 6 ms.

## Step 4: detect objects in a video file

`video_demo.py` runs the same detector on every frame of a video, in order. This repo includes a 450-frame highway traffic clip in `test-data/` so you have something to run right away:

```bash
../venv/bin/python video_demo.py --model ../models/yolov11n_det_qcs9075.tflite \
    --source ../test-data/car-highway.mp4 --out ../results/car-highway-annotated.mp4
```

```
saved 450 frames to car-highway-annotated.mp4
average 4.2 FPS inference-only
```

If your numbers come out close to this, everything is working.

That 4.2 FPS is LiteRT's default setting of one CPU thread. Add `--threads 8` and the same clip finishes in 39 seconds instead of 120, at 15.6 FPS, with no NPU involved. Unless it says 8 threads, every CPU number in this guide leaves the flag off so the comparisons stay on one basis, and because the NPU is about to beat both figures by a wide margin.

Once you're comfortable, point `--source` at your own clip instead, any short `.mp4` works, record one on your phone and `scp` it to the board, or download a free sample from [pexels.com/videos](https://www.pexels.com/videos/).

![A ladder-loaded GMC work van (truck 0.83), a Penske rental van (truck 0.56), and a car ahead (car 0.83), detected on the CPU at 4.1 FPS](images/car-highway-detection.jpg)

The output video plays at the clip's normal speed; 4.2 FPS is how fast the board classifies each frame, not a playback speed. Watch the full annotated video and you'll catch the model flickering on the Penske van, sometimes `truck`, sometimes `bus`; high-roof vans do that to detectors. More on that in the results section, and remember this exact frame when you reach Step 8.

## Step 5: detect objects from a live webcam

Plug a USB webcam into the board and check it's detected:

```bash
grep . /sys/class/video4linux/video*/name
```

Look for your webcam's name. If it shows up twice, use the lower number. `cam-req-mgr` and `cam_sync` are the board's own camera driver, not your webcam. If your webcam isn't listed, unplug and firmly reconnect it (try a different USB port), then check again.

The scripts open `/dev/video0`. If your webcam has another number, add it to the webcam commands here and in Step 7, for example `--source 2` for `/dev/video2`.

**Option A: save to a video file (works over plain SSH).**

```bash
../venv/bin/python video_demo.py --model ../models/yolov11n_det_qcs9075.tflite \
    --seconds 30 --out webcam_demo.mp4
```

```
saved 117 frames to webcam_demo.mp4
average 4.2 FPS inference-only
average 3.9 FPS end-to-end (capture + inference + draw)
```

The second number also counts capturing and drawing. On the CPU the two sit close together because the model is the slow part; watch this gap in Step 7.

Copy the result to your computer to watch it:

```bash
scp <user>@<board-ip>:projects/dragonwing-yolov11-cpu-to-npu/scripts/webcam_demo.mp4 .
```

**Option B: a live window on the board's own monitor.** Only works if you're on a terminal open directly on the board's desktop (not a plain SSH session):

```bash
../venv/bin/python video_demo.py --model ../models/yolov11n_det_qcs9075.tflite --display
```

The overlay in the corner shows the live FPS and which model file is running. Press `f` to toggle fullscreen, `q` to quit.

You now have working object detection on the CPU. Next: the same thing, much faster.

## Step 6: switch to the NPU

This is the part of the guide that's specific to Qualcomm's chip. Changing one setting moves the exact same model, unchanged file, from the CPU to the NPU.

| | CPU (what you just did) | NPU (this step) |
|---|---|---|
| Code change | none, this is the default | add one setting: `backend="htp"` |
| Script to use | `video_demo.py` | `video_demo_npu.py` |
| Speed, this model | ~235 ms/frame at the default 1 thread, ~40 ms/frame with `--threads 8` | ~9 ms/frame |
| Best for | getting started, simple cases | real-time video, anything speed-sensitive |

The NPU needs Qualcomm's QNN delegate on the board. Check for it, and install it if it's missing:

```bash
ls -l /usr/lib/libQnnTFLiteDelegate.so      # already there? skip the next two lines
sudo apt-add-repository -y ppa:ubuntu-qcom-iot/qcom-ppa
sudo apt install -y libqnn1
```

I ran version 2.46. The archive now offers 2.49, which I haven't tested with this guide.

Now let's prove it works with a small check. This code needs to run on the board, so create the file on your own computer first (any text editor), save it as `check_npu.py`, then copy it over the same way you copied everything else in Step 2:

```bash
scp check_npu.py <user>@<board-ip>:projects/dragonwing-yolov11-cpu-to-npu/scripts/
```

The file itself:

```python
from yolo_common import YoloDetector
import cv2, time

det = YoloDetector("../models/yolov11n_det_qcs9075.tflite", backend="htp")
img = cv2.cvtColor(cv2.imread("../test-data/bus.jpg"), cv2.COLOR_BGR2RGB)
for label, score, box in det.detect(img):
    print(f"{label:10s} {score:.2f}  {[int(v) for v in box]}")

t0 = time.perf_counter()
for _ in range(50):
    det.detect(img)
print(f"{(time.perf_counter() - t0) / 50 * 1000:.1f} ms per frame")
```

Then, back in your SSH session on the board:

```bash
cd ~/projects/dragonwing-yolov11-cpu-to-npu/scripts
../venv/bin/python check_npu.py
```

```
bus        0.90  [15, 227, 804, 739]
person     0.89  [670, 398, 810, 877]
person     0.89  [49, 395, 236, 906]
person     0.88  [223, 405, 342, 859]
person     0.71  [0, 555, 73, 872]
11.6 ms per frame
```

Same five detections as Step 3, at 20x the speed. Two things to expect on the first run, both normal, not errors:

- **A pause and a wall of log text.** Loading the NPU delegate does one-time setup (about 7 seconds for this model). It only happens once per program run, never per frame.
- **A harmless line** that says `rpcmem_android.c: dummy call to rpcmem_init`. Ignore it.

## Step 7: run video and webcam on the NPU

`video_demo_npu.py` is `video_demo.py` with `backend="htp"` already added. Same commands as Steps 4 and 5, just point at this script instead:

Same clip as Step 4:

```bash
../venv/bin/python video_demo_npu.py --model ../models/yolov11n_det_qcs9075.tflite \
    --source ../test-data/car-highway.mp4 --out ../results/car-highway-npu.mp4
```

```
QNN delegate loaded: inference runs on the Hexagon NPU (htp)
saved 450 frames to car-highway-npu.mp4
average 83.3 FPS inference-only
```

Step 4 took 119 seconds on the CPU. The NPU finishes in 24 seconds (7 of those are the one-time setup from Step 6).

Live webcam, same script:

```bash
../venv/bin/python video_demo_npu.py --model ../models/yolov11n_det_qcs9075.tflite \
    --seconds 20 --out webcam-npu.mp4
```

```
saved 474 frames to webcam-npu.mp4
average 80.5 FPS inference-only
average 23.7 FPS end-to-end (capture + inference + draw)
```

Step 5's two numbers have now split apart: the NPU can process 80 frames a second, but the webcam only delivers about 24. Once the model is fast, the camera is the limit. That's the NPU doing its job: every frame now has spare compute budget for the rest of your application.

And here's what it looks like running live with `--display`, fullscreen on a monitor:

![The IQ-9075 EVK with a webcam and monitor on a desk, running the live NPU detection preview fullscreen](images/live-webcam.gif)

## Step 8 (optional, more advanced): make it even faster

This step is not required to finish the guide. It shrinks the model further so the NPU runs it in about 6 ms instead of 9 ms. If Step 7's speed is already enough for your project, skip to [Results](#results).

**What quantization is:** the model's numbers are normally 32-bit floats. Shrinking them to 8-bit integers makes the model smaller and lets the NPU's fastest circuits handle it, at a small, usually unnoticeable accuracy cost. To do this, AI Hub needs a handful of real sample images ("calibration data") to learn the right number ranges.

This runs on your computer, in the same `qai-hub-env` from Step 1. The code below is the full picture, but note that `my_list_of_26_tensors` is a placeholder: you'll need to load and preprocess your own set of about 20-30 images into that format first (each one a `(1, 3, 640, 640)` float32 tensor, RGB, with values from 0 to 1). We used `bus.jpg` plus frames sampled from a few unrelated video clips.

```python
import qai_hub as hub
from qai_hub_models.models.yolov11_det.model import YoloV11Detector
from qai_hub_models.models.common import Precision
from qai_hub_models.utils.input_spec import make_torch_inputs
import torch

model = YoloV11Detector.from_pretrained()
input_spec = model.get_input_spec()
device = hub.Device("Dragonwing IQ-9075 EVK")

# trace, then compile to ONNX first (quantize_job needs an ONNX target, not a raw trace)
traced = torch.jit.trace(model.to("cpu"), make_torch_inputs(input_spec), check_trace=False)
onnx_job = hub.submit_compile_job(
    model=traced, input_specs=input_spec, device=device,
    options=f"--target_runtime onnx --output_names {','.join(model.get_output_names())}",
)
onnx_job.wait()

# calibration_data wants a LIST of individual (1,C,H,W) tensors, one per sample
calibration_data = {"image": my_list_of_26_tensors}

quantize_job = hub.submit_quantize_job(
    model=onnx_job.get_target_model(),
    calibration_data=calibration_data,
    activations_dtype=Precision.w8a8.activations_type,
    weights_dtype=Precision.w8a8.weights_type,
    options=model.get_hub_quantize_options(Precision.w8a8),
)
quantize_job.wait()

compile_job = hub.submit_compile_job(
    model=quantize_job.get_target_model(), device=device,
    options="--target_runtime tflite",
)
compile_job.wait()
compile_job.get_target_model().download("yolov11n_det_w8a8_qcs9075.tflite")
```

**Don't want to build the calibration set yourself?** The finished file is already in this repo at `models/yolov11n_det_w8a8_qcs9075.tflite`. Copy it to the board and skip straight to running it.

Copy the result to the board's `models/` folder and rerun Step 6's `check_npu.py` against it: edit the `YoloDetector(...)` line so it points at `"../models/yolov11n_det_w8a8_qcs9075.tflite"` instead, then run it again:

```
person     0.88  [46, 405, 232, 910]
person     0.88  [214, 419, 339, 862]
bus        0.86  [25, 243, 782, 733]
person     0.86  [682, 405, 807, 876]
person     0.69  [0, 547, 75, 867]
9.1 ms per frame
```

Same five objects, scores within a few points of the original, boxes shifted slightly. That's the honest cost of quantization, and for most applications it's not noticeable. The full pipeline (Step 7's `video_demo_npu.py`) now runs the 450-frame clip in 16 seconds at 103.6 FPS inference-only.

![The same two vans and car as Step 4's image, now detected by the quantized model on the NPU with a 102.3 FPS overlay](images/npu-highway-still.jpg)

This is the exact same frame as Step 4's image: the corner overlay went from 4.1 FPS to 102.3, and the scores shifted a few points (the Penske van reads `truck` 0.69 instead of 0.56). Score shifts like that are quantization at work, not the NPU; the same quantized file finds the same five objects in `bus.jpg` on the CPU too, with scores within 0.05.

One technical note if you write your own loading code: the quantized model's input shape came back as `(1, 3, 640, 640)` instead of the original `(1, 640, 640, 3)`. `yolo_common.py` already detects and handles both automatically. `run_yolo11_litert.py` from Step 3 doesn't, so use it with the float model only.

## Optional: how we measured everything (CPU vs NPU)

Everything below is background reading, not required to reproduce this guide. [`scripts/bench.py`](scripts/bench.py) is the tool behind every timing number above: it loads one chip configuration, runs 50 timed passes, and logs mean/p50/p90 timing plus a correctness check to [`results/bench_log.csv`](results/bench_log.csv).

```bash
../venv/bin/python bench.py --model ../models/yolov11n_det_qcs9075.tflite --backend htp --label htp_default
```

That's the NPU row for the float model. For the CPU rows use `--backend cpu`, which runs 8 threads unless you add `--threads 1`. For the w8a8 rows, point `--model` at the w8a8 file.

To draw the chart from that log, install `matplotlib` and make the folder it writes to:

```bash
../venv/bin/pip install matplotlib
mkdir -p ../images
../venv/bin/python make_chart.py
```

It only draws rows with the labels `cpu_float32_1thread`, `cpu_float32_8thread`, `htp_default`, `cpu_w8a8_8thread` and `htp_w8a8`, so use those for `--label`.

**CPU: the default is misleading.** LiteRT uses a single CPU thread unless told otherwise. The same float model on all 8 cores runs at 39.71 ms (25.2 FPS) instead of 235.98 ms (4.2 FPS), nearly 6x faster, with no NPU involved at all. The two CPU scripts, `video_demo.py` and `run_yolo11_litert.py`, take `--threads 8` if you want to see it yourself. The NPU script has no such flag, since thread count is a CPU setting.

That 25.2 FPS is the model in isolation, though. Run the whole video pipeline with `--threads 8` and it settles at 15.6 FPS, because eight inference threads now compete with capture, box drawing, and video encoding for the same eight cores. The NPU sidesteps that entirely: it runs the model off-core and hands the CPU back to your application.

**NPU: the actual headline.** 9.27 ms float, 6.00 ms quantized. 4.3x faster than 8-thread CPU, with the CPU cores left free for your application.

**Cross-checked against Qualcomm's cloud device farm**, which profiles the same file on real hardware: the ordering holds there too, NPU well ahead of CPU, even though the exact numbers differ (farm: CPU 63.8 ms, NPU 4.97 ms).

## Results

| Path | Precision | Mean | FPS |
|---|---|---|---|
| CPU, 1 thread | float | 235.98 ms | 4.2 |
| CPU, 8 threads | float | 39.71 ms | 25.2 |
| NPU (HTP) | float | 9.27 ms | 107.9 |
| CPU, 8 threads | w8a8 | 16.29 ms | 61.4 |
| NPU (HTP) | w8a8 | 6.00 ms | 166.7 |

Every configuration was also checked for correctness on `bus.jpg`, not just speed; all five produce matching detections.

![CPU vs NPU throughput on YOLOv11n](images/latency.png)

Full pipeline speed, same 450-frame clip, start to finish:

| Pipeline | Wall clock | Inference-only FPS |
|---|---|---|
| CPU, video file (Step 4) | 119 s | 4.2 |
| CPU with `--threads 8`, video file | 39 s | 15.6 |
| NPU float, video file (Step 7) | 24 s (7 s is one-time setup) | 83.3 |
| NPU w8a8, video file (Step 8) | 16 s (setup included) | 103.6 |

One more thing worth knowing: this model only recognizes 80 object categories (COCO's classes). Anything outside those gets mapped to the closest match it knows, hence the Penske van becoming a `bus` or a `truck`. Normal behavior, not a bug. Raise `--conf 0.7` for quieter output, or fine-tune on your own classes (a later guide in this series).

## Project structure

```
.
├── scripts/
│   ├── yolo_common.py         detector class: preprocessing, NMS, COCO labels,
│   │                          CPU/NPU backend selection
│   ├── run_yolo11_litert.py   single-image inference with timing (Step 3)
│   ├── video_demo.py          video file / webcam / display demo, CPU (Steps 4-5)
│   ├── video_demo_npu.py      the same demo, NPU-backed (Step 7)
│   ├── delegate_probe.py      minimal "does this backend load at all" check
│   ├── bench.py               timed benchmark harness: warmup, 50 runs, mean/p50/p90,
│   │                          accuracy check, appends to results/bench_log.csv
│   └── make_chart.py          renders images/latency.png from bench_log.csv
├── models/                    the AI Hub-compiled .tflite files (float + w8a8)
├── results/
│   ├── bench_log.csv          every benchmark run this project has done, not just the latest
│   └── *.mp4                  full annotated runs of the stock clips (CPU and NPU)
├── test-data/                 bus.jpg, car-highway.mp4, plus any of your own clips
└── images/                    figures used in this guide
```

## Troubleshooting

Everything here actually happened during this build.

**`ValueError: QAIRT version 2.38 is not supported by AI Hub` after the compile job was scheduled.** Covered in Step 1: the job succeeded, only the script's post-compile steps failed. Fetch the artifact with the `fetch_model.py` snippet shown there.

**`qai-hub-models` won't install, or installs an ancient version.** Check your Python version: recent releases require `>=3.10,<3.14`. If your default `python3` resolves to 3.13 or 3.14, pip may silently install an old, incompatible release instead of failing loudly. Use `python3.12` explicitly, as shown in Before you start.

**`--display` fails immediately with a Qt/xcb error** (`could not connect to display`, `Could not load the Qt platform plugin "xcb"`). Your session has no display to open a window on. This is expected over a plain SSH connection; run the command from a terminal on the board's own desktop instead, or reconnect with `ssh -X` for X11 forwarding.

**First NPU inference takes several seconds and prints a wall of `Starting stage:` logs.** Normal: one-time setup when the delegate loads the model (about 7 s for the float model, under 1 s for w8a8). Happens once per program run, never per frame.

**Live webcam mode runs near 10 FPS no matter which chip you pick.** The camera is sending uncompressed video, which saturates USB bandwidth at 720p around 10 FPS. Both demo scripts already request the compressed MJPG format to avoid this; if you write your own capture code, set that option before setting the resolution. Indoor lighting can also hold a camera below its rated 30 FPS through auto-exposure.

**`ValueError: Cannot set tensor: Dimension mismatch` on the quantized model.** The w8a8 model uses a different input layout than the float one. `yolo_common.py` already handles both; if you're writing your own code, check `interpreter.get_input_details()` rather than assuming.

## Going further

- Point `video_demo_npu.py` at an RTSP URL instead of a webcam index, and it becomes a network-camera analytics node with 8 idle CPU cores to spare.
- Fine-tune YOLO on your own classes and bring it through AI Hub as a custom model instead of a zoo entry (a later guide in this series).
- Our Step 8 calibration set was 26 images picked for convenience, not curated for coverage; a larger, more representative set may improve accuracy at the margins.
- When you move any model onto an accelerator, verify the outputs, not just the speed; a backend can load a model, report fast timings, and still be wrong.
