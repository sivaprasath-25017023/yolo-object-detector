# Object Detection Studio

## Abstract

Object Detection Studio is a local Streamlit app for finding objects in an image. Upload a photo or use the included street-scene sample, then run detection to compare the original and annotated image. Each prediction includes a COCO category, a confidence score, and its bounding box.

## Dataset and YOLO model

The app runs inference with Ultralytics YOLO11n detection weights (`yolo11n.pt`) pretrained on Microsoft COCO. COCO covers 80 object categories, including people, vehicles, and everyday items. The app uses a 640-pixel inference size, a default confidence threshold of 0.25, and an IoU threshold of 0.45. The model downloads on first use if its weights are absent. The built-in street image comes from the Ultralytics package. [COCO dataset](https://cocodataset.org/) · [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) · [Sample image source](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/assets/bus.jpg)

## Environment setup

Install [Visual Studio Code](https://code.visualstudio.com/) with the Python extension, [Miniconda or Anaconda](https://www.anaconda.com/docs/getting-started/miniconda/main), and Git. Clone this repository and open the repository folder in VS Code. Use the integrated terminal to create and activate a Conda environment with Python 3.11.

```powershell
conda create -n yolo-coco python=3.11 pip -y
conda activate yolo-coco
```

If the current terminal cannot find Conda, run `conda init powershell` in an Anaconda Prompt and reopen the VS Code terminal, or use a Command Prompt profile configured for Conda.

## GPU installation

Use this option for a supported NVIDIA GPU. Verify the driver with `nvidia-smi`. The example uses PyTorch 2.5.1 and torchvision 0.20.1 with CUDA 12.4. [PyTorch installation guide](https://pytorch.org/get-started/locally/)

```powershell
nvidia-smi
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## CPU installation

Use the CPU index when a compatible NVIDIA GPU is unavailable. The inference engine panel reports the selected device.

```powershell
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## Run in VS Code with Conda

Use **Python: Select Interpreter** in the VS Code command palette to select `yolo-coco`. In **Terminal > New Terminal**, activate the environment if needed, then check the interpreter and Streamlit installation.

```powershell
conda activate yolo-coco
python -c "import sys; print(sys.executable)"
streamlit --version
```

## Deploy locally with Streamlit

From the repository root in the activated VS Code terminal, run:

```powershell
streamlit run app.py
```

Open [the local application](http://127.0.0.1:8501). Select **Use sample image** or upload a JPG, PNG, or WebP image. Set the confidence threshold, optionally enter a class such as `bus`, and click **Detect objects**. Press Ctrl+C in the terminal to stop the local server.

## Output screenshots

All screenshots below come from the local VS Code, Conda, and Chrome run.

| Evidence | Capture |
| --- | --- |
| Conda activated for the VS Code verification task and CUDA available | [Conda environment](Screenshots/01-conda-environment.jpg) |
| VS Code task running `streamlit run app.py` with the local server URL | [Streamlit launch](Screenshots/02-streamlit-launch.jpg) |
| Streamlit upload and detection controls in Chrome | [Browser interface](Screenshots/03-streamlit-web-ui.jpg) |
| CUDA detection with labeled bounding boxes and confidence scores | [Detection result](Screenshots/04-detection-result.jpg) |

![Local YOLO detection result](Screenshots/04-detection-result.jpg)

## Enhancements

- Optional COCO class search accepts a case-insensitive term, such as `bus` or `traffic`, to show matching categories.
- The confidence slider adjusts which predictions appear. The app keeps the original and annotated previews side by side.
- Export the annotated image as PNG or the class labels, scores, and pixel coordinates as CSV.
- Automatic CUDA selection uses a supported NVIDIA GPU when available and falls back to CPU. The engine panel shows the selected device.

## Results and conclusion

The Windows run used Python 3.11.18, PyTorch 2.5.1 with CUDA 12.4, and an NVIDIA GeForce MX550. At a confidence threshold of 0.25, YOLO11n found five objects in the sample image, comprising four people and one bus. The shown browser run reported 106 ms of model inference. This is the model time for that image on the local machine.

The app successfully rendered the original and annotated images, bounding boxes, scores, and the two download controls. A separate local test verified that a case-insensitive `BuS` search returned one bus and an unknown class returned an explanatory message. These checks validate the app workflow on the sample image.
