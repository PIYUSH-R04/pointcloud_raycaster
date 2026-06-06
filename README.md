# LiDAR Sim PoC

Simulate a LiDAR scan of any 3D mesh, build a point cloud.

## Requirements

- Git
- Python 3.10 or 3.11 (Open3D does not support newer versions yet)

## Setup

### 1. Clone

```bash
git clone https://github.com/PIYUSH-R04/pointcloud_raycaster.git
cd <repo-folder>
```

### 2. Create and activate a virtual environment

Windows (PowerShell):

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

Windows (Command Prompt):

```cmd
python -m venv venv
venv\Scripts\activate.bat
```

Mac:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

A window opens. Click `Upload model`, pick a mesh (.obj, .ply, .stl, .off, .gltf, .glb), then `Ray cast`. Use `Download point cloud` to save the result as .ply or .pcd.

## Notes

- If `python` is not found on Mac, use `python3`.
- To leave the virtual environment, run `deactivate`.