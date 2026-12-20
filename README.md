# Bankai Facial Bridge

**2.4.0-alpha · Windows · Maya 2025**  
Developed by Karim El Hannouti

Bankai turns a Google GNM head capture into editable keys on an existing MetaHuman facial rig. It samples the selected rig at neutral and measures how its controls move the face. The solver uses those measurements to fit the performance to the rig.

![King performance, GNM mesh and Walter's facial rig](How_Bankai_Works.png)

## First take

1. Export a compatible GNM v4 head capture from [Google Colab](https://colab.research.google.com/github/google/GNM/blob/main/gnm/prediction/demos/gnm_prediction_demo.ipynb). See [capture format and prerequisites](START_HERE.txt).
2. Download or clone this repository. On Windows run `Setup_Windows.cmd` once if you need a Python environment.
3. Open a clean copy of your MetaHuman Maya scene. Load RigLogic, use LOD 0, and select one face board control at the desired start frame.
4. Drag `Open_Bankai.py` into Maya. Check the paths and click **Apply animation to selected MetaHuman**.
5. Review your keys in the Graph Editor and save a new scene.

## What has been tested

The packaged apply function keyed 141 channels across 360 frames at 24 fps on Walter in Maya 2025 standalone. The King demo also used separate brow refinement and a head and neck pass. This panel keys the face only. Other rigs, fresh installations and native Maya 2027 editing still need validation.

## Dependencies

Supply your own MetaHuman, matching DNA, [Google GNM](https://github.com/google/GNM) model and tongue mask. The repository excludes those assets and capture data. See [setup instructions](START_HERE.txt) and [release notes](CHANGELOG.md).
