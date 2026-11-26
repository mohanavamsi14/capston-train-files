# APTOS Binary DR / No DR project

## Expected folder structure
Keep this project folder alongside your existing dataset, or place these Python files in
`D:\\capston_project` as replacements for the corresponding files.

```text
capston_project/
  APTOS_Binary_Split/
    train/DR/
    train/No_DR/
    validation/DR/
    validation/No_DR/
    test/DR/
    test/No_DR/
  config.py
  train.py
  evaluate.py
  gradcam.py
  app.py
  models/
```

The `config.py` file resolves `APTOS_Binary_Split` relative to its own location.
Your class folder names must be exactly `DR` and `No_DR`.

## Commands (PowerShell, from D:\\capston_project)
```powershell
python -m pip install -r requirements.txt
python train.py
python evaluate.py
streamlit run app.py
```

If `requirements.txt` is not already present, install:
```powershell
python -m pip install tensorflow==2.15.1 numpy==1.26.4 pandas==2.2.2 scikit-learn==1.5.2 opencv-python pillow streamlit
```

Training runs once and saves `models/aptos_binary_efficientnetb0.keras`.
To retrain from scratch, delete that model file first.
The code does not convert binary labels into five severity grades.
Grad-CAM is a coarse model-attention visualization, not lesion localization.
This is a research prototype, not a diagnostic device.
