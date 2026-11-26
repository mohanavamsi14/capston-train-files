# APTOS Five-Grade DR Screening with Grad-CAM

## Dataset requirement
Your currently shown `DR/` and `No DR/` folders contain only binary labels.
They cannot train a real five-grade model. Download the original APTOS 2019
training data with its `train.csv` and matching image files.

Required layout:
```text
project/
  APTOS_2019/
    train.csv
    train_images/
      image_id.png
  config.py
  train.py
  evaluate.py
  gradcam.py
  app.py
```
The CSV must contain `id_code` and `diagnosis`, where diagnosis is 0,1,2,3,4.

## Dataset usage
Change `DATASET_USAGE` in config.py: 1.0=100%, 0.5=50%, 0.25=25%.

## Install in PyCharm terminal
```bash
python -m pip install -r requirements.txt
```

## Train once
```bash
python train.py
```
The model is saved in `models/`. A later run skips training if the model exists.
To retrain, remove the saved model file first.

## Evaluate
```bash
python evaluate.py
```

## Run the interface
```bash
streamlit run app.py
```
Upload a retinal image. The app displays original image, Grad-CAM overlay,
grade 0–4 and all five probabilities. The generated overlay is not written
to an output-image file.

Grad-CAM is an attention explanation, not lesion bounding-box detection.
This is an academic screening prototype, not a medical diagnosis.


Next time you reopen PyCharm
You only need to:

1. Open your project and terminal.

2. Activate the virtual environment:
.venv\Scripts\activate


3. Start your application:
streamlit run app.py


4. Open in your browser:
http://localhost:8501