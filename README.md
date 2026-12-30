# MOSFET Threshold Voltage Prediction

A machine learning-based web application that uses a **Random Forest Regressor** to estimate the threshold voltage (Vth) of an NMOS transistor from its ID–VGS transfer characteristics.

Users can select a predefined sample curve or upload their own CSV file and obtain a predicted threshold voltage along with a comparison against the constant-current reference value.

## Live Demo

**Web Application:** https://mosfet-vth-predictor.onrender.com

## Features

- Predict NMOS threshold voltage using a trained Random Forest model.
- Upload custom ID–VGS transfer curve data through CSV files.
- Select predefined simulation samples.
- Compare predicted Vth with constant-current extracted Vth.
- Visualize the ID–VGS transfer curve.
- View prediction differences and training-range warnings.

## Run Locally

Clone the repository:

```bash
git clone https://github.com/RaviKumar046/MOSFET-ML-Project.git
cd MOSFET-ML-Project
```

Create and activate a virtual environment:

```bash
python -m venv myenv
```

Windows PowerShell:

```powershell
.\myenv\Scripts\Activate.ps1
```

Install dependencies and start the application:

```bash
pip install -r requirements.txt
python app.py
```

Open the application:

```text
http://127.0.0.1:5000
```

## Model Performance

The models were evaluated on 60 held-out devices.

| Model | MAE (mV) | RMSE (mV) | R² |
|---|---:|---:|---:|
| KNN | 40.3 | 50.8 | 0.9070 |
| Decision Tree | 20.4 | 25.3 | 0.9769 |
| **Random Forest** | **13.0** | **15.7** | **0.9911** |

Random Forest achieved the lowest MAE and RMSE among the evaluated models.

### Actual vs. Predicted Vth

![Actual vs predicted](results/model_actual_vs_predicted.png)

## Retraining the Models

Retraining requires **ngspice** installed and available on your system PATH.

Install the training dependencies:

```bash
pip install -r requirements.txt -r requirements-train.txt
```

Run the pipeline:

```bash
python python/00_generate_simulations.py
python python/04_feature_extraction.py
python python/05_model_training.py
python python/06_model_evaluation.py
```

The generated dataset and evaluation plots are saved in the project results directories.

## Project Structure

```text
MOSFET-ML-Project/
│
├── app.py
├── requirements.txt
├── static/
├── templates/
├── models/
├── python/
│   ├── 00_generate_simulations.py
│   ├── 04_feature_extraction.py
│   ├── 05_model_training.py
│   └── 06_model_evaluation.py
│
├── dataset/
├── samples/
├── results/
│   └── model_actual_vs_predicted.png
│
└── README.md
```

## Technologies Used

- **Programming:** Python
- **Machine Learning:** Scikit-learn
- **Simulation:** ngspice
- **Backend:** Flask, REST API
- **Frontend:** HTML, CSS, JavaScript
- **Data Processing:** NumPy, Pandas
- **Model Serialization:** Joblib

## Limitations

- The dataset is generated using an educational SPICE Level-1 (Shichman–Hodges) NMOS model.
- It does not use a commercial foundry PDK such as TSMC 180 nm BSIM3v3.
- The model has not been validated against measured silicon devices.
- The target threshold voltage is extracted using the constant-current method from the same transfer curve that supplies the model features.
- Predictions outside the training-data range should be interpreted with caution.

This project is intended for educational purposes and semiconductor device characterization research. It is not a replacement for direct threshold voltage extraction or experimental device validation.

## Author

**Ravi Kumar**  
B.Tech Electronics and Communication Engineering  
NIT Delhi

[GitHub Profile](https://github.com/RaviKumar046)
