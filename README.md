# Customer Churn Prediction with ANN

A Streamlit application that predicts whether a bank customer is likely to leave the bank. The app uses a trained TensorFlow Artificial Neural Network (ANN) together with saved preprocessing objects to estimate a customer's churn probability.

## Features

- Interactive Streamlit interface
- TensorFlow neural-network churn prediction
- Saved gender and geography encoders
- Saved feature scaler
- Real-time churn probability and prediction
- Jupyter notebooks for training, hyperparameter tuning, regression experiments, and prediction

## Demo

The app accepts customer information such as geography, gender, age, balance, credit score, salary, tenure, number of products, credit card status, and active membership status.

It outputs:

- **Churn probability:** A value between `0` and `1`
- **Prediction:** `Likely to churn` when the probability is greater than `0.5`; otherwise `Not likely to churn`

## Model

The prediction pipeline:

1. Encodes gender with `LabelEncoder`
2. Encodes geography with `OneHotEncoder`
3. Combines the encoded inputs with the remaining customer features
4. Applies `StandardScaler`
5. Sends the processed features to the trained TensorFlow model

The trained model is stored in `annclassification/model.h5`.

## Dataset

The project uses `Churn_Modelling.csv`, a bank customer dataset containing 10,000 records. The target variable is `Exited`:

- `1` means the customer exited
- `0` means the customer remained with the bank

The app uses the following features:

- Credit score
- Geography
- Gender
- Age
- Tenure
- Balance
- Number of products
- Credit card status
- Active member status
- Estimated salary

## Technology Stack

- Python
- TensorFlow / Keras
- Streamlit
- Pandas
- NumPy
- scikit-learn
- SciKeras
- TensorBoard
- Matplotlib
- Jupyter Notebook

## Project Structure

```text
Annclassification/
|-- README.md
`-- annclassification/
    |-- app.py
    |-- Churn_Modelling.csv
    |-- model.h5
    |-- scaler.pkl
    |-- label_encoder_gender.pkl
    |-- onehot_encoder_geo.pkl
    |-- requirements.txt
    |-- experiments.ipynb
    |-- hyperparametertuningann.ipynb
    |-- prediction.ipynb
    `-- salaryregression.ipynb
```

## Installation

### 1. Clone the repository

```powershell
git clone https://github.com/bhupendrasah1/Annclassification.git
cd Annclassification
```

### 2. Create and activate a virtual environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Python 3.9 through 3.11 is recommended because the project pins TensorFlow `2.15.0`.

If PowerShell blocks virtual-environment activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r annclassification\requirements.txt
```

## Run the Application

From the repository root:

```powershell
cd annclassification
streamlit run app.py
```

Open the local URL shown in the terminal, usually `http://localhost:8501`.

Because `app.py` loads model and preprocessing files using relative paths, run it from the `annclassification` directory.

## Jupyter Notebooks

The notebooks demonstrate the project's model-development workflow:

- `experiments.ipynb` - ANN implementation and training experiments
- `hyperparametertuningann.ipynb` - neuron and hidden-layer hyperparameter tuning
- `prediction.ipynb` - loading and using the trained model
- `salaryregression.ipynb` - a separate salary regression experiment

To open them:

```powershell
python -m pip install notebook
jupyter notebook
```

## Model Artifacts

Keep these files together with `app.py`:

| File | Purpose |
| --- | --- |
| `model.h5` | Trained TensorFlow classification model |
| `scaler.pkl` | StandardScaler fitted on the training features |
| `label_encoder_gender.pkl` | Gender label encoder |
| `onehot_encoder_geo.pkl` | Geography one-hot encoder |

## Limitations

- The model is a learning/demo implementation and should not be used for real financial decisions.
- Prediction quality depends on the data and preprocessing artifacts included in this repository.
- The threshold used in the app (`0.5`) may not be optimal for every business objective.

## Contributing

Contributions are welcome. You can:

1. Fork the repository
2. Create a feature branch
3. Make and test your changes
4. Open a pull request

## Author

Bhupendra Sah
