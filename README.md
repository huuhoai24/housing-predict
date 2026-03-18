## California Housing Predict

A project for predicting California housing prices using `scikit-learn`, featuring a preprocessing pipeline combined with a Random Forest model. 

### Objectives

* Load California housing data from a public source.
* Perform EDA (Exploratory Data Analysis) in notebooks.
* Train a regression model to predict `median_house_value`.
* Save the trained model for reuse.

### Technologies

* Python `>=3.12`
* `pandas`, `scikit-learn`, `matplotlib`, `seaborn`
* Environment management with `uv`

### Directory Structure

```text
.
├── data/                       # Raw/processed data
├── logs/                       # Runtime logs
├── model/                      # Model output (*.pkl)
├── notebooks/
│   ├── 01_eda.ipynb
│   └── training_result.ipynb
├── src/
│   ├── config/settings.py      # Centralized configuration
│   ├── data/
│   │   ├── data_loader.py      # Download + split data
│   │   └── preprocessing.py    # Validation + X/y split
│   ├── features/
│   │   ├── transformers.py     # Custom transformers/pipelines
│   │   ├── pipeline.py         # Main ColumnTransformer
│   │   ├── engineering.py      # Feature engineering helpers
│   │   └── model/train.py      # Training entry point
│   └── utils/logger.py         # Logger configuration
└── pyproject.toml
```

### Installation

```bash
uv sync
```

If `uv` is not installed, follow the guide: [https://docs.astral.sh/uv/](https://docs.astral.sh/uv/)

### Run Training

```bash
python -m src.features.model.train
```

Outputs:

* Model saved to `model/california_housing_model.pkl`
* Logs display train/test `R²`

### Run Notebooks

```bash
jupyter notebook notebooks/01_eda.ipynb
jupyter notebook notebooks/training_result.ipynb
```

### Data Flow (High-level)

1. `load_data()` downloads `housing.tgz` if not already available.
2. `DataSplitter` performs train/test split (preferably stratified by income categories).
3. `preprocessing` creates ratio features, geo-cluster similarity, log transforms, and encodes categorical variables.
4. Random Forest is trained via `sklearn.pipeline.make_pipeline`.
5. Model is serialized using `joblib`.

### Key Configuration

Core parameters are defined in `src/config/settings.py`:

* `TEST_SIZE`, `RANDOM_STATE`
* `N_CLUSTERS`, `GAMMA`
* `RF_N_ESTIMATORS`, `RF_MAX_DEPTH`
* `MODEL_FILENAME`
