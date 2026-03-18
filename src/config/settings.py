from pathlib import Path
from dataclasses import dataclass
from typing import Optional

@dataclass
class Config:
    """Centralized configuration for the project"""
    
    # PATHS
    PROJECT_ROOT: Path = Path(__file__).parent.parent.parent
    DATA_DIR: Path = PROJECT_ROOT / "data"
    RAW_DATA_DIR: Path = DATA_DIR / "raw"
    PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
    MODEL_DIR: Path = PROJECT_ROOT / "model"
    LOGS_DIR: Path = PROJECT_ROOT / "logs"
    
    # DATA SOURCE
    DATA_URL: str = "https://github.com/ageron/data/raw/main/housing.tgz"
    DATA_FILENAME: str = "housing.tgz"
    
    # DATA SPLITTING
    TEST_SIZE: float = 0.2
    RANDOM_STATE: int = 42
    
    # FEATURE ENGINEERING
    # Income categories for stratified sampling
    INCOME_BINS: list = (0, 1.5, 3, 4.5, 6, float('inf'))
    INCOME_LABELS: list = (1, 2, 3, 4, 5)
    
    # PREPROCESSING
    # Cluster similarity parameters
    N_CLUSTERS: int = 10
    GAMMA: float = 1.0
    
    # Imputation strategies
    NUMERICAL_IMPUTE_STRATEGY: str = "median"
    CATEGORICAL_IMPUTE_STRATEGY: str = "most_frequent"
    
    # MODEL TRAINING
    # Cross-validation
    CV_FOLDS: int = 10
    
    # Random Forest default hyperparameters
    RF_N_ESTIMATORS: int = 100
    RF_MAX_DEPTH: Optional[int] = None
    RF_MIN_SAMPLES_SPLIT: int = 2
    
    # Grid Search parameters
    GRID_SEARCH_CV: int = 3
    GRID_SEARCH_SCORING: str = "neg_root_mean_squared_error"
    
    # Randomized Search parameters
    RANDOMIZED_SEARCH_N_ITER: int = 10
    
    # MODEL EVALUATION
    # Bootstrap confidence interval
    BOOTSTRAP_N_ITERATIONS: int = 1000
    CONFIDENCE_LEVEL: float = 0.95
    
    # MODEL PERSISTENCE
    MODEL_FILENAME: str = "california_housing_model.pkl"
    PIPELINE_FILENAME: str = "preprocessing_pipeline.pkl"
    
    # LOGGING
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    def __post_init__(self):
        """Create directories if they don't exist"""
        self.DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
        self.MODEL_DIR.mkdir(parents=True, exist_ok=True)
        self.LOGS_DIR.mkdir(parents=True, exist_ok=True)

# Create global config instance
config = Config()