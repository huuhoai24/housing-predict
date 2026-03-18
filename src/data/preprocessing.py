import pandas as pd
import numpy as np
from typing import Tuple
from src.config.settings import config

def separate_features_target(df: pd.DataFrame, target_col: str = "median_house_value"
) -> Tuple[pd.DataFrame, pd.Series]:
    X = df.drop(target_col, axis=1)
    y = df[target_col]
    return X, y

def validate_data(df: pd.DataFrame) -> None:
    required_columns = [
        'longitude', 'latitude', 'housing_median_age', 
        'total_rooms', 'total_bedrooms', 'population', 
        'households', 'median_income', 'median_house_value'
    ]

    missing_cols = set(required_columns) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if col != 'longitude' and col != 'latitude':
            if (df[col] < 0).any():
                raise ValueError(f"Found negative values in {col}")
    
    print(f"✓ Data validation passed. Shape: {df.shape}")

