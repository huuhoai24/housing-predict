import pandas as pd
import numpy as np
from typing import List

def create_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    
    # Avoid division by zero
    df["rooms_per_house"] = df["total_rooms"] / df["households"].replace(0, np.nan)
    df["bedrooms_ratio"] = df["total_bedrooms"] / df["total_rooms"].replace(0, np.nan)
    df["people_per_house"] = df["population"] / df["households"].replace(0, np.nan)
    
    return df

def get_numerical_columns(df: pd.DataFrame, exclude: List[str] = None) -> List[str]:
    if exclude is None:
        exclude = []
    
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [col for col in num_cols if col not in exclude]

def get_categorical_columns(df: pd.DataFrame) -> List[str]:
    return df.select_dtypes(include=['object', 'category']).columns.tolist()

def calculate_feature_correlations(
    df: pd.DataFrame, 
    target_col: str = "median_house_value"
) -> pd.Series:
    corr = df.select_dtypes(include=np.number).corr()[target_col]
    return corr.sort_values(ascending=False)