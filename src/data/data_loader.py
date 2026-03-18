from pathlib import Path
import urllib.request
import tarfile
import pandas as pd 
import numpy as np
from sklearn.model_selection import train_test_split
from dataclasses import dataclass
from typing import Optional 
from src.config.settings import config
from typing import Optional, Tuple

def load_data():
    path = config.RAW_DATA_DIR / config.DATA_FILENAME
    if not path.is_file():
        config.RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(config.DATA_URL, path)
        with tarfile.open(path) as housing_path:
            housing_path.extractall(path=config.RAW_DATA_DIR)
    csv_path = config.RAW_DATA_DIR / "housing" / "housing.csv"
    return pd.read_csv(csv_path)

@dataclass
class DataSplitter:
    housing : pd.DataFrame
    test_ratio : float = config.TEST_SIZE
    random_state: Optional[int] = config.RANDOM_STATE
    def random_split(self)-> Tuple[pd.DataFrame, pd.DataFrame]:
        return train_test_split(
            self.housing, test_size=self.test_ratio, random_state=self.random_state
        )
    
    def stratified_split(self)-> Tuple[pd.DataFrame, pd.DataFrame]:
        housing_with_cat = self.housing.copy()
        housing_with_cat['income_cat'] = pd.cut(housing_with_cat['median_income'], bins=config.INCOME_BINS,
            labels=config.INCOME_LABELS)
        
        train_set, test_set = train_test_split(
            housing_with_cat, test_size=self.test_ratio, stratify=housing_with_cat['income_cat'], 
            random_state=self.random_state
        )
        
        for set_ in [train_set, test_set]:
            set_.drop('income_cat', axis=1, inplace=True)
        return train_set, test_set
    
    def shuffle_and_split(self)-> Tuple[pd.DataFrame, pd.DataFrame]:
        np.random.seed(self.random_state)
        shuffle_indices = np.random.permutation(len(self.housing))
        test_set_size = int(self.test_ratio * len(self.housing))
        test_indicess = shuffle_indices[:test_set_size]
        train_indices = shuffle_indices[test_set_size:]
        return self.housing.iloc[train_indices], self.housing.iloc[test_indicess]
    
