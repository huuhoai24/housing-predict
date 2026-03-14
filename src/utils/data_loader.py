from pathlib import Path
import urllib.request
import tarfile
import pandas as pd 
import numpy as np
from sklearn.model_selection import train_test_split
from dataclasses import dataclass
from typing import Optional 

def load_data():
    path = Path("data/raw/housing.tgz")
    if not path.is_file():
        Path("data/raw").mkdir(parents=True, exist_ok=True)
        url = "https://github.com/ageron/data/raw/main/housing.tgz" 
        urllib.request.urlretrieve(url, path)
        with tarfile.open(path) as housing_path:
            housing_path.extractall(path="data/raw")
    return pd.read_csv(Path("data/raw/housing/housing.csv"))

@dataclass
class DataSplitter:
    housing : pd.DataFrame
    test_ratio : float = 0.2
    random_state : Optional[int] = 42

    def random_split(self):
        return train_test_split(
            self.housing, test_size=self.test_ratio, random_state=self.random_state
        )
    
    def stratified_split(self):
        housing['income_cat'] = pd.cut(housing['median_income'], bins=[0, 1.5, 3, 4.5, 6, np.inf],
                          labels=[1,2,3,4,5])
        
        train_set, test_set = train_test_split(
            self.housing, test_size=self.test_ratio, stratify=self.housing['income_cat'], 
            random_state=self.random_state
        )
        for set_ in [train_set, test_set]:
            set_.drop('income_cat', axis=1, inplace=True)
        return train_set, test_set
    
    def shuffle_and_split(self):
        np.random.seed(self.random_state)
        shuffle_indices = np.random.permutation(len(self.housing))
        test_set_size = int(self.test_ratio * len(self.housing))
        test_indicess = shuffle_indices[:test_set_size]
        train_indices = shuffle_indices[test_set_size:]
        return self.housing.iloc[train_indices], self.housing.iloc[test_indicess]
    
housing = load_data()
train_set, test_set = DataSplitter(housing).stratified_split()