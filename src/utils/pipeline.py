from utils.transformers import *
from sklearn.compose import ColumnTransformer, make_column_selector

cluster_simil = ClusterSimilarity(n_cluster=10, gamma=1.0, random_state=42)

preprocessing = ColumnTransformer([
    ("bedrooms_ratio", ratio_pipeline(), ["total_bedrooms", "total_rooms"]),
    ("rooms_per_house", ratio_pipeline(), ["total_rooms", "households"]),
    ("people_per_house", ratio_pipeline(), ["population", "households"]),
    ("geo", cluster_simil, ["latitude", "longitude"]),
    ("log", log_pipeline(), ["total_bedrooms", "total_rooms", "population", "households", "median_income"]),
    ("cat", cat_pipeline(), make_column_selector(dtype_include=object))    
],remainder= num_pipeline())