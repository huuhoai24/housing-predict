from src.features.transformers import *
from sklearn.compose import ColumnTransformer, make_column_selector
from src.config.settings import config

cluster_simil = ClusterSimilarity(
    n_clusters=config.N_CLUSTERS, 
    gamma=config.GAMMA, 
    random_state=config.RANDOM_STATE)

preprocessing = ColumnTransformer([
    ("bedrooms_ratio", ratio_pipeline(), ["total_bedrooms", "total_rooms"]),
    ("rooms_per_house", ratio_pipeline(), ["total_rooms", "households"]),
    ("people_per_house", ratio_pipeline(), ["population", "households"]),
    ("geo", cluster_simil, ["latitude", "longitude"]),
    ("log", log_pipeline(), ["total_bedrooms", "total_rooms", "population", "households", "median_income"]),
    ("cat", cat_pipeline(), make_column_selector(dtype_include=object))    
],remainder= num_pipeline())