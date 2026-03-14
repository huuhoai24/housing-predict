from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from utils.pipeline import preprocessing
from utils.data_spliter import train_set, train_label


lin_reg = make_pipeline(preprocessing, LinearRegression())
lin_reg.fit(train_set, train_label)
