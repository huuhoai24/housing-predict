from src.config.settings import config
from src.data.data_loader import load_data, DataSplitter
from src.data.preprocessing import separate_features_target, validate_data
from src.features.pipeline import preprocessing
from src.utils.logger import setup_logger
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
import joblib

logger = setup_logger(__name__)

def main():
    logger.info("Loading data...")
    housing = load_data()
    validate_data(housing)
    
    logger.info("Splitting data...")
    splitter = DataSplitter(housing)
    train_set, test_set = splitter.stratified_split()
    
    X_train, y_train = separate_features_target(train_set)
    X_test, y_test = separate_features_target(test_set)
    
    logger.info("Training model...")
    model = make_pipeline(
        preprocessing,
        RandomForestRegressor(
            n_estimators=config.RF_N_ESTIMATORS,
            random_state=config.RANDOM_STATE
        )
    )
    model.fit(X_train, y_train)
    
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    logger.info(f"Train R²: {train_score:.4f}")
    logger.info(f"Test R²: {test_score:.4f}")
    
    model_path = config.MODEL_DIR / config.MODEL_FILENAME
    joblib.dump(model, model_path)
    logger.info(f"Model saved to {model_path}")

if __name__ == "__main__":
    main()