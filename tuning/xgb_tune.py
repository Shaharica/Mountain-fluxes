
"""
tuning/tune_xgb.py
"""

from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBRegressor
import numpy as np
import json
import os
from scipy.stats import randint, uniform


def tune_xgb(X_train, y_train, config):

    param_dist = {
        "n_estimators": randint(100, 600),
        "learning_rate": uniform(0.01, 0.29),      # [0.01, 0.30)
        "max_depth": randint(3, 10),
        "min_child_weight": randint(1, 10),
        "gamma": uniform(0, 0.5),                  # [0, 0.5)
        "reg_alpha": uniform(0, 2),                # [0, 2)
        "reg_lambda": uniform(0.5, 5),              # [0.5, 5.5)
        "subsample": uniform(0.5, 0.5),             # [0.5, 1.0)
        "colsample_bytree": uniform(0.4, 0.6),      # [0.4, 1.0)
    }

    model = XGBRegressor(
        random_state=config.model_seed,
        objective="reg:squarederror",
        n_jobs=-1,
    )

    search = RandomizedSearchCV(
        model,
        param_distributions=param_dist,
        n_iter=200,
        cv=3,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        random_state=config.model_seed,
        verbose=2,
    )

    search.fit(X_train, y_train)

    best_params = search.best_params_

    os.makedirs(config.save_dir, exist_ok=True)
    path = f"{config.save_dir}/{config.experiment_name}_hyp.json"

    with open(path, "w") as f:
        json.dump(best_params, f, indent=4)

    print("[INFO] XGB best params:", best_params)

    return best_params

