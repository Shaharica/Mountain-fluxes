
"""
preprocessing/split_scale.py

Handles:
- Train/Test split
- Conditional scaling (ANN only)
"""

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from sklearn.preprocessing import StandardScaler

import numpy as np
import json
import os
import numpy as np
import matplotlib.pyplot as plt
import joblib
import pandas as pd

def split_and_scale(X, y,df, config):
    # -------- Train/Test Split --------
    if config.test_size == 0.0:

        X_train = X
        y_train = y
    
        X_test = None
        y_test = None
    elif config.test_size == 1.0:
        X_train =None
        y_train = None
        X_test=X
        y_test=y
    else:
        # X_train, X_test, y_train, y_test = train_test_split( X,y,test_size=config.test_size,random_state=config.split_seed,shuffle=True,    )
        months = df.loc[X.index, "timestamp"].dt.month
        train_idx_all = []
        test_idx_all = []
        for month in sorted(months.unique()):
            month_idx = months[months == month].index
            train_idx, test_idx = train_test_split(month_idx,train_size=(1.0 - config.test_size),random_state=config.split_seed,shuffle=True,)
            train_idx_all.extend(train_idx)
            test_idx_all.extend(test_idx)

        train_idx_all = np.array(train_idx_all)
        test_idx_all = np.array(test_idx_all)

        X_train = X.loc[train_idx_all]
        y_train = y.loc[train_idx_all]

        X_test = X.loc[test_idx_all]
        y_test = y.loc[test_idx_all]

        # ---------------------------------------------
        # Final shuffle
        # ---------------------------------------------

        X_train = X_train.sample(frac=1,random_state=config.split_seed)
        y_train = y_train.loc[X_train.index]
        X_test = X_test.sample(frac=1,random_state=config.split_seed)
        y_test = y_test.loc[X_test.index]
    # -------- Scaling (ONLY for ANN) --------
    if config.model == "ANN":
        if config.mode =='predict':
            if config.data == 'CSAT':
                path_X = f"{config.save_dir}/stats/{config.model}_{config.target}_{config.stability}_IRG_scaler_X.pkl"
                path_Y = f"{config.save_dir}/stats/{config.model}_{config.target}_{config.stability}_IRG_scaler_Y.pkl"

            else:
                path_X = f"{config.save_dir}/stats/{config.model}_{config.target}_{config.stability}_CSAT_scaler_X.pkl"
                path_Y = f"{config.save_dir}/stats/{config.model}_{config.target}_{config.stability}_CSAT_scaler_Y.pkl"

            # path_X = f"{config.save_dir}/stats/{config.experiment_name}_scaler_X.pkl"
            print("[INFO] Loading feature scaler:", path_X)
            scalerx = joblib.load(path_X)
            scalerx.set_output(transform="pandas")
            X_test = scalerx.transform(X_test)
            # path_Y = f"{config.save_dir}/stats/{config.experiment_name}_scaler_Y.pkl"
            print("[INFO] Loading target scaler:", path_Y)
            scalery = joblib.load(path_Y)
            
            
        else:
            print("[INFO] Scaling features")
            scalerx = StandardScaler()
            scalerx.set_output(transform="pandas")
            X_train = scalerx.fit_transform(X_train)
            if X_test is not None:
                X_test = scalerx.transform(X_test)
            print("[INFO] Scaling Targets")
            scalery = StandardScaler()
            scalery.set_output(transform="pandas")

                # y_train = scalery.fit_transform(y_train.values.reshape(-1, 1))
            y_train = np.asarray(scalery.fit_transform(np.asarray(y_train).reshape(-1, 1))).ravel() 
            


    else:
        scalerx = None
        scalery=None
        print(f"[INFO] No scaling applied ({config.model})")
    print(type(X_train))

    if X_train is not None:
        print(f"[INFO] Train shape: {X_train.shape}")
    if X_test is not None:
        print(f"[INFO] Test shape: {X_test.shape}")

    return X_train, X_test, y_train, y_test, scalerx, scalery


