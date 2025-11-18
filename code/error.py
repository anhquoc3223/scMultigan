import numpy as np
import pandas as pd
from datetime import datetime as dt
import time
import preprocess

def log_mse(X, X_imputed):
    log_mse = np.mean((np.log1p(X_imputed) - np.log1p(X)) ** 2)
    return log_mse.round(5)

def mae(X, X_imputed):
    mae = np.mean(np.abs(X_imputed - X))
    return mae.round(5)

def rmse(X, X_imputed):
    rmse = np.sqrt(np.mean((X_imputed - X) ** 2))
    return rmse.round(5)

def pcc(X, Y):
    X = np.asarray(X).ravel()
    Y = np.asarray(Y).ravel()
    num = np.mean(X*Y) - np.mean(X)*np.mean(Y)
    den = np.sqrt(np.mean(X**2) - np.mean(X)**2) * np.sqrt(np.mean(Y**2) - np.mean(Y)**2)
    return (num / den).round(5) if den != 0 else 0.0

seed = ['1', '12', '123', '1234', '12345']
missing_rate = ['RSME', 'MAE', 'PCC']


if __name__ == '__main__':
    
    
    seeds = ['1', '12', '123', '1234', '12345']
    for seed in seeds:
        X_true = pd.read_csv('./demo_data/true_40.csv')
        x_imp = pd.read_csv(f'./sim.Tung.process/sim.Tung.drop20/imputed_data/scMultiGAN_{seed}.csv').T.values
        X_true = X_true.drop(X_true.columns[0], axis=1).values
        
        x_imp = x_imp[:, :12786]
        
        # X_true, x_imp = preprocess.normalize_and_log(X_true, x_imp, do_normalize=True, do_log=False)
        
        # print(x_imp.shape)
        # print('---')
        # print(X_true.shape)
        print('-'*20, f' seed: {seed}', '-'*20)
        print(f'rmse: {rmse(X_true, x_imp)}')
        print(f'mae: {mae(X_true, x_imp)}')
        print(f'pcc: {pcc(X_true, x_imp)}')
        print('-'*50)
    
    #Seed0
    # drop20:
    #             rmse                mae             pcc
    # 1           0.17304            0.07641            0.95095
    # 12          0.16231            0.07028            0.95653
    # 123         0.17831            0.07845            0.94778
    # 1234        0.18538            0.08158            0.94353
    # 12345       0.19486            0.08495            0.93731
    
    

