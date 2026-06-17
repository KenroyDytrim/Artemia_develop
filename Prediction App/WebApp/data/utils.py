import pandas as pd
from sklearn.metrics import mean_squared_error, root_mean_squared_error, mean_absolute_error, mean_absolute_percentage_error, r2_score

def regression_error_metrics(Ycalc, Y, epoch):
    MSE = mean_squared_error(Y, Ycalc)
    RMSE = root_mean_squared_error(Y, Ycalc)
    MAE = mean_absolute_error(Y, Ycalc)
    MAPE = mean_absolute_percentage_error(Y, Ycalc)
    R2 = r2_score(Y, Ycalc)

    result = pd.DataFrame({
        'MSE': MSE,
        'RMSE': RMSE,
        'MAE': MAE,
        'MAPE': MAPE,
        'R2': R2
    },
        index=[epoch])

    return result

