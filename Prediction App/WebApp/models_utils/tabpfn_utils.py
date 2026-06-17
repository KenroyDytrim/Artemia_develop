import os
import numpy as np
import pandas as pd
import torch

from sklearn.metrics import mean_absolute_percentage_error

from tabpfn import TabPFNRegressor
from tabpfn_extensions.post_hoc_ensembles.sklearn_interface import AutoTabPFNRegressor

from app.config import settings
from data.utils import regression_error_metrics
from data.data_utils import get_xy

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# TabPFN
def tabpfn_fit(XY_train, XY_test, target, predictors, regressor):
    X_train = XY_train.loc[:, predictors]
    X_test = XY_test.loc[:, predictors]
    y_train = XY_train[target]
    y_test = XY_test[target]

    regressor.fit(X_train, y_train)
    return (X_train, X_test, y_train, y_test, regressor)

def tabpfn_predict(X, regressor):
    pred = regressor.predict(X)
    return np.array(pred)

def tabpfn_get_errors(y_pred, y, name = "TabPFN"):
    tpfn_errors_train = regression_error_metrics(y_pred, y, name)
    return tpfn_errors_train

def tabpfn_get_quantiles(X, y, y_pred, regressor, name = "TabPFN"):
    tpfn_q_errors = get_tabpfn_quantiles(regressor, X, y, name)
    abs_error = np.abs(y.values[:, 0] - y_pred) / y.values[:, 0]
    tpfn_q_errors['Min_Abs_Error'] = np.min(abs_error)
    tpfn_q_errors['MAPE'] = np.mean(abs_error)
    tpfn_q_errors['Max_Abs_Error'] = np.max(abs_error)
    tpfn_q_errors['Model'] = name
    return tpfn_q_errors


def tabpfn_get_metrics(X, y, regressor):
    pred = tabpfn_predict(X, regressor)
    tpfn_errors = tabpfn_get_errors(pred, y, "TabPFN")
    tpfn_q_errors = tabpfn_get_quantiles(X, y, pred, regressor, "TabPFN")
    return (tpfn_errors, tpfn_q_errors, pred)

def tabpfn_get_train_test_metrics(X_train, X_test, y_train, y_test, regressor):
    tpfn_errors_train, tpfn_q_errors_train, pred_train = tabpfn_get_metrics(X_train, y_train, regressor)
    tpfn_errors_test, tpfn_q_errors_test, pred_test = tabpfn_get_metrics(X_test, y_test, regressor)
    return (regressor, tpfn_errors_train, tpfn_errors_test, pred_train, pred_test, tpfn_q_errors_train, tpfn_q_errors_test)


# TabPFN (PHE)
def tabpfn_phe_fit(XY_train, XY_test, target, predictors, regressor):
    X_train = XY_train.loc[:, predictors]
    X_test = XY_test.loc[:, predictors]
    y_train = XY_train[target]
    y_test = XY_test[target]

    regressor.fit(X_train, y_train)

    return (X_train, X_test, y_train, y_test, regressor)

def tabpfn_phe_get_metrics(X, y, regressor):
    max_time = 120
    pred = tabpfn_predict(X, regressor)
    phe_tpfn_errors = tabpfn_get_errors(pred, y, f"TabPFN_{max_time}s")
    phe_tpfn_q_errors = pd.DataFrame()
    return (phe_tpfn_errors, phe_tpfn_q_errors, pred)

def tabpfn_phe_get_train_test_metrics(X_train, X_test, y_train, y_test, regressor):
    max_time = regressor.max_time
    phe_tpfn_errors_train, tpfn_q_errors_train, pred_train = tabpfn_phe_get_metrics(X_train, y_train, regressor)
    phe_tpfn_errors_test, tpfn_q_errors_test, pred_test = tabpfn_phe_get_metrics(X_test, y_test, regressor)
    return (regressor, phe_tpfn_errors_train, phe_tpfn_errors_test, pred_train, pred_test, tpfn_q_errors_train, tpfn_q_errors_test)


def get_tabpfn_quantiles(regressor, X_test, y_test, model_name):
    # Predict quantiles
    quantiles = [0.25, 0.5, 0.75]
    quantile_predictions = regressor.predict(
        X_test,
        output_type="quantiles",
        quantiles=quantiles,
    )

    q_n = []
    q_df = []

    for q, q_pred in zip(quantiles, quantile_predictions):
        q_df.append(mean_absolute_percentage_error(y_test, q_pred))
        q_n.append(q)

    q_df = pd.DataFrame(q_df, index=q_n).T
    q_df['Model'] = model_name

    return q_df

def get_reg(dxy, regressor, predictors, target, train_period, test_period, catch, fit_fn):
    XY_train = get_xy(dxy, train_period, catch)
    XY_test =get_xy(dxy, test_period, catch)

    X_train, X_test, y_train, y_test, regressor = fit_fn(XY_train, XY_test, target, predictors, regressor)

    return (X_train, X_test, y_train, y_test, regressor)

def get_predict(dxy, X_pred, y_pred, regressor, batch_id_colls, catch, target, pred_period, pred_fn):
    dc = dxy['Date_Catch_def']
    f = dxy['Fullness_def']
    dt = dxy['Date_Test_def']
    days = dxy['Days_def']
    month_catch = dxy['Month_Catch_def']
    h202_conc = dxy['Concentration_H2O2_def']

    pred_res = pred_fn(X_pred, y_pred, regressor)

    model_errors, model_q_errors, pred = pred_res

    pred_df = dxy.loc[:, batch_id_colls + catch + target]

    pred_df.loc[pred_df[catch[0]].isin(pred_period), f'{target[0]}_pred'] = pred
    pred_df['Date_Catch_def'] = dc
    pred_df['Fullness_def'] = f
    pred_df['Date_Test_def'] = dt
    pred_df['Concentration_H2O2'] = h202_conc
    pred_df['Month_Catch'] = month_catch
    pred_df['Days'] = days

    return (pred_df, model_errors, model_q_errors)

def get_predict_wout_target(dxy, X_pred, regressor, batch_id_colls, catch, pred_period, pred_fn):
    days = dxy['Days_def']
    month_catch = dxy['Month_Catch_def']
    h202_conc = dxy['Concentration_H2O2_def']

    pred = pred_fn(X_pred, regressor)
    pred_df = dxy.loc[:, batch_id_colls + catch]

    pred_df.loc[pred_df[catch[0]].isin(pred_period), "Predicted"] = pred
    pred_df['Concentration_H2O2'] = h202_conc
    pred_df['Month_Catch'] = month_catch
    pred_df['Days'] = days

    return pred_df

def get_train_test_predict(dxy, X_train, X_test, y_train, y_test, regressor, batch_id_colls, catch, target, train_period, test_period, pred_fn):
    dc = dxy['Date_Catch_def']
    f = dxy['Fullness_def']
    dt = dxy['Date_Test_def']
    days = dxy['Days_def']
    month_catch = dxy['Month_Catch_def']
    h202_conc = dxy['Concentration_H2O2_def']

    pred_res = pred_fn(X_train, X_test, y_train, y_test, regressor)

    fitted_model, model_errors_train, model_errors_test, pred_train, pred_test, model_q_errors_train, model_q_errors_test = pred_res

    pred_df = dxy.loc[:, batch_id_colls + catch + target]

    pred_df.loc[pred_df[catch[0]].isin(train_period), f'{target[0]}_pred'] = pred_train
    pred_df.loc[pred_df[catch[0]].isin(test_period), f'{target[0]}_pred'] = pred_test
    pred_df['Date_Catch_def'] = dc
    pred_df['Fullness_def'] = f
    pred_df['Date_Test_def'] = dt
    pred_df['Concentration_H2O2'] = h202_conc
    pred_df['Month_Catch'] = month_catch
    pred_df['Days'] = days

    return (pred_df, model_errors_train, model_errors_test, model_q_errors_train, model_q_errors_test)