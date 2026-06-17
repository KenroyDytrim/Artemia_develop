import pandas as pd

def load_data(data_path,train_period, test_period, target, predictors, batch_id_colls, catch):
    df = pd.read_csv(data_path, sep=';')
    df['Date_Catch_def'] = df['Date_Catch']
    df['Fullness_def'] = df['Fullness']
    df['Date_Test_def'] = df['Date_Test']
    df['Concentration_H2O2_def'] = df['Concentration_H2O2']
    df['Month_Catch_def'] = df['Month_Catch']
    df['Days_def'] = df['Days']
    df['Days_2'] = df['Days'] ** 2
    df['Days_3'] = df['Days'] ** 3

    dxy = df.loc[
        df[catch[0]].isin(train_period + test_period), target + predictors + batch_id_colls + catch + [
            'Concentration_H2O2_def', 'Month_Catch_def', 'Days_def', 'Date_Catch_def', 'Fullness_def', 'Date_Test_def']]
    dxy = dxy.dropna()
    dxy.index = list(range(dxy.shape[0]))

    return dxy

def load_pred_data(data_path, pred_period, target, predictors, batch_id_colls, catch):
    df = pd.read_csv(data_path, sep=';')
    df['Date_Catch_def'] = df['Date_Catch']
    df['Fullness_def'] = df['Fullness']
    df['Date_Test_def'] = df['Date_Test']
    df['Concentration_H2O2_def'] = df['Concentration_H2O2']
    df['Month_Catch_def'] = df['Month_Catch']
    df['Days_def'] = df['Days']
    df['Days_2'] = df['Days'] ** 2
    df['Days_3'] = df['Days'] ** 3

    dxy = df.loc[
        df[catch[0]].isin(pred_period), target + predictors + batch_id_colls + catch + [
            'Concentration_H2O2_def', 'Month_Catch_def', 'Days_def', 'Date_Catch_def', 'Fullness_def', 'Date_Test_def']]
    dxy = dxy.dropna()
    dxy.index = list(range(dxy.shape[0]))

    return dxy

def get_xy(dxy, period, catch):
    XY = dxy[dxy[catch[0]].isin(period)]
    return XY

def get_pred_xy(dxy, predictors, target, pred_period, catch):
    XY_pred = get_xy(dxy, pred_period, catch)
    X_pred = XY_pred.loc[:, predictors]
    y_pred = XY_pred[target]
    return (X_pred, y_pred)