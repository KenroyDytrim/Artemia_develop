import random

import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, cohen_kappa_score)
from sklearn.linear_model import LogisticRegression, RidgeClassifier, LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.preprocessing import StandardScaler

import seaborn as sns

from tabpfn import TabPFNRegressor, TabPFNClassifier

import torch

import multiprocessing

import pandas as pd

from data_utils import filter_df, filter_df_full

import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['figure.figsize'] = (5,5)

import warnings
warnings.filterwarnings("ignore")

# Set the seed value all over the place to make this reproducible.
seed_val = 42

random.seed(seed_val)
np.random.seed(seed_val)
torch.manual_seed(seed_val)
torch.cuda.manual_seed_all(seed_val)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
device0 = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
device1 = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

device_count = torch.cuda.device_count()

def clf_error_metrics(Ycalc, Y, epoch):
    ACC = accuracy_score(Y, Ycalc)
    KAPPA = cohen_kappa_score(Y, Ycalc)
    P = precision_score(Y, Ycalc, average=None)
    R = recall_score(Y, Ycalc, average=None)
    F1 = f1_score(Y, Ycalc, average=None)

    res_dict = {
        'Ov_Acc': ACC,
        'Kappa': KAPPA,
    }

    res_dict.update({
        f"U_Acc_{ind + 1}": P[ind] for ind in range(P.shape[0])
    })

    res_dict.update({
        f"P_Acc_{ind + 1}": R[ind] for ind in range(R.shape[0])
    })

    res_dict.update({
        f"F1-Score_{ind + 1}": F1[ind] for ind in range(F1.shape[0])
    })

    result = pd.DataFrame(res_dict, index=[epoch])

    cm = confusion_matrix(Y, Ycalc)

    return result, cm


# Classifier
def classifier_get_metrics(XY_train, XY_test, target, predictors,
                           clf = None, clf_name = 'None',
                           for_fit = True):
    X_train = XY_train.loc[:,predictors]
    X_test = XY_test.loc[:,predictors]
    y_train = XY_train[target]
    y_test = XY_test[target]

    if (clf is not None) and for_fit:
        clf.fit(X_train, y_train)
    elif (clf is None):
        return None

    pred_train = clf.predict(X_train)
    pred_test = clf.predict(X_test)

    errors_train, cm_train = clf_error_metrics(pred_train, y_train, clf_name)
    errors_test, cm_test = clf_error_metrics(pred_test, y_test, clf_name)

    try:
        pred_train_proba = clf.predict_proba(X_train)
        pred_test_proba = clf.predict_proba(X_test)
    except:
        pred_train_proba = []
        pred_test_proba = []

    return (clf, errors_train, errors_test,
                  cm_train, cm_test,
                  np.array(pred_train), np.array(pred_test),
                  pred_train_proba, pred_test_proba)


def calc_pred_confs_cl(df, batch_coll, levels, days_filter, pred_w_tests, preds_w_key, pred_key, year_catch, batch_id_colls, train_period, test_period, def_preds, target, return_dict_thread, to):
    test_keys = list(pred_w_tests.keys())
    models = levels[2]

    for test_id in range(len(test_keys)):
        test_key = test_keys[test_id]

        filter_preds = year_catch + pred_w_tests[test_key] + target

        dop_columns = pd.unique([batch_coll] + batch_id_colls + filter_preds + def_preds)

        df_filtred = filter_df(df, dop_columns, days_filter, test_id + 1, to) # if test_id > 0 else filter_df_full(df, batch_id_colls + filter_preds + def_preds, days_filter, to)

        dxy = df_filtred.loc[df_filtred[batch_coll].isin(train_period + test_period), :].dropna()
        dxy.index = list(range(dxy.shape[0]))

        scaler = StandardScaler()

        dxy.loc[:, pred_w_tests[test_key]] = scaler.fit_transform(dxy.loc[:, pred_w_tests[test_key]])

        XY_train = dxy[dxy[batch_coll].isin(train_period)]
        XY_test = dxy[dxy[batch_coll].isin(test_period)]

        errors_train = pd.DataFrame()
        errors_test = pd.DataFrame()
        preds_train = pd.DataFrame()
        preds_test = pd.DataFrame()
        cmxs_train = pd.DataFrame()
        cmxs_test = pd.DataFrame()

        if XY_train.shape[0] and XY_test.shape[0]:
            cn_train_fact = np.sort(pd.unique(XY_train[target[0]]))
            cn_test_fact = np.sort(pd.unique(XY_test[target[0]]))

            for model_name in list(models.keys()):
                if model_name == 'TabPFNClassifier':
                    if device_count > 1:
                        if test_id % 2:
                            clf = models[model_name](device=device0)
                        else:
                            clf = models[model_name](device=device1)
                    else:
                        clf = models[model_name](device=device)
                else:
                    clf = models[model_name]()

                fitted_model, model_errors_train, model_errors_test, cm_train, cm_test, pred_train, pred_test, pred_train_proba, pred_test_proba = classifier_get_metrics(
                    XY_train, XY_test, target, pred_w_tests[test_key], clf=clf, clf_name=model_name,
                    for_fit=True)

                cn_train_pred = np.sort(pd.unique(pred_train))
                cn_test_pred = np.sort(pd.unique(pred_test))

                model_errors_train['Model'] = model_name
                model_errors_test['Model'] = model_name

                model_errors_train['Cl_Num_Train_Fact'] = cn_train_fact.shape[0]
                model_errors_train['Cl_Num_Test_Fact'] = cn_test_fact.shape[0]
                model_errors_test['Cl_Num_Train_Fact'] = cn_train_fact.shape[0]
                model_errors_test['Cl_Num_Test_Fact'] = cn_test_fact.shape[0]

                model_errors_train['Cl_Num_Train_Pred'] = cn_train_pred.shape[0]
                model_errors_train['Cl_Num_Test_Pred'] = cn_test_pred.shape[0]
                model_errors_test['Cl_Num_Train_Pred'] = cn_train_pred.shape[0]
                model_errors_test['Cl_Num_Test_Pred'] = cn_test_pred.shape[0]

                errors_train = pd.concat([errors_train, model_errors_train])
                errors_test = pd.concat([errors_test, model_errors_test])

                cn_train = np.union1d(cn_train_pred, cn_train_fact)
                cn_test = np.union1d(cn_test_pred, cn_test_fact)

                cm_train = np.concatenate((cn_train[:, np.newaxis], cm_train), axis=1)
                cm_train = pd.DataFrame(
                    data=cm_train,
                    columns=['True'] + [f'Pred_{str(name)}' for name in cn_train]
                )

                cm_test = np.concatenate((cn_test[:, np.newaxis], cm_test), axis=1)
                cm_test = pd.DataFrame(
                    data=cm_test,
                    columns=['True'] + [f'Pred_{str(name)}' for name in cn_test]
                )

                cm_train['Model'] = model_name
                cm_test['Model'] = model_name

                cm_train['Cl_Num_Train_Fact'] = cn_train_fact.shape[0]
                cm_test['Cl_Num_Train_Fact'] = cn_train_fact.shape[0]
                cm_train['Cl_Num_Test_Fact'] = cn_test_fact.shape[0]
                cm_test['Cl_Num_Test_Fact'] = cn_test_fact.shape[0]

                cm_train['Cl_Num_Train_Pred'] = cn_train_pred.shape[0]
                cm_test['Cl_Num_Train_Pred'] = cn_train_pred.shape[0]
                cm_train['Cl_Num_Test_Pred'] = cn_test_pred.shape[0]
                cm_test['Cl_Num_Test_Pred'] = cn_test_pred.shape[0]

                cmxs_train = pd.concat([cmxs_train, cm_train])
                cmxs_test = pd.concat([cmxs_test, cm_test])

                pred_df = dxy.loc[:, batch_id_colls + year_catch + def_preds + target]

                train_proba_df = pd.DataFrame(pred_train_proba,
                                              index=XY_train.index,
                                              columns=[f'P_{i}' for i in range(pred_train_proba.shape[1])]
                                              ) if pred_train_proba.shape[1] else pd.DataFrame()
                test_proba_df = pd.DataFrame(pred_test_proba,
                                             index=XY_test.index,
                                             columns=[f'P_{i}' for i in range(pred_test_proba.shape[1])]
                                             ) if pred_test_proba.shape[1] else pd.DataFrame()

                pred_df_train = pred_df.loc[XY_train.index, :]
                pred_df_test = pred_df.loc[XY_test.index, :]

                pred_df_train = pd.concat([pred_df_train, train_proba_df], axis=1)
                pred_df_test = pd.concat([pred_df_test, test_proba_df], axis=1)

                pred_df_train[f'{target[0]}_pred'] = pred_train
                pred_df_test[f'{target[0]}_pred'] = pred_test
                pred_df_train['Num_Values'] = XY_train.shape[0]
                pred_df_test['Num_Values'] = XY_test.shape[0]

                pred_df_train['Cl_Num_Fact'] = cn_train_fact.shape[0]
                pred_df_test['Cl_Num_Fact'] = cn_test_fact.shape[0]
                pred_df_train['Cl_Num_Pred'] = cn_train_pred.shape[0]
                pred_df_test['Cl_Num_Pred'] = cn_test_pred.shape[0]

                pred_df_train['Model'] = model_name
                pred_df_test['Model'] = model_name

                preds_train = pd.concat([preds_train, pred_df_train])
                preds_test = pd.concat([preds_test, pred_df_test])

                torch.cuda.empty_cache()

            errors_train['ID_Test'] = test_key
            errors_test['ID_Test'] = test_key
            preds_train['ID_Test'] = test_key
            preds_test['ID_Test'] = test_key
            cmxs_train['ID_Test'] = test_key
            cmxs_test['ID_Test'] = test_key

            errors_train['Pred_Conf'] = pred_key
            errors_test['Pred_Conf'] = pred_key
            preds_train['Pred_Conf'] = pred_key
            preds_test['Pred_Conf'] = pred_key
            cmxs_train['Pred_Conf'] = pred_key
            cmxs_test['Pred_Conf'] = pred_key

            errors_train['Pred_Type'] = preds_w_key
            errors_test['Pred_Type'] = preds_w_key
            preds_train['Pred_Type'] = preds_w_key
            preds_test['Pred_Type'] = preds_w_key
            cmxs_train['Pred_Type'] = preds_w_key
            cmxs_test['Pred_Type'] = preds_w_key

            errors_train['Test_Period'] = test_period[0]
            errors_test['Test_Period'] = test_period[0]
            preds_train['Test_Period'] = test_period[0]
            preds_test['Test_Period'] = test_period[0]
            cmxs_train['Test_Period'] = test_period[0]
            cmxs_test['Test_Period'] = test_period[0]

            errors_train['Num_Values'] = XY_train.shape[0]
            errors_test['Num_Values'] = XY_test.shape[0]
            cmxs_train['Num_Values'] = XY_train.shape[0]
            cmxs_test['Num_Values'] = XY_test.shape[0]

            errors_train['Batch_Num_Train'] = pd.unique(XY_train['ID_Batch']).shape[0]
            errors_train['Batch_Num_Test'] = pd.unique(XY_test['ID_Batch']).shape[0]
            errors_test['Batch_Num_Train'] = pd.unique(XY_train['ID_Batch']).shape[0]
            errors_test['Batch_Num_Test'] = pd.unique(XY_test['ID_Batch']).shape[0]
            preds_train['Batch_Num'] = pd.unique(XY_train['ID_Batch']).shape[0]
            preds_test['Batch_Num'] = pd.unique(XY_test['ID_Batch']).shape[0]
            cmxs_train['Batch_Num_Train'] = pd.unique(XY_train['ID_Batch']).shape[0]
            cmxs_test['Batch_Num_Train'] = pd.unique(XY_train['ID_Batch']).shape[0]
            cmxs_train['Batch_Num_Test'] = pd.unique(XY_test['ID_Batch']).shape[0]
            cmxs_test['Batch_Num_Test'] = pd.unique(XY_test['ID_Batch']).shape[0]

            errors_train['BP_Num_Train'] = pd.unique(XY_train['ID_Batch_Part']).shape[0]
            errors_train['BP_Num_Test'] = pd.unique(XY_test['ID_Batch_Part']).shape[0]
            errors_test['BP_Num_Train'] = pd.unique(XY_train['ID_Batch_Part']).shape[0]
            errors_test['BP_Num_Test'] = pd.unique(XY_test['ID_Batch_Part']).shape[0]
            preds_train['BP_Num_Train'] = pd.unique(XY_train['ID_Batch_Part']).shape[0]
            preds_test['BP_Num_Test'] = pd.unique(XY_test['ID_Batch_Part']).shape[0]
            preds_train['BP_Num'] = pd.unique(dxy['ID_Batch_Part']).shape[0]
            preds_test['BP_Num'] = pd.unique(dxy['ID_Batch_Part']).shape[0]
            cmxs_train['BP_Num_Train'] = pd.unique(XY_train['ID_Batch_Part']).shape[0]
            cmxs_test['BP_Num_Train'] = pd.unique(XY_train['ID_Batch_Part']).shape[0]
            cmxs_train['BP_Num_Test'] = pd.unique(XY_test['ID_Batch_Part']).shape[0]
            cmxs_test['BP_Num_Test'] = pd.unique(XY_test['ID_Batch_Part']).shape[0]

            return_dict_thread['all_errors_train_list'].append(errors_train)
            return_dict_thread['all_errors_test_list'].append(errors_test)
            return_dict_thread['all_preds_train_list'].append(preds_train)
            return_dict_thread['all_preds_test_list'].append(preds_test)
            return_dict_thread['all_cmxs_train_list'].append(cmxs_train)
            return_dict_thread['all_cmxs_test_list'].append(cmxs_test)
    return return_dict_thread


def calc_pred_vars_cl(df, batch_coll, levels, days_filter, pred_vars_keys, year_catch, batch_id_colls, train_period, test_period, def_preds, target, return_dict, thread, to):
    return_dict[thread] = {
        'all_errors_train_list' : [],
        'all_errors_test_list' : [],
        'all_preds_train_list' : [],
        'all_preds_test_list': [],
        'all_cmxs_train_list': [],
        'all_cmxs_test_list': []
    }

    preds_w_tests = levels[1]

    for pred_key in pred_vars_keys:
        pred_var = levels[0][pred_key]

        for preds_w_key in list(preds_w_tests.keys()):
            pred_w_tests = preds_w_tests[preds_w_key]

            for test_key in list(pred_w_tests.keys()):
                pred_w_tests[test_key] = pred_var + pred_w_tests[test_key]

            return_dict[thread] = calc_pred_confs_cl(df, batch_coll, levels, days_filter, pred_w_tests, preds_w_key, pred_key, year_catch, batch_id_colls, train_period, test_period, def_preds, target, return_dict[thread], to)


def cl_worker(df, batch_coll, pred_vars, levels, days_filter, year_catch, batch_id_colls, train_period, test_period, def_preds, target, num_calc_for_th, to, num_threads = 4):
    # num_threads - количество потоков
    # num_calc - количество операций на поток
    pred_vars_keys = list(pred_vars.keys())

    processes = []
    left = 0
    right = num_calc_for_th[0]
    result_dict = {}

    with multiprocessing.Manager() as manager:
        return_dict = manager.dict()

        for thread in range(num_threads):
            pred_vars_keys_t = pred_vars_keys[left:right]
            print('Поток №', thread + 1, '| Итераций', num_calc_for_th[thread])
            p = multiprocessing.Process(target=calc_pred_vars_cl, args=(df, batch_coll, levels, days_filter, pred_vars_keys_t, year_catch, batch_id_colls, train_period, test_period, def_preds, target, return_dict, thread, to))
            left = right
            right+=num_calc_for_th[thread]
            processes.append(p)
            p.start()

        # Подождем, пока все потоки
        # завершат свою работу.
        for p in processes:
            p.join()

        #print(return_dict.values())
        result_dict = return_dict.values()

    return result_dict