import random
from datetime import datetime, timedelta

from sklearn.linear_model import LogisticRegression, RidgeClassifier, LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor

from tabpfn import TabPFNRegressor, TabPFNClassifier

import numpy as np

import torch

import pandas as pd

import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['figure.figsize'] = (5,5)

from cl_tests import cl_worker

import warnings
warnings.filterwarnings("ignore")

if __name__ == '__main__':
    # df = pd.read_csv('/content/drive/MyDrive/Artemias/Dataset_Classified_tests_clim.csv', sep = ';')
    df = pd.read_csv('Dataset_Classified_tests_clim.csv', sep=';')
    df = df.loc[df['Flag_Test'] == 0]
    df.loc[df['Days_between_Test'].isin([np.nan]), 'Days_between_Test'] = 0

    predictors = ['Volume_Batch', 'Fullness', 'Days', 'H_minus', 'H_plus',
                  'Concentration_H2O2', 'Month_Catch']

    clim_preds = ['T_mean_30', 'T_max_30', 'T_min_30', 'T_sum_30', 'Precip_sum_30']

    target = ['Flag_Butch_Part']

    def_preds = ['Date_Catch', 'Date_Test', 'Days_between_Test']
    batch_id_colls = ['ID_Batch', 'ID_Batch_Part']
    year_catch = ['Year_Catch']
    to = 'ID_Batch_Part'

    hminus_diff = ['H_minus_Diff']
    hplus_diff = ['H_plus_Diff']

    batch_coll = 'ID_Batch'

    # Train-test split

    num_batchs = df[['ID_Batch']]
    num_batchs['Num_Elements'] = 1
    num_batchs = num_batchs.groupby(['ID_Batch']).sum()

    test_size = 0.2
    test_num = round(test_size * df.shape[0])

    sep_num = 1
    test_ids_num = 0

    while test_ids_num < test_num:
        test_ids = num_batchs[num_batchs['Num_Elements'] <= sep_num]
        train_ids = num_batchs[num_batchs['Num_Elements'] > sep_num]
        test_ids_num = np.sum(test_ids['Num_Elements'])
        train_ids_num = np.sum(train_ids['Num_Elements'])
        # print(f'Len test_ids = {test_ids.shape[0]}, Num test_ids = {test_ids_num} | Len train_ids = {train_ids.shape[0]}, Num train_ids = {train_ids_num}')

        sep_num += 1

    train_period = list(pd.unique(train_ids.index))
    test_period = list(pd.unique(test_ids.index))

    cl_models = {
        'LogisticRegression': LogisticRegression,
        'RandomForestClassifier': RandomForestClassifier,
        'MLPClassifier': MLPClassifier,
        'GradientBoostingClassifier': GradientBoostingClassifier,
        'TabPFNClassifier': TabPFNClassifier
    }

    collnames = list(df.columns)
    conc_tests = [name for name in collnames if ('0.6_0.8' in name) or ('0.2_0.3_0.4' in name)]

    num_tests = 5

    days_filter = {
        0: ['Days', 10]
    }

    days_filter.update(
        {
            test_id: ['Days_between_Test', None] for test_id in range(1, num_tests)
        }
    )

    levels = [
        {
            'base': predictors, # без клим с меш
            'with-clim-vb': predictors + clim_preds, # с клим и меш
            'with-clim-wout-vb': predictors[1:] + clim_preds,  # с клим и без меш
            'wout-vb': predictors[1:], # без клим и без меш
            #'with-diff': predictors + hminus_diff + hplus_diff,
            #'wout-mc': predictors[:-1]
        },
        {
            'max-min-av': {
                'test' + ''.join(map(str, list(range(1, i + 1)))): str.split(','.join([
                    ','.join(
                        [name_test for name_test in conc_tests if
                         (f'Test_{j}' in name_test) and ('_Max_' in name_test)] +
                        [name_test for name_test in conc_tests if
                         (f'Test_{j}' in name_test) and ('_Min_' in name_test)] +
                        [name_test for name_test in conc_tests if (f'Test_{j}' in name_test) and ('_AV_' in name_test)]
                    )
                    for j in range(1, i + 1)
                ]), sep=',')
                for i in range(1, num_tests + 1)
            }
        },
        cl_models
    ]

    pred_vars = levels[0]

    all_models = []
    elapsed_tests_times = []
    predict_results = []

    start = datetime.now()
    fitted_df_num = 0

    num_threads = 24

    if num_threads >= len(pred_vars):
        num_threads = len(pred_vars)

    num_calc_div = len(pred_vars) // num_threads
    num_calc_mod = len(pred_vars) % num_threads

    num_calc_for_th = [num_calc_div for thread in range(num_threads)]
    num_calc_for_th[-1] += num_calc_mod

    all_df_num = len(pred_vars) * len(levels[1]) * num_tests * len(cl_models)

    print('Test Period - ', test_period)

    #clear_output(wait=True)

    pred_confs_start = datetime.now()

    predict_result = cl_worker(df, batch_coll, pred_vars, levels, days_filter, year_catch, batch_id_colls, train_period, test_period,
                                                 def_preds, target, num_calc_for_th, to, num_threads)
    predict_results.append(predict_result)

    fitted_df_num += len(pred_vars) * len(levels[1]) * num_tests * len(cl_models)
    no_fitted_df_num = all_df_num - fitted_df_num
    elapsed = datetime.now() - start
    elapsed_test = datetime.now() - pred_confs_start
    elapsed_tests_times.append(elapsed_test.total_seconds())
    elapsed_mean = sum(elapsed_tests_times) / len(elapsed_tests_times)
    elapsed_mean_time = timedelta(seconds=elapsed_mean)
    to_end_time = elapsed_mean_time * all_df_num
    print(f'Затрачено времени: {str(elapsed)} | Время выполнения: {str(to_end_time)}')
    print(
            f'Процент выполнения: {round(fitted_df_num / all_df_num * 100)}% | Обработано датафреймов: {fitted_df_num} | Осталось: {no_fitted_df_num} | Общее число датафреймов: {all_df_num}')
    print(
            '================================================================================================================')

    all_errors_train = pd.DataFrame()
    all_errors_test = pd.DataFrame()
    all_preds_train = pd.DataFrame()
    all_preds_test = pd.DataFrame()
    all_cmxs_train = pd.DataFrame()
    all_cmxs_test = pd.DataFrame()

    for thread_id in range(num_threads):
        results_dict = predict_results[0][thread_id]
        all_errors_train = pd.concat([all_errors_train]+results_dict['all_errors_train_list'])
        all_errors_test = pd.concat([all_errors_test]+results_dict['all_errors_test_list'])
        all_preds_train = pd.concat([all_preds_train]+results_dict['all_preds_train_list'])
        all_preds_test = pd.concat([all_preds_test] + results_dict['all_preds_test_list'])
        all_cmxs_train = pd.concat([all_cmxs_train] + results_dict['all_cmxs_train_list'])
        all_cmxs_test = pd.concat([all_cmxs_test] + results_dict['all_cmxs_test_list'])

    all_preds_train.index = list(range(all_preds_train.shape[0]))
    all_preds_test.index = list(range(all_preds_test.shape[0]))

    test_period_name = ''

    all_errors_train.to_excel(f"./Results/Classification_batch/Cl_errors_train{test_period_name}_parallel.xlsx",
                              sheet_name='train')

    all_errors_test.to_excel(f"./Results/Classification_batch/Cl_errors_test{test_period_name}_parallel.xlsx",
                             sheet_name='test')


    all_preds_train.to_csv(f"./Results/Classification_batch/Cl_preds_train{test_period_name}_parallel.csv", sep=';',
                           encoding='utf-8')

    all_preds_test.to_csv(f"./Results/Classification_batch/Cl_preds_test{test_period_name}_parallel.csv", sep=';',
                            encoding='utf-8')

    all_cmxs_train.to_excel(f"./Results/Classification_batch/Cl_cmxs_train{test_period_name}_parallel.xlsx",
                              sheet_name='train')

    all_cmxs_test.to_excel(f"./Results/Classification_batch/Cl_cmxs_test{test_period_name}_parallel.xlsx",
                             sheet_name='test')

    all_errors_train.to_csv(f"./Results/Classification_batch/Cl_errors_train{test_period_name}_parallel.csv", sep=';',
                            encoding='utf-8')

    all_errors_test.to_csv(f"./Results/Classification_batch/Cl_errors_test{test_period_name}_parallel.csv", sep=';',
                            encoding='utf-8')

    all_cmxs_train.to_csv(f"./Results/Classification_batch/Cl_cmxs_train{test_period_name}_parallel.csv", sep=';',
                            encoding='utf-8')

    all_cmxs_test.to_csv(f"./Results/Classification_batch/Cl_cmxs_test{test_period_name}_parallel.csv", sep=';',
                            encoding='utf-8')

    print('Complete!')
