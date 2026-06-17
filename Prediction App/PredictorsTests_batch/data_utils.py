import random

import numpy as np
from sklearn.metrics import confusion_matrix

import seaborn as sns

import torch

import pandas as pd

import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams['figure.figsize'] = (5,5)

import warnings
warnings.filterwarnings("ignore")


def filter_df(df, filter_preds, days_filter, num_starts, to):
    b_ids = pd.unique(df[to])

    df_b_new = pd.DataFrame()

    for b_id in b_ids:
        df_b_sub = df.loc[df[to] == b_id, :]

        unic_dt = pd.unique(df_b_sub['Date_Test'])

        if unic_dt.shape[0] >= num_starts:
            num_rows = unic_dt[:num_starts]

            df_b_sub_new = pd.DataFrame()
            for st_id in range(num_rows.shape[0]):
                st_filt_value = days_filter[st_id]
                if st_filt_value[1] is not None:
                    df_test = df_b_sub.loc[
                              (df_b_sub['Date_Test'] == unic_dt[st_id]) &
                              (df_b_sub[st_filt_value[0]] <= st_filt_value[1]), :
                              ]
                else:
                    median = np.median(df_b_sub[st_filt_value[0]])
                    std = np.std(df_b_sub[st_filt_value[0]])
                    df_test = df_b_sub.loc[
                              (df_b_sub['Date_Test'] == unic_dt[st_id]) &
                              (df_b_sub[st_filt_value[0]] > median - (2 * std)) &
                              (df_b_sub[st_filt_value[0]] <= median + (2 * std)), :
                              ]

                df_b_sub_new = pd.concat([df_b_sub_new, df_test])

            df_b_new = pd.concat([df_b_new, df_b_sub_new.loc[:, filter_preds]])
    return df_b_new

def filter_df_full(df, filter_preds, days_filter, to):
    b_ids = pd.unique(df[to])

    df_b_new = pd.DataFrame()

    for b_id in b_ids:
        df_b_sub = df.loc[df[to] == b_id, :]

        unic_dt = pd.unique(df_b_sub['Date_Test'])

        df_b_sub_new = pd.DataFrame()
        for st_id in range(unic_dt.shape[0]):
            st_filt_value = days_filter[st_id]
            if st_filt_value[1] is not None:
                df_test = df_b_sub.loc[
                            (df_b_sub['Date_Test'] == unic_dt[st_id]) &
                            (df_b_sub[st_filt_value[0]] <= st_filt_value[1]),:
                          ]
            else:
                median = np.median(df_b_sub[st_filt_value[0]])
                std = np.std(df_b_sub[st_filt_value[0]])
                df_test = df_b_sub.loc[
                            (df_b_sub['Date_Test'] == unic_dt[st_id]) &
                            (df_b_sub[st_filt_value[0]] > median - (2 * std)) &
                            (df_b_sub[st_filt_value[0]] <= median + (2 * std)),:
                          ]

            df_b_sub_new = pd.concat([df_b_sub_new, df_test])

        df_b_new = pd.concat([df_b_new, df_b_sub_new.loc[:, filter_preds]])
    return df_b_new


def draw_cm(cm, labels, subtext = ''):
    # Create a heatmap for visualization
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(f'Confusion Matrix {subtext}')
    plt.show()


'''def filter_df(df, filter_preds, days_filter, num_starts, to):
    b_ids = pd.unique(df[to])

    df_b_new = pd.DataFrame()

    for b_id in b_ids:
        df_b_sub = df.loc[df[to] == b_id, :]

        unic_dt = pd.unique(df_b_sub['Date_Test'])

        if unic_dt.shape[0] >= num_starts:
            num_rows = unic_dt[:num_starts]

            df_b_sub_new = pd.DataFrame()
            for st_id in range(num_rows.shape[0]):
                df_test = df_b_sub.loc[df_b_sub['Date_Test'] == unic_dt[st_id], :]
                if st_id == 0:
                    df_test = df_test.loc[df_test['Days'] <= 10, :]

                if st_id > 0:
                    df_test = df_test.loc[df_test['Days_between_Test'].isin(list(range(20, 41))), :]

                df_b_sub_new = pd.concat([df_b_sub_new, df_test])

            df_b_new = pd.concat([df_b_new, df_b_sub_new.loc[:, filter_preds]])
    return df_b_new

def filter_df_full(df, filter_preds, days_filter, to):
    b_ids = pd.unique(df[to])

    df_b_new = pd.DataFrame()

    for b_id in b_ids:
        df_b_sub = df.loc[df[to] == b_id, :]

        unic_dt = pd.unique(df_b_sub['Date_Test'])

        df_b_sub_new = pd.DataFrame()
        for st_id in range(unic_dt.shape[0]):
            df_test = df_b_sub.loc[df_b_sub['Date_Test'] == unic_dt[st_id], :]

            if st_id == 0:
                df_test = df_test.loc[df_test['Days'] <= 10, :]

            if st_id > 0:
                df_test = df_test.loc[df_test['Days_between_Test'].isin(list(range(20, 41))), :]

            df_b_sub_new = pd.concat([df_b_sub_new, df_test])

        df_b_new = pd.concat([df_b_new, df_b_sub_new.loc[:, filter_preds]])
    return df_b_new'''