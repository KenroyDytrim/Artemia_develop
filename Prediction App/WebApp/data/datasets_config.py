class DatasetsConfigSample:
    filename: str = 'result_bp_with_climate.json'
    dataset_name: str = 'result_bp_with_climate'
    predictors: list = ['Fullness', 'Days', 'Days_2', 'Days_3', 'Month_Catch',
              'Concentration_H2O2', 'T_mean_30', 'T_max_30', 'T_min_30', 'T_sum_30', 'Precip_sum_30',
              'Days_start_1', 'H2O2_start_1', 'H_minus_start_1',
              'Days_start_2', 'H2O2_start_2', 'H_minus_start_2',
              'Days_start_3', 'H2O2_start_3', 'H_minus_start_3']
    target: list = ['H_minus']
    batch_id_colls: list = ['ID_Batch', 'ID_Batch_Part']
    period_catch_type: list = ['Year_Catch']
    train_period: list = [2020, 2021, 2022]
    test_period: list = [2023]

    config = {
        "filename": filename,
        "dataset_name": dataset_name,
        "predictors": predictors,
        "target": target,
        "batch_id_colls": batch_id_colls,
        "period_catch_type": period_catch_type,
        "train_period": train_period,
        "test_period": test_period,
    }

class PredictDataConfigSample:
    model_type: str = 'TabPFN'
    model_name: str = 'Yarovoe'
    predictors: list = ['Fullness', 'Days', 'Days_2', 'Days_3', 'Month_Catch',
              'Concentration_H2O2', 'T_mean_30', 'T_max_30', 'T_min_30', 'T_sum_30', 'Precip_sum_30',
              'Days_start_1', 'H2O2_start_1', 'H_minus_start_1',
              'Days_start_2', 'H2O2_start_2', 'H_minus_start_2',
              'Days_start_3', 'H2O2_start_3', 'H_minus_start_3']
    target: list = ['H_minus']
    batch_id_colls: list = ['ID_Batch', 'ID_Batch_Part']
    period_catch_type: list = ['Year_Catch']
    pred_period: list = [2023]

    config = {
        "model_type": model_type,
        "model_name": model_name,
        "predictors": predictors,
        "target": target,
        "batch_id_colls": batch_id_colls,
        "period_catch_type": period_catch_type,
        "pred_period": pred_period,
    }