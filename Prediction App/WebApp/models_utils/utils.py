import os
import numpy as np
import pandas as pd
import torch
import shelve

from sklearn.metrics import mean_absolute_percentage_error

from tabpfn import TabPFNRegressor
from tabpfn_extensions.post_hoc_ensembles.sklearn_interface import AutoTabPFNRegressor

from app.config import settings
from models_utils.tabpfn_utils import (tabpfn_fit, tabpfn_phe_fit, tabpfn_predict,
                                       tabpfn_get_metrics, tabpfn_phe_get_metrics,
                                       tabpfn_get_train_test_metrics, tabpfn_phe_get_train_test_metrics)

#device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
device = "cuda" if torch.cuda.is_available() else "cpu"

parent_dir = settings.BASE_DIR

models_paths = {
    "tabpfn_path": os.path.join(parent_dir, 'models_cache/TabPFN/tabpfn-v2-regressor.ckpt')
}

models_objs = {
    "TabPFN": TabPFNRegressor(model_path=models_paths["tabpfn_path"], device=device),
    "tabpfn-extensions": AutoTabPFNRegressor(max_time=120, device=device)
}

models_fit_fns = {
    "TabPFN": tabpfn_fit,
    "tabpfn-extensions": tabpfn_phe_fit
}

models_train_test_mets_fns = {
    "TabPFN": tabpfn_get_train_test_metrics,
    "tabpfn-extensions": tabpfn_phe_get_train_test_metrics
}

models_get_mets_fns = {
    "TabPFN": tabpfn_get_metrics,
    "tabpfn-extensions": tabpfn_phe_get_metrics
}

models_get_preds_fns = {
    "TabPFN": tabpfn_predict,
    "tabpfn-extensions": tabpfn_predict
}

class User_Regressor:
    def __init__(self, reg_name, reg_type, saved_models_dir):
        self.reg_name = reg_name
        self.reg_type = reg_type
        self.submodel_path = os.path.join(saved_models_dir, self.reg_type, self.reg_name)
        if (not os.path.isdir(self.submodel_path)):
            os.makedirs(self.submodel_path)

        self.model_path = os.path.join(self.submodel_path, self.reg_name + ".db")
        self.model_bak_path = os.path.join(self.submodel_path, self.reg_name + ".db.bak")
        self.model_dat_path = os.path.join(self.submodel_path, self.reg_name + ".db.dat")
        self.model_dir_path = os.path.join(self.submodel_path, self.reg_name + ".db.dir")

        if (os.path.exists(self.model_bak_path) and os.path.exists(self.model_dat_path) and os.path.exists(self.model_dir_path)):
            # Загрузить файлы модели
            with shelve.open(self.model_path) as db:
                self.regressor = db['obj']
        else:
            self.regressor = models_objs[self.reg_type]

class Trained_Users_Regressors:
    def __init__(self):
        self.regressors = {}

    def __getitem__(self, item):
        if not isinstance(item, str):
            raise TypeError("Индекс должен быть строкой")

        if item in list(self.regressors.keys()):
            return self.regressors[item]
        else:
            return None

    def __setitem__(self, key, value):
        if not isinstance(key, str):
            raise TypeError("Индекс должен быть строкой")

        if isinstance(value, User_Regressor):
            self.regressors[key] = value
        else:
            raise TypeError("Регрессоры должны быть типа User_Regressor")

    def __delitem__(self, key):
        if not isinstance(key, str):
            raise TypeError("Индекс должен быть строкой")

        del self.regressors[key]

class Trained_Regressor_Types:
    def __init__(self):
        self.regressor_types = {}

    def __getitem__(self, item):
        if not isinstance(item, str):
            raise TypeError("Индекс должен быть строкой")

        if item in list(self.regressor_types.keys()):
            return self.regressor_types[item]
        else:
            return None

    def __setitem__(self, key, value):
        if not isinstance(key, str):
            raise TypeError("Индекс должен быть строкой")

        if isinstance(value, Trained_Users_Regressors):
            self.regressor_types[key] = value
        else:
            raise TypeError("Регрессоры должны быть типа Trained_Users_Regressors")

    def __delitem__(self, key):
        if not isinstance(key, str):
            raise TypeError("Индекс должен быть строкой")

        del self.regressor_types[key]