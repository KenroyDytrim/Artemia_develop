import os  # Для работы с операционной системой, например, для доступа к переменным окружения.
import json

import aiofiles
import shutil
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
# APIRouter: для организации маршрутов API.
# UploadFile, File: для обработки загружаемых файлов.
# Depends: для инъекции зависимостей.
# HTTPException: для возврата HTTP-ошибок.

import shelve

#from easy_async_tg_notify import Notifier
# Notifier: для асинхронной отправки уведомлений в Telegram.

from app.api.schemas import Message
# Message: схема данных (Pydantic) для описания структуры сообщения.

#from app.dependencies.auth_dep import get_notifier, get_current_admin_user
from app.dependencies.auth_dep import get_current_admin_user, get_current_user
# get_notifier: зависимость для уведомлений.
# get_current_admin_user: зависимость для проверки прав администратора.

from app.auth.models import User
# User: модель пользователя из модуля авторизации.

from app.config import settings
from data.datasets_config import DatasetsConfigSample, PredictDataConfigSample
# settings: настройки приложения.

from data.data_utils import load_data, load_pred_data, get_pred_xy
from models_utils.tabpfn_utils import get_reg, get_train_test_predict, get_predict, get_predict_wout_target
from models_utils.utils import Trained_Regressor_Types, Trained_Users_Regressors, User_Regressor, models_objs, models_fit_fns, models_train_test_mets_fns, models_get_mets_fns, models_get_preds_fns

parent_dir = settings.BASE_DIR
res_dir = os.path.join(parent_dir, 'data', 'results')
train_res_dir = os.path.join(res_dir, 'train')
pred_res_dir = os.path.join(res_dir, 'predict')
datasets_dir = os.path.join(parent_dir, 'data', 'datasets')
train_datasets_dir = os.path.join(datasets_dir, 'train')
pred_datasets_dir = os.path.join(datasets_dir, 'predict')
model_types_dir = os.path.join(parent_dir, 'models')
saved_models_dir = os.path.join(parent_dir, 'save_models')

trained_regressor_types = Trained_Regressor_Types()

router = APIRouter(prefix='/api', tags=['API'])

@router.post('/send_train_file')
async def send_train_file(dataset_name: str = None,
                    file: UploadFile = File(...)):

    try:
        dir_path = os.path.join(train_datasets_dir, dataset_name)
        if (not os.path.isdir(dir_path)):
            os.makedirs(dir_path)

        file_path = os.path.join(dir_path, file.filename)

        async with aiofiles.open(file_path, 'wb') as out_file:
            content = await file.read()  # async read
            await out_file.write(content)  # async write

        def_config_filename = dataset_name + ".json"
        def_config_path = os.path.join(dir_path, def_config_filename)

        if (not os.path.exists(def_config_path)):
            datasets_config = DatasetsConfigSample()
            datasets_config.config['dataset_name'] = dataset_name
            datasets_config.config['filename'] = def_config_filename
            with open(def_config_path, "w", encoding="utf-8") as file:
                json.dump(datasets_config.config, file)
        return {"status": "success", "message": "Документ отправлен"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post('/send_pred_file')
async def send_pred_file(model_type: str,
                         model_name: str,
                         dataset_name: str = None,
                    file: UploadFile = File(...)):

    try:
        dir_path = os.path.join(pred_datasets_dir, model_type, model_name, dataset_name)
        if (not os.path.isdir(dir_path)):
            os.makedirs(dir_path)

        file_path = os.path.join(dir_path, file.filename)

        async with aiofiles.open(file_path, 'wb') as out_file:
            content = await file.read()  # async read
            await out_file.write(content)  # async write
        return {"status": "success", "message": "Документ отправлен"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/all_model_types/")
def all_model_types() -> list:
    list_model_types = [name for name in os.listdir(model_types_dir) if "__pycache__" not in name]
    return list_model_types

@router.get("/all_files/")
def get_all_files() -> list:
    list_files = [name for name in os.listdir(train_datasets_dir) if "__pycache__" not in name]
    return list_files

@router.get("/all_pred_files/")
def get_all_pred_files(model_type:str, model_name:str) -> list:
    files_path = os.path.join(pred_datasets_dir, model_type, model_name)
    if (not os.path.isdir(files_path)):
        os.makedirs(files_path)
    list_files = [name for name in os.listdir(files_path) if "__pycache__" not in name]
    return list_files

@router.get("/all_config_files/")
def get_all_config_files(filename: Message) -> list:
    dataset_name = filename.text.split(sep=".")[0]
    configs_path = os.path.join(train_datasets_dir, dataset_name)
    if (not os.path.isdir(configs_path)):
        os.makedirs(configs_path)
    list_files = os.listdir(configs_path)
    list_files_endswith = [file for file in list_files if file.endswith(".json")]
    return list_files_endswith

@router.get("/all_pred_config_files/")
def get_all_pred_config_files(model_type:str, model_name:str) -> list:
    configs_path = os.path.join(saved_models_dir, model_type, model_name)
    if (not os.path.isdir(configs_path)):
        os.makedirs(configs_path)
    list_files = os.listdir(configs_path)
    list_files_endswith = [file for file in list_files if file.endswith(".json")]
    return list_files_endswith

@router.get("/all_models_in_type/")
def all_models_in_type(model_type: Message) -> list:
    try:
        model_type_path = os.path.join(saved_models_dir, model_type.text)
        if (not os.path.isdir(model_type_path)):
            os.makedirs(model_type_path)

        list_models_in_type = [name for name in os.listdir(model_type_path) if ("__pycache__" not in name) or ("." not in name)]

        return list_models_in_type
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/pick_file")
def pick_file(filename:str, dataset_name:str) -> dict:
    try:
        config_filename = filename + ".json"
        config_path = os.path.join(train_datasets_dir, dataset_name, config_filename)

        if (not os.path.exists(config_path)):
            datasets_config = DatasetsConfigSample()
            datasets_config.config['dataset_name'] = dataset_name
            datasets_config.config['filename'] = config_filename
            with open(config_path, "w", encoding="utf-8") as file:
                json.dump(datasets_config.config, file)
            return {"status": "success", "message": f"Файл {filename} создан"}
        else:
            return {"status": "success", "message": f"Файл {filename} выбран"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/update_config_file")
def update_config_file(filename: str,
                       dataset_name: str,
                       predictors: str,
                       target: str,
                       batch_id_colls: str,
                       period_catch_type: str,
                       train_period: str,
                       test_period: str,
                       user_data: User = Depends(get_current_admin_user)):
    try:
        updated_config = {
            "filename": filename,
            "dataset_name": dataset_name,
            "predictors": [str(value) for value in predictors.split(sep=",") if value],
            "target": [str(value) for value in target.split(sep=",") if value],
            "batch_id_colls": [str(value) for value in batch_id_colls.split(sep=",") if value],
            "period_catch_type": [str(value) for value in period_catch_type.split(sep=",") if value],
            "train_period": [int(period) for period in train_period.split(sep=",") if period],
            "test_period": [int(period) for period in test_period.split(sep=",") if period],
        }

        dir_path = os.path.join(train_datasets_dir, dataset_name)
        if (not os.path.isdir(dir_path)):
            os.makedirs(dir_path)

        config_path = os.path.join(train_datasets_dir, dataset_name, filename)

        if (not os.path.exists(config_path)):
            with open(config_path, "w", encoding="utf-8") as file:
                json.dump(updated_config, file)
            return {"status": "success", "message": f"Файл {filename} создан"}
        else:
            with open(config_path, "w", encoding="utf-8") as file:
                json.dump(updated_config, file)
            return {"status": "success", "message": f"Файл {filename} обновлён"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/update_pred_config_file")
def update_pred_config_file(model_type: str,
                       model_name: str,
                       predictors: str,
                       target: str,
                       batch_id_colls: str,
                       period_catch_type: str,
                       pred_period: str,
                       user_data: User = Depends(get_current_user)):
    try:
        updated_config = {
            "model_type": model_type,
            "model_name": model_name,
            "predictors": [str(value) for value in predictors.split(sep=",") if value],
            "target": [str(value) for value in target.split(sep=",") if value],
            "batch_id_colls": [str(value) for value in batch_id_colls.split(sep=",") if value],
            "period_catch_type": [str(value) for value in period_catch_type.split(sep=",") if value],
            "pred_period": [int(period) for period in pred_period.split(sep=",") if period],
        }

        submodel_path = os.path.join(saved_models_dir, model_type, model_name)
        model_config_path = os.path.join(submodel_path, model_name + ".json")

        if (not os.path.exists(model_config_path)):
            with open(model_config_path, "w", encoding="utf-8") as file:
                json.dump(updated_config, file)
            return {"status": "success", "message": f"Файл {model_name}.json создан"}
        else:
            with open(model_config_path, "w", encoding="utf-8") as file:
                json.dump(updated_config, file)
            return {"status": "success", "message": f"Файл {model_name}.json обновлён"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/get_config_file")
def get_config_file(filename: Message,
                    dataset_name: str = None) -> dict:
    config_file_path = os.path.join(train_datasets_dir, dataset_name, filename.text)
    print(config_file_path)

    with open(config_file_path, 'r', encoding='utf-8') as file:
        dict_data = json.load(file)
    print(dict_data)
    return dict_data

@router.get("/get_pred_config_file")
def get_pred_config_file(filename: Message,
                         model_type: str,
                         model_name: str) -> dict:
    submodel_path = os.path.join(saved_models_dir, model_type, model_name)
    model_config_path = os.path.join(submodel_path, filename.text)

    with open(model_config_path, 'r', encoding='utf-8') as file:
        dict_data = json.load(file)
    print(dict_data)
    return dict_data

@router.get("/get_pred_res_file")
def get_pred_res_file(filename: Message,
                         model_type: str,
                         model_name: str) -> dict:
    pred_res_path = os.path.join(pred_res_dir, model_type, model_name)
    res_file_path = os.path.join(pred_res_path, filename.text, "pred_df.json")

    with open(res_file_path, 'r', encoding='utf-8') as file:
        dict_data = json.load(file)
    print(dict_data)
    return dict_data

@router.post("/train_model")
def train_model(model_type: str,
                model_name: str,
                dataset_name: str,
                config_filename: str):
    dataset_path = os.path.join(train_datasets_dir, dataset_name, dataset_name + ".csv")
    config_path = os.path.join(train_datasets_dir, dataset_name, config_filename)

    dir_path = os.path.join(train_res_dir, model_type, model_name, dataset_name)
    if (not os.path.isdir(dir_path)):
        os.makedirs(dir_path)

    submodel_path = os.path.join(saved_models_dir, model_type, model_name)
    if (not os.path.isdir(submodel_path)):
        os.makedirs(submodel_path)

    result_format = ".json"
    #try:
    with open(config_path, 'r', encoding='utf-8') as file:
        config_data = json.load(file)

    regressor_types = trained_regressor_types[model_type]
    '''if not regressor_types:
        trained_regressor_types[model_type] = Trained_Users_Regressors()
        regressor_types = trained_regressor_types[model_type]'''

    user_regressors = regressor_types[model_name]
    '''if not user_regressors:
        regressor_types[model_name] = User_Regressor(model_name, model_type, saved_models_dir)
        trained_regressor_types[model_type] = regressor_types
        user_regressors = regressor_types[model_name]'''

    dxy = load_data(dataset_path, config_data["train_period"], config_data["test_period"], config_data["target"],
                    config_data["predictors"], config_data["batch_id_colls"], config_data["period_catch_type"])

    X_train, X_test, y_train, y_test, regressor = get_reg(dxy, user_regressors.regressor, config_data["predictors"],
                                                          config_data["target"],
                                                          config_data["train_period"], config_data["test_period"],
                                                          config_data["period_catch_type"],
                                                          models_fit_fns[model_type])

    pred_df, model_errors_train, model_errors_test, model_q_errors_train, model_q_errors_test = get_train_test_predict(
        dxy, X_train, X_test,
        y_train, y_test,
        user_regressors.regressor, config_data["batch_id_colls"],
        config_data["period_catch_type"], config_data["target"],
        config_data["train_period"], config_data["test_period"],
        models_train_test_mets_fns[model_type])
    res_list = [
        pred_df.to_dict(orient="dict"),
        model_errors_train.to_dict(orient="dict"),
        model_errors_test.to_dict(orient="dict"),
        model_q_errors_train.to_dict(orient="dict"),
        model_q_errors_test.to_dict(orient="dict")
    ]

    res_path_list = [
        os.path.join(dir_path, "pred_df" + result_format),
        os.path.join(dir_path, "model_errors_train" + result_format),
        os.path.join(dir_path, "model_errors_test" + result_format),
        os.path.join(dir_path, "model_q_errors_train" + result_format),
        os.path.join(dir_path, "model_q_errors_test" + result_format)
    ]

    for res_id in range(len(res_list)):
        with open(res_path_list[res_id], "w", encoding="utf-8") as file:
            json.dump(res_list[res_id], file)

    # сохранить файлы модели
    with shelve.open(os.path.join(submodel_path, model_name + ".db")) as db:
        db['obj'] = user_regressors.regressor

    # сохранить конфиг модели
    model_config_path = os.path.join(submodel_path, model_name + result_format)

    pred_data_config = PredictDataConfigSample()

    pred_data_config.config["model_type"] = model_type
    pred_data_config.config["model_name"] = model_name

    with open(model_config_path, "w", encoding="utf-8") as file:
        json.dump(pred_data_config.config, file)

    return {"status": "success", "message": f"Результаты обучения успешно сохранены!"}
    #except Exception as e:
        #raise HTTPException(status_code=500, detail=str(e))

@router.post("/predict_model")
def predict_model(pred_name: str,
                  model_type: str,
                  model_name: str,
                  pred_config_filename: str):
    dataset_path = os.path.join(pred_datasets_dir, pred_name, pred_name + ".csv")
    submodel_path = os.path.join(saved_models_dir, model_type, model_name)
    config_path = os.path.join(submodel_path, pred_config_filename)

    res_path = os.path.join(pred_res_dir, model_type, model_name, pred_name)
    if (not os.path.isdir(res_path)):
        os.makedirs(res_path)

    result_format = ".json"
    #try:
    with open(config_path, 'r', encoding='utf-8') as file:
        config_data = json.load(file)

    regressor_types = trained_regressor_types[model_type]
    user_regressors = regressor_types[model_name]

    dxy = load_pred_data(dataset_path, config_data["pred_period"], config_data["target"],
                         config_data["predictors"], config_data["batch_id_colls"], config_data["period_catch_type"])

    X_pred, y_pred = get_pred_xy(dxy, config_data["predictors"], config_data["target"],
                                 config_data["pred_period"], config_data["period_catch_type"])

    pred_df, model_errors, model_q_errors = get_predict(dxy, X_pred, y_pred,
                                                        user_regressors.regressor, config_data["batch_id_colls"],
                                                        config_data["period_catch_type"], config_data["target"],
                                                        config_data["pred_period"], models_get_mets_fns[model_type])

    res_list = [
        pred_df.to_dict(orient="dict"),
        model_errors.to_dict(orient="dict"),
        model_q_errors.to_dict(orient="dict")
    ]

    res_path_list = [
        os.path.join(res_path, "pred_df" + result_format),
        os.path.join(res_path, "model_errors" + result_format),
        os.path.join(res_path, "model_q_errors" + result_format)
    ]

    for res_id in range(len(res_list)):
        with open(res_path_list[res_id], "w", encoding="utf-8") as file:
            json.dump(res_list[res_id], file)
    return {"status": "success", "message": f"Результаты предсказания успешно сохранены!"}
    #except Exception as e:
        #raise HTTPException(status_code=500, detail=str(e))

@router.post("/pick_model_type")
def pick_model_type(model_type: str) -> dict:
    try:
        regressor_types = trained_regressor_types[model_type]
        if not regressor_types:
            print("Тип модели не обучен ранее")
            trained_regressor_types[model_type] = Trained_Users_Regressors()

        model_type_path = os.path.join(saved_models_dir, model_type)
        if (not os.path.isdir(model_type_path)):
            os.makedirs(model_type_path)
        return {"status": "success", "message": f"Тип модели {model_type} выбран"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/pick_model")
def pick_model(model_type: str,
               model_name: str) -> dict:
    try:
        regressor_types = trained_regressor_types[model_type]
        if not regressor_types:
            trained_regressor_types[model_type] = Trained_Users_Regressors()
            regressor_types = trained_regressor_types[model_type]

        user_regressor = regressor_types[model_name]
        if not user_regressor:
            regressor_types[model_name] = User_Regressor(model_name, model_type, saved_models_dir)
        trained_regressor_types[model_type] = regressor_types
        return {"status": "success", "message": f"Модель {model_type} / {model_name} выбрана"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))