import pandas as pd
import numpy as np
from datetime import datetime
import os

# Конвертация даты в единый формат
def convert_date(date_str):
    try:
        parsed_date = pd.to_datetime(date_str, format='%d.%m.%Y', errors='coerce')
        if not pd.isna(parsed_date):
            return parsed_date.strftime('%d.%m.%Y')
        for fmt in ['%Y.%m.%d', '%d-%m-%Y', '%Y-%m-%d', '%m/%d/%Y', '%Y/%m/%d']:
            parsed_date = pd.to_datetime(date_str, format=fmt, errors='coerce')
            if not pd.isna(parsed_date):
                return parsed_date.strftime('%d.%m.%Y')
        return date_str
    except:
        return date_str

# Стандартизация идентификаторов партий
def standardize_id(value):
    trans = str.maketrans('АВСЕТОРНКМХ', 'ABCETOPHKMX')
    value = str(value).translate(trans).replace(" ", "").replace(".", "")
    value = value[:5] if len(value) > 5 else value
    if len(value) > 3:
        return f"{value[0]}.{value[1:3]}.{value[3:]}"
    elif value:
        return f"{value[0]}.{value[1:]}"
    return value

# Определение недели в месяце
def week_of_month(date):
    if pd.isna(date):
        return None
    if isinstance(date, str):
        date = datetime.strptime(date, '%d.%m.%Y')
    first_day = date.replace(day=1)
    first_weekday = first_day.weekday()
    return (date.day + first_weekday) // 7 + 1

# Проверка формата файла
def validate_file_format(file_path):  
    ext = os.path.splitext(file_path)[1].lower()
    return ext in ['.xlsx', '.xls', '.csv']