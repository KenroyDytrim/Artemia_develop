import pandas as pd
import numpy as np
import re
from utils.constants import CONCENTRATION_PAIRS, CONCENTRATIONS
from utils.helpers import convert_date, standardize_id

# Модуль для очистки и предобработки данных
class DataCleaner:
    def __init__(self):
        self.concentration_pairs = CONCENTRATION_PAIRS
        self.concentrations = CONCENTRATIONS
    
    # Конвертация даты в единый формат
    def convert_date(self, date_str):
        return convert_date(date_str)
    
    # Стандартизация идентификаторов партий
    def standardize_id(self, value):
        return standardize_id(value)
    
    # Основная очистка DataFrame
    def clean_dataframe(self, df, progress_callback=None):
        if df is None:
            return None, "Нет данных для очистки"
        
        df = df.copy()
        
        # Конвертация дат
        for col in ['Дата сбора', 'Дата теста']:
            if col in df.columns:
                df[col] = df[col].apply(self.convert_date)
        
        # Заполнение пропусков
        if 'Номер промывки' in df.columns:
            df.loc[:, 'Номер промывки'] = df['Номер промывки'].ffill()
        
        cols_to_fill = ['Партия', 'Дата сбора', 'Количество мешков', 'Полнота %']
        for col in cols_to_fill:
            if col in df.columns:
                df[col] = df.groupby('Номер промывки', dropna=False)[col].ffill()

        # Стандартизация идентификаторов
        if 'Партия' in df.columns:
            df['Партия'] = df['Партия'].apply(self.standardize_id)
        if 'Номер промывки' in df.columns:
            df['Номер промывки'] = df['Номер промывки'].apply(self.standardize_id)
        
        # Удаление пустых строк
        mask = (df['Партия'].isna() | df['Партия'].astype(str).str.strip().eq('') |
                df['Номер промывки'].isna() | df['Номер промывки'].astype(str).str.strip().eq(''))
        df = df[~mask].reset_index(drop=True)
        
        # Замена 'нет данных' на пустую строку
        df = df.replace('нет данных', '')

        # Удаление строк с пустыми тестами
        test_columns = [pair[0] for pair in self.concentration_pairs] + [pair[1] for pair in self.concentration_pairs]
        existing_test_cols = [col for col in test_columns if col in df.columns]
        df = df.dropna(subset=existing_test_cols, how='all')
        
        # Конвертация числовых столбцов
        for col in existing_test_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        return df, f"Очистка завершена. Осталось строк: {len(df)}"
    
    # Фильтрация по валидным записям
    def filter_valid_records(self, df):
        def is_valid_party(party):
            return bool(re.fullmatch(r'^[A-Za-z]\.\d{2}$', str(party))) if pd.notna(party) else False
        
        def is_valid_wash(party, wash):
            return (pd.notna(wash) and str(wash).startswith(f"{party}.") and 
                    bool(re.fullmatch(r'^\d{2}$', str(wash).split(".")[-1])))
        
        mask = df.apply(lambda r: is_valid_party(r["Партия"]) and is_valid_wash(r["Партия"], r["Номер промывки"]), axis=1)
        return df[mask].copy()