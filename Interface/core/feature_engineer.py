import pandas as pd
import numpy as np
from utils.constants import CONCENTRATION_PAIRS, CONCENTRATIONS

# Модуль для создания признаков для машинного обучения
class FeatureEngineer:    
    def __init__(self):
        self.concentrations = CONCENTRATIONS
        self.concentration_pairs = CONCENTRATION_PAIRS
    
    # Добавление временных признаков
    def add_time_features(self, df):
        if df is None:
            return df
        
        df = df.copy()
        
        # Конвертация дат в datetime
        df['Дата теста_dt'] = pd.to_datetime(df['Дата теста'], format='%d.%m.%Y', errors='coerce')
        df['Дата сбора_dt'] = pd.to_datetime(df['Дата сбора'], format='%d.%m.%Y', errors='coerce')
        
        # Дни с момента сбора
        df['Days_since_Catch'] = (df['Дата теста_dt'] - df['Дата сбора_dt']).dt.days
        
        max_days = df['Days_since_Catch'].max()
        conditions = []
        choices = []
        # Создаем диапазоны по 30 дней
        for i in range(0, int(max_days) + 30, 30):
            conditions.append((df['Days_since_Catch'] >= i) & (df['Days_since_Catch'] < i + 30))
            choices.append(i // 30 + 1)
        
        df['Test_Number'] = np.select(conditions, choices, default=0)
        
        # Разница между тестами
        df['Days_between_Tests'] = df.groupby('Номер промывки')['Days_since_Catch'].diff().fillna(0).astype('Int64')
        
        # Месяцы с момента лова
        df['Months_since_Catch'] = np.floor(df['Days_since_Catch'] / 30 + 0.5).astype('Int64')
        
        # Удаляем временные столбцы
        df = df.drop(['Дата теста_dt', 'Дата сбора_dt'], axis=1)
        
        return df
    
    # Фильтрация H-столбцов по номерам тестов
    def filter_h_columns(self, df, concent_1=None, concent_2=None):
        if concent_1 is None:
            concent_1 = ['0.6', '0.8']
        if concent_2 is None:
            concent_2 = ['0.2', '0.3', '0.4']
        
        df = df.copy()
        
        # Переименование столбцов
        new_columns = []
        for val in self.concentrations:
            new_columns.append(f"{val}-")
            new_columns.append(f"{val}+")
        
        # Находим индекс начала тестовых столбцов
        test_cols = [f"{c}-" for c in self.concentrations] + [f"{c}+" for c in self.concentrations]
        for col in test_cols:
            if col in df.columns:
                start_idx = df.columns.get_loc(col)
                break
        else:
            return df
        
        all_columns = list(df.columns)
        all_columns[start_idx:start_idx + len(new_columns)] = new_columns
        df.columns = all_columns
        
        return df
    
    # Расчет дельт между H- и H+
    def calculate_deltas(self, df):
        if df is None:
            return None
        
        df = df.copy()
        deltas_by_concentration = {pair[0].replace('-', ''): [] for pair in self.concentration_pairs}
        
        for idx, row in df.iterrows():
            for col_minus, col_plus in self.concentration_pairs:
                concentration = col_minus.replace('-', '')
                val_minus = row.get(col_minus, np.nan)
                val_plus = row.get(col_plus, np.nan)
                
                if pd.notna(val_minus) and pd.notna(val_plus):
                    delta = abs(val_plus - val_minus)
                    deltas_by_concentration[concentration].append(delta)
        
        results = []
        for concentration, deltas in deltas_by_concentration.items():
            if deltas:
                results.append({
                    'Концентрация': concentration,
                    'Средняя дельта': np.mean(deltas),
                    'Медиана дельты': np.median(deltas),
                    'Стандартное отклонение': np.std(deltas),
                    'Количество': len(deltas),
                    'Минимум': np.min(deltas),
                    'Максимум': np.max(deltas)
                })
        
        return pd.DataFrame(results)
    
    # Подготовка датасета для ML
    def prepare_ml_dataset(self, df):
        return None