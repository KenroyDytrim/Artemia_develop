import pandas as pd
import numpy as np
from datetime import datetime
from utils.constants import CONCENTRATIONS
import os

# Модуль для разбиения датасета на отдельные строки для каждого теста
class DataExpander:
    def __init__(self):
        self.columns_H = CONCENTRATIONS * 2  # Удваиваем для H- и H+

        # Словарь для сопоставления строковых названий с числовыми концентрациями
        self.conc_map = {
            '0,0': 0.0, '0.0': 0.0,
            '0,05': 0.05, '0.05': 0.05,
            '0,1': 0.1, '0.1': 0.1,
            '0,15': 0.15, '0.15': 0.15,
            '0,2': 0.2, '0.2': 0.2,
            '0,25': 0.25, '0.25': 0.25,
            '0,3': 0.3, '0.3': 0.3,
            '0,4': 0.4, '0.4': 0.4,
            '0,45': 0.45, '0.45': 0.45,
            '0,6': 0.6, '0.6': 0.6,
            '0,75': 0.75, '0.75': 0.75,
            '0,8': 0.8, '0.8': 0.8,
            '1,0': 1.0, '1.0': 1.0,
            '1,2': 1.2, '1.2': 1.2,
            '1,5': 1.5, '1.5': 1.5,
            '2,0': 2.0, '2.0': 2.0,
            '4,0': 4.0, '4.0': 4.0,
            '6,0': 6.0, '6.0': 6.0,
        }

    # Извлекает числовое значение концентрации из имени столбца
    def extract_concentration(self, col_name):
        # Убираем суффикс - или +
        base_name = col_name.rstrip('-+')
        # Заменяем запятую на точку
        base_name = base_name.replace(',', '.')
        
        if base_name in self.conc_map:
            return self.conc_map[base_name]
        
        try:
            return float(base_name)
        except:
            return None
    
    # Подсчет недели месяца по заданной дате
    def week_of_month(self, date):
        first_day_of_month = date.replace(day=1)
        first_weekday = first_day_of_month.weekday()
        week_number = (date.day + first_weekday) // 7 + 1
        return week_number
    
    def process_dates_vectorized(self, date_catch_series, date_test_series):
        result = {
            'Year_Catch': [], 'Month_Catch': [], 'Day_Catch': [], 'Week_of_month': [],
            'Days_since_Catch': [], "Months_since_Catch": [],
            'Year_Test': [], 'Month_Test': [], 'Day_Test': [],
        }
        
        for i in range(len(date_catch_series)):
            date_catch = date_catch_series.iloc[i]
            date_test = date_test_series.iloc[i]
            
            # Инициализируем значения по умолчанию
            defaults = {
                'Year_Catch': 0, 'Month_Catch': 0, 'Day_Catch': 0, 'Week_of_month': 0,
                'Days_since_Catch': 0, 'Months_since_Catch': 0,
                'Year_Test': 0, 'Month_Test': 0, 'Day_Test': 0,
            }
            
            if date_catch != 'нет данных' and pd.notna(date_catch):
                try:
                    if isinstance(date_catch, str):
                        dt_catch = datetime.strptime(date_catch, '%d.%m.%Y')
                    else:
                        dt_catch = date_catch
                    
                    if isinstance(date_test, str):
                        dt_test = datetime.strptime(date_test, '%d.%m.%Y')
                    else:
                        dt_test = date_test
                    
                    # Вычисляем дни с момента лова
                    days_since = (dt_test - dt_catch).days
                    months_since = int(days_since / 30 + 0.5)
                    
                    result['Year_Catch'].append(dt_catch.year)
                    result['Month_Catch'].append(dt_catch.month)
                    result['Day_Catch'].append(dt_catch.day)
                    result['Week_of_month'].append(self.week_of_month(dt_catch))
                    result['Days_since_Catch'].append(days_since)
                    result['Months_since_Catch'].append(months_since)
                    result['Year_Test'].append(dt_test.year)
                    result['Month_Test'].append(dt_test.month)
                    result['Day_Test'].append(dt_test.day)
                except Exception as e:
                    # В случае ошибки - значения по умолчанию
                    for key in defaults:
                        result[key].append(defaults[key])
            else:
                # Нет данных - значения по умолчанию
                for key in defaults:
                    result[key].append(defaults[key])
        
        return result
        
    # Вычисление разницы между тестами внутри промывки
    def calculate_test_diffs(self, df):
        df = df.copy()
        
        # Сортируем по номеру промывки и дням с момента сбора
        if 'Номер промывки' in df.columns:
            df = df.sort_values(['Номер промывки', 'Days_since_Catch'])
            
            # Вычисляем разницу в днях между тестами внутри промывки
            df['Days_between_Tests'] = df.groupby('Номер промывки')['Days_since_Catch'].diff()
            # Заполняем NaN для первого теста
            df['Days_between_Tests'] = df['Days_between_Tests'].fillna(0).astype('Int64')
            
            # Вычисляем количество месяцев между тестами
            df['Months_between_Tests'] = (df['Days_between_Tests'] / 30 + 0.5).astype(int)
        else:
            df['Days_between_Tests'] = 0
            df['Months_between_Tests'] = 0
        
        return df
    
    # Разбиение датасета на отдельные строки для каждого теста концентрации
    def expand_dataset(self, df, progress_callback=None):
        if df is None:
            return None, "Нет данных для разбиения"
        
        try:
            merged_df = df.copy()
            
            # Вычисляем Days_between_Tests
            if 'Номер промывки' in merged_df.columns and 'Days_since_Catch' in merged_df.columns:
                merged_df['Days_between_Tests'] = merged_df.groupby('Номер промывки')['Days_since_Catch'].diff().fillna(0).astype('Int64')
                merged_df['Months_between_Tests'] = (merged_df['Days_between_Tests'] / 30 + 0.5).astype(int)
            
            # Находим все тестовые столбцы (H- и H+)
            test_cols = []
            for col in merged_df.columns:
                if col.endswith('-') or col.endswith('+'):
                    if col.rstrip('-+').replace(',', '.') not in ['0,0', '0.0'] or len(col) <= 4:
                        test_cols.append(col)
            
            if not test_cols:
                return None, "Не найдены тестовые столбцы"
            
            # Сортируем тестовые столбцы по концентрации
            def get_conc_value(col):
                base = col.rstrip('-+').replace(',', '.')
                try:
                    return float(base)
                except:
                    return 999
            
            test_cols = sorted(test_cols, key=get_conc_value)
            
            # Создаем список для хранения всех строк
            all_data = []
            total_rows = len(merged_df)
            
            for i in range(len(merged_df)):
                # Базовые данные
                row_data = {
                    "ID_Batch": merged_df['Партия'].iloc[i],
                    "Date_Catch": merged_df['Дата сбора'].iloc[i],
                    "Volume_Batch": merged_df['Количество мешков'].iloc[i],
                    "ID_Batch_Part": merged_df['Номер промывки'].iloc[i],
                    "Fullness": merged_df['Полнота %'].iloc[i],
                    "Date_Test": merged_df['Дата теста'].iloc[i],
                    "Test_Number": merged_df['Test_Number'].iloc[i],
                    "Days_since_Catch": merged_df['Days_since_Catch'].iloc[i] if 'Days_since_Catch' in merged_df.columns else 0,
                    "Months_since_Catch": merged_df['Months_since_Catch'].iloc[i] if 'Months_since_Catch' in merged_df.columns else 0,
                    "Days_between_Tests": merged_df['Days_between_Tests'].iloc[i] if 'Days_between_Tests' in merged_df.columns else 0,
                    "Months_between_Tests": merged_df['Months_between_Tests'].iloc[i] if 'Months_between_Tests' in merged_df.columns else 0,
                    "Year_Catch": merged_df['Year_Catch'].iloc[i] if 'Year_Catch' in merged_df.columns else 0,
                    "Month_Catch": merged_df['Month_Catch'].iloc[i] if 'Month_Catch' in merged_df.columns else 0,
                    "Day_Catch": merged_df['Day_Catch'].iloc[i] if 'Day_Catch' in merged_df.columns else 0,
                    "Week_of_month": merged_df['Week_of_month'].iloc[i] if 'Week_of_month' in merged_df.columns else 0,
                    "Year_Test": merged_df['Year_Test'].iloc[i] if 'Year_Test' in merged_df.columns else 0,
                    "Month_Test": merged_df['Month_Test'].iloc[i] if 'Month_Test' in merged_df.columns else 0,
                    "Day_Test": merged_df['Day_Test'].iloc[i] if 'Day_Test' in merged_df.columns else 0,
                }
                
                # Обрабатываем H- и H+ пары
                # Ищем пары: для каждого H- ищем соответствующий H+
                h_minus_cols = [col for col in test_cols if col.endswith('-')]
                
                for minus_col in h_minus_cols:
                    # Получаем имя H+ столбца (меняем - на +)
                    plus_col = minus_col[:-1] + '+'
                    
                    if plus_col in merged_df.columns:
                        h_minus_val = merged_df[minus_col].iloc[i]
                        h_plus_val = merged_df[plus_col].iloc[i]
                        
                        if pd.notna(h_minus_val) or pd.notna(h_plus_val):
                            concentration = self.extract_concentration(minus_col)
                            
                            if concentration is not None:
                                new_row = row_data.copy()
                                new_row.update({
                                    "Concentration_H2O2": concentration,
                                    "H_minus": h_minus_val if pd.notna(h_minus_val) else 0,
                                    "H_plus": h_plus_val if pd.notna(h_plus_val) else 0
                                })
                                all_data.append(new_row)
                
                if progress_callback and (i + 1) % 100 == 0:
                    progress_callback(i + 1, total_rows)
            
            if progress_callback:
                progress_callback(total_rows, total_rows)
            
            if not all_data:
                return None, "Нет данных для разбиения"
            
            expanded_df = pd.DataFrame(all_data)
            
            # Оставляем только нужные колонки
            columns_to_keep = [
                "ID_Batch", "Volume_Batch", "ID_Batch_Part", "Fullness",
                "Date_Catch", "Year_Catch", "Month_Catch", "Day_Catch", "Week_of_month",
                "Days_since_Catch", "Months_since_Catch", "Date_Test",
                "Year_Test", "Month_Test", "Day_Test", "Concentration_H2O2",
                "H_minus", "H_plus", "Test_Number",
                "Days_between_Tests", "Months_between_Tests"
            ]
            
            existing_columns = [col for col in columns_to_keep if col in expanded_df.columns]
            expanded_df = expanded_df[existing_columns]
            
            # Замена 'нет данных' на NaN
            expanded_df = expanded_df.replace('нет данных', np.nan)
            
            return expanded_df, f"Разбиение завершено! Получено {len(expanded_df)} строк"
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return None, f"Ошибка при разбиении: {str(e)}"