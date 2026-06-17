import pandas as pd
import numpy as np
from datetime import datetime

# Модуль для автоматической расстановки классов качества промывок
class ClassifierEngine:
    def __init__(self):
        self.concentrations = [0.2, 0.3, 0.4]
        self.suffixes = ['0.2', '0.3', '0.4']
        self.tests = ['1', '2']
    
    # Извлечение компонентов даты из Date_Catch и Date_Test
    def extract_date_components(self, df):
        df = df.copy()
        
        # Функция для парсинга даты
        def parse_date(date_str):
            if pd.isna(date_str) or date_str == 'нет данных':
                return None
            try:
                if isinstance(date_str, str):
                    return datetime.strptime(date_str, '%d.%m.%Y')
                return date_str
            except:
                return None
        
        # Извлекаем компоненты для Date_Catch
        if 'Date_Catch' in df.columns:
            catch_dates = df['Date_Catch'].apply(parse_date)
            df['Year_Catch'] = catch_dates.dt.year
            df['Month_Catch'] = catch_dates.dt.month
            df['Day_Catch'] = catch_dates.dt.day
        
        # Извлекаем компоненты для Date_Test
        if 'Date_Test' in df.columns:
            test_dates = df['Date_Test'].apply(parse_date)
            df['Year_Test'] = test_dates.dt.year
            df['Month_Test'] = test_dates.dt.month
            df['Day_Test'] = test_dates.dt.day
        
        return df
    
    # Добавление признака deadline (превышение срока)
    def add_deadline(self, df):
        df = df.copy()
        # deadline = 1 если Months_between_Tests > 1
        if 'Months_between_Tests' in df.columns:
            df['deadline'] = np.where(df['Months_between_Tests'] > 1, 1, 0)
        else:
            df['deadline'] = 0
        return df
    
    # Фильтрация промывок по месяцам лова
    def filter_by_months(self, df, min_month=8, max_month=10):
        if 'Month_Catch' not in df.columns:
            return df
        return df[(df['Month_Catch'] < max_month + 1) & (df['Month_Catch'] > min_month - 1)]
    
    # Оставляет только два последних теста для каждой промывки
    def get_last_two_tests(self, df):
        if 'ID_Batch_Part' not in df.columns or 'Test_Number' not in df.columns:
            return df
        
        # Для каждой промывки оставляем только последние 2 теста
        df['Test_Rank'] = df.groupby('ID_Batch_Part')['Test_Number'].rank(method='dense', ascending=False)
        df_filtered = df[df['Test_Rank'] <= 2].copy()
       # Удаляем временные столбцы
        df_filtered = df_filtered.drop(columns=['Test_Rank'])
        
        return df_filtered.reset_index(drop=True)
    
    # Фильтрация по нужным концентрациям
    def filter_concentrations(self, df):
        if 'Concentration_H2O2' not in df.columns:
            return df
        return df[df['Concentration_H2O2'].isin(self.concentrations)]
    
    # Создание таблицы результатов для классификации
    def create_result_table(self, df_conc):
        if df_conc.empty:
            return pd.DataFrame()
        
        results = []
        
        # Группируем по партии и промывке
        grouped = df_conc.groupby(['ID_Batch', 'ID_Batch_Part'])
        
        for (batch_id, batch_part), group in grouped:
            # Сортируем по номеру теста
            unique_tests = group['Test_Number'].unique()
            
            result = {
                'ID_Batch': batch_id,
                'ID_Batch_Part': batch_part,
                'Months_between_Tests': np.nan
            }
            
            # Первый тест (последний по времени)
            if len(unique_tests) > 0:
                result['Test_1'] = int(unique_tests[0])
                test1_data = group[group['Test_Number'] == unique_tests[0]]
                
                for conc in self.concentrations:
                    conc_data = test1_data[test1_data['Concentration_H2O2'] == conc]
                    
                    if not conc_data.empty:
                        h_minus = conc_data['H_minus'].iloc[0] if 'H_minus' in conc_data.columns else 0
                        h_plus = conc_data['H_plus'].iloc[0] if 'H_plus' in conc_data.columns else 0
                        
                        result[f'H-_{conc}_1'] = 1 if h_minus > 80 else 0
                        result[f'H+_{conc}_1'] = 1 if h_plus > 80 else 0
                    else:
                        result[f'H-_{conc}_1'] = 0
                        result[f'H+_{conc}_1'] = 0
            else:
                result['Test_1'] = np.nan
                for conc in self.concentrations:
                    result[f'H-_{conc}_1'] = 0
                    result[f'H+_{conc}_1'] = 0
            
            # Второй тест
            if len(unique_tests) > 1:
                result['Test_2'] = int(unique_tests[1])
                test2_data = group[group['Test_Number'] == unique_tests[1]]
                
                if 'Months_between_Tests' in test2_data.columns and not test2_data.empty:
                    result['Months_between_Tests'] = test2_data['Months_between_Tests'].iloc[0]
                
                for conc in self.concentrations:
                    conc_data = test2_data[test2_data['Concentration_H2O2'] == conc]
                    
                    if not conc_data.empty:
                        h_minus = conc_data['H_minus'].iloc[0] if 'H_minus' in conc_data.columns else 0
                        h_plus = conc_data['H_plus'].iloc[0] if 'H_plus' in conc_data.columns else 0
                        
                        result[f'H-_{conc}_2'] = 1 if h_minus > 80 else 0
                        result[f'H+_{conc}_2'] = 1 if h_plus > 80 else 0
                    else:
                        result[f'H-_{conc}_2'] = 0
                        result[f'H+_{conc}_2'] = 0
            else:
                result['Test_2'] = np.nan
                for conc in self.concentrations:
                    result[f'H-_{conc}_2'] = 0
                    result[f'H+_{conc}_2'] = 0
            
            results.append(result)
        
        result_table = pd.DataFrame(results)
        
        if result_table.empty:
            return result_table
        
        # Преобразуем в int
        for col in result_table.columns:
            if col.startswith(('H-', 'H+')):
                result_table[col] = result_table[col].fillna(0).astype(int)
        
        return result_table
    
    # Расчет сумм для каждого теста и концентрации
    def calculate_sums(self, result_table):
        if result_table.empty:
            return result_table
        
        df_sum = result_table.copy()
        
        for test in self.tests:
            for suffix in self.suffixes:
                col_minus = f'H-_{suffix}_{test}'
                col_plus = f'H+_{suffix}_{test}'
                col_sum = f'SUM_{suffix}_{test}'
                
                if col_minus in result_table.columns and col_plus in result_table.columns:
                    df_sum[col_sum] = result_table[col_minus] + result_table[col_plus]
        
        # Создаем общие суммы
        if all(f'SUM_{suffix}_1' in df_sum.columns for suffix in self.suffixes):
            df_sum['SUM_Test_1'] = df_sum['SUM_0.2_1'] + df_sum['SUM_0.3_1'] + df_sum['SUM_0.4_1']
            df_sum['SUM_Test_2'] = df_sum['SUM_0.2_2'] + df_sum['SUM_0.3_2'] + df_sum['SUM_0.4_2']
        else:
            df_sum['SUM_Test_1'] = 0
            df_sum['SUM_Test_2'] = 0
        
        return df_sum
    
    # Присвоение класса качества (4 уровня)
    def assign_class4(self, row):
        sum_test1 = row.get('SUM_Test_1', 0)
        sum_test2 = row.get('SUM_Test_2', 0)
        
        # Правило 1: сумма = 8 (оба теста по 4)
        if sum_test1 + sum_test2 == 8:
            return 22
        
        # Правило 2: один из тестов = 4, другой не 4
        if (sum_test1 == 4 and sum_test2 != 4) or (sum_test2 == 4 and sum_test1 != 4):
            return 21
        
        # Правило 3: есть хотя бы одна концентрация со значением 2
        test1_values = [row.get(f'SUM_{suffix}_1', 0) for suffix in self.suffixes]
        test2_values = [row.get(f'SUM_{suffix}_2', 0) for suffix in self.suffixes]
        
        if any(v == 2 for v in test1_values) or any(v == 2 for v in test2_values):
            return 12
        
        # Правило 4: все остальные случаи
        return 11
    
    # Добавление меток классов в исходный DataFrame
    def add_class_labels(self, df, df_sum):
        if df_sum.empty or 'ID_Batch_Part' not in df_sum.columns:
            return df
        
        # Берем только нужные колонки
        df_class = df_sum[['ID_Batch_Part', 'deadline', 'class4']].copy()
        
        # Добавляем deadline в df_class если его нет
        if 'deadline' not in df_class.columns:
            df_class['deadline'] = 0
        
        # Соединяем
        df = df.merge(df_class, on='ID_Batch_Part', how='left')
        
        # Заполняем пропуски
        df['class4'] = df['class4'].fillna(11).astype(int)
        df['deadline'] = df['deadline'].fillna(0).astype(int)
        df['class2'] = df['class4'].map({11: 0, 12: 0, 21: 1, 22: 1})
        
        return df
    
    # Добавление признака next_year (тест на следующий год)
    def add_next_year(self, df):
        df = df.copy()
        if 'Year_Test' in df.columns and 'Year_Catch' in df.columns:
            df['next_year'] = df['Year_Test'] - df['Year_Catch']
        else:
            df['next_year'] = 0
        return df
    
    # Добавление информации о последнем тесте
    def add_last_test_info(self, df):
        df = df.copy()
        if 'Days_since_Catch' in df.columns and 'ID_Batch_Part' in df.columns:
            df['Last_test_DsC'] = df.groupby('ID_Batch_Part')['Days_since_Catch'].transform('max')
            df['Last_test_MsC'] = (df['Last_test_DsC'] / 30 + 0.5)
            df['Last_test_MsC'] = df['Last_test_MsC'].fillna(0).astype(int)
        else:
            df['Last_test_DsC'] = 0
            df['Last_test_MsC'] = 0
        return df
    
    # Получение статистики по классам
    def get_classification_stats(self, df):
        if 'ID_Batch_Part' not in df.columns:
            return {
                'total_washes': 0,
                'total_rows': len(df),
                'class4_counts': {22: 0, 21: 0, 12: 0, 11: 0},
                'class2_counts': {1: 0, 0: 0},
                'class2_percent': {1: 0, 0: 0}
            }
        
        unique_washes = df[~df.duplicated('ID_Batch_Part', keep='first')]
        
        class4_counts = unique_washes['class4'].value_counts()
        class2_counts = unique_washes['class2'].value_counts()
        
        total_washes = len(unique_washes)
        
        stats = {
            'total_washes': total_washes,
            'total_rows': len(df),
            'class4_counts': {
                22: int(class4_counts.get(22, 0)),
                21: int(class4_counts.get(21, 0)),
                12: int(class4_counts.get(12, 0)),
                11: int(class4_counts.get(11, 0))
            },
            'class2_counts': {
                1: int(class2_counts.get(1, 0)),
                0: int(class2_counts.get(0, 0))
            },
            'class2_percent': {
                1: round(class2_counts.get(1, 0) / total_washes * 100, 1) if total_washes > 0 else 0,
                0: round(class2_counts.get(0, 0) / total_washes * 100, 1) if total_washes > 0 else 0
            }
        }
        
        return stats
    
    # Полный цикл автоматической классификации
    def run_classification(self, df, progress_callback=None):
        try:
            
            # Шаг 1: Извлечение компонентов даты
            if progress_callback:
                progress_callback(1, 7, "Извлечение компонентов даты...")
            df = self.extract_date_components(df)
            
            # Шаг 2: Фильтрация по месяцам (оставляем 8-10 месяцы)
            if progress_callback:
                progress_callback(2, 7, "Фильтрация по месяцам...")
            df = self.filter_by_months(df)
            
            # Шаг 3: Добавление признака next_year
            if progress_callback:
                progress_callback(3, 7, "Добавление next_year...")
            df = self.add_next_year(df)
            
            
            # Шаг 4: Оставляем два последних теста
            if progress_callback:
                progress_callback(5, 7, "Выбор последних тестов...")
            df_filtered = self.get_last_two_tests(df)
            
            # Шаг 5: Фильтрация по концентрациям
            if progress_callback:
                progress_callback(6, 7, "Фильтрация по концентрациям...")
            df_conc = self.filter_concentrations(df_filtered)
            
            if df_conc.empty:
                return df, None, "Нет данных для классификации"
            
            # Шаг 6: Создание таблицы результатов и расчет классов
            if progress_callback:
                progress_callback(7, 7, "Расчет классов...")
            
            result_table = self.create_result_table(df_conc)
            
            if result_table.empty:
                return df, None, "Нет данных для классификации"
            
            df_sum = self.calculate_sums(result_table)
            df_sum = self.add_deadline(df_sum)
            df_sum['class4'] = df_sum.apply(self.assign_class4, axis=1)
            
            # Добавляем классы в исходный DataFrame
            df_result = self.add_class_labels(df, df_sum)
            df_result = self.add_last_test_info(df_result)

            # Финальная очистка от временных столбцов
            # Оставляем только оригинальные колонки
            original_columns = [
                'ID_Batch', 'Volume_Batch', 'ID_Batch_Part', 'Fullness',
                'Date_Catch', 'Year_Catch', 'Month_Catch', 'Day_Catch', 'Week_of_month',
                'Days_since_Catch', 'Months_since_Catch', 'Date_Test',
                'Year_Test', 'Month_Test', 'Day_Test', 'Concentration_H2O2',
                'H_minus', 'H_plus', 'Test_Number',
                'Days_between_Tests', 'Months_between_Tests', 'next_year',
                'Last_test_DsC', 'Last_test_MsC', 'deadline', 'class4', 'class2'
            ]
            
            # Оставляем только нужные колонки
            existing_columns = [col for col in original_columns if col in df_result.columns]
            df_result = df_result[existing_columns]
            
            # Получаем статистику
            stats = self.get_classification_stats(df_result)
            
            return df_result, stats, "Классификация завершена успешно"
            
        except Exception as e:
            import traceback
            traceback.print_exc()
            return None, None, f"Ошибка при классификации: {str(e)}"