import pandas as pd
import os
from utils.constants import REQUIRED_COLUMNS

# Модуль для загрузки и объединения данных из файлов
class DataLoader:
    def __init__(self):
        self.dataframes = {}
        self.final_dataframe = None
        self.required_columns = REQUIRED_COLUMNS
    
    # Загрузка одного файла
    def load_file(self, file_path):
        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext in ['.xlsx', '.xls']:
                df = pd.read_excel(file_path)
            elif ext == '.csv':
                df = pd.read_csv(file_path, sep=';', encoding='cp1251')
            else:
                return None, f"Неподдерживаемый формат: {ext}"
            
            # Обработка DataFrame
            if len(df.columns) == len(self.required_columns):
                df.columns = self.required_columns
            else:
                # Обрезаем или дополняем столбцы
                if len(df.columns) > len(self.required_columns):
                    df = df.iloc[:, :len(self.required_columns)]
                df.columns = self.required_columns[:len(df.columns)]
                # Добавляем недостающие столбцы
                for i in range(len(df.columns), len(self.required_columns)):
                    df[self.required_columns[i]] = None
            
            # Удаляем первую строку
            df = df.iloc[1:].reset_index(drop=True)

            return df, "OK"
        except Exception as e:
            return None, str(e)
    
    # Загрузка нескольких файлов
    def load_files(self, file_paths, progress_callback=None):
        dfs = []
        total = len(file_paths)
        
        for i, file_path in enumerate(file_paths):
            if progress_callback:
                progress_callback(i + 1, total, os.path.basename(file_path))
            
            df, msg = self.load_file(file_path)
            if df is not None:
                dfs.append(df)
            else:
                print(f"Ошибка загрузки {file_path}: {msg}")
        
        if dfs:
            self.final_dataframe = pd.concat(dfs, ignore_index=True)
            return True, f"Загружено {len(dfs)} файлов. Всего строк: {len(self.final_dataframe)}"
        return False, "Не удалось загрузить ни одного файла"
    
    # Результат
    def get_dataframe(self):
        return self.final_dataframe