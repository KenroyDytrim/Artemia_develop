# Необходимые библиотеки
import flet as ft
import os
import sys

# Добавляем пути для импорта модулей
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from core import DataLoader, DataCleaner, FeatureEngineer, DataExpander, ClassifierEngine

def main(page: ft.Page):
    page.title = "Arsal App"
    page.window.icon = "arsal.ico"
    page.window.width = 1200
    page.window.height = 800
    page.theme_mode = ft.ThemeMode.LIGHT

    # ==================== ИНИЦИАЛИЗАЦИЯ ====================

    # Инициализация классов для обработки данных
    data_loader = DataLoader()
    data_cleaner = DataCleaner()
    feature_engineer = FeatureEngineer()
    data_expander = DataExpander()
    classifier_engine = ClassifierEngine()
    
    # Переменные состояния
    prepared_df = None
    selected_files = []
    output_path = ""
    classification_stats = None

    # Текущий режим работы
    current_mode = 1

     # ==================== ФУНКЦИИ ДЛЯ СМЕНЫ РЕЖИМОВ ====================
    
    # Показать интерфейс режима подготовки датасета
    def show_preparation_mode(e):
        nonlocal current_mode
        current_mode = 1
        
        # Обновляем активное состояние кнопок меню
        btn_mode1.style.bgcolor = ft.Colors.BLUE_700
        btn_mode1.style.color = ft.Colors.WHITE
        btn_mode2.style.bgcolor = ft.Colors.SURFACE_CONTAINER_HIGHEST
        btn_mode2.style.color = ft.Colors.ON_SURFACE
        btn_mode3.style.bgcolor = ft.Colors.SURFACE_CONTAINER_HIGHEST
        btn_mode3.style.color = ft.Colors.ON_SURFACE
        
        # Показываем/скрываем контейнеры
        preparation_container.visible = True
        train_container.visible = False
        classify_container.visible = False

        if stats_text.value:
            stats_container.visible = (submode_radio.value == "dataset")
        if error_report_text.value:
            error_report_container.visible = (submode_radio.value == "classify")
        
        page.update()
    
    # Показать интерфейс режима обучения моделей
    def show_train_mode(e):
        nonlocal current_mode
        current_mode = 2
        
        # Обновляем активное состояние кнопок меню
        btn_mode2.style.bgcolor = ft.Colors.BLUE_700
        btn_mode2.style.color = ft.Colors.WHITE
        btn_mode1.style.bgcolor = ft.Colors.SURFACE_CONTAINER_HIGHEST
        btn_mode1.style.color = ft.Colors.ON_SURFACE
        btn_mode3.style.bgcolor = ft.Colors.SURFACE_CONTAINER_HIGHEST
        btn_mode3.style.color = ft.Colors.ON_SURFACE
        
        # Показываем/скрываем контейнеры
        train_container.visible = True
        preparation_container.visible = False
        classify_container.visible = False
        
        page.update()
    
    # Показать интерфейс режима классификации промывок
    def show_classify_mode(e):
        nonlocal current_mode
        current_mode = 3
        
        # Обновляем активное состояние кнопок меню
        btn_mode3.style.bgcolor = ft.Colors.BLUE_700
        btn_mode3.style.color = ft.Colors.WHITE
        btn_mode1.style.bgcolor = ft.Colors.SURFACE_CONTAINER_HIGHEST
        btn_mode1.style.color = ft.Colors.ON_SURFACE
        btn_mode2.style.bgcolor = ft.Colors.SURFACE_CONTAINER_HIGHEST
        btn_mode2.style.color = ft.Colors.ON_SURFACE
        
        # Показываем/скрываем контейнеры
        classify_container.visible = True
        preparation_container.visible = False
        train_container.visible = False
        
        page.update()
    
   # ==================== ФУНКЦИИ ОБРАБОТКИ ====================
    
    # Обновление статуса
    def update_status(message, is_error=False):
        status_text.value = message
        status_text.color = ft.Colors.RED if is_error else ft.Colors.GREEN
        page.update()
    
    # Обновление прогресс-бара
    def update_progress(current, total, filename=""):
        progress_bar.value = current / total if total > 0 else 0
        progress_text.value = f"Обработка: {current}/{total} - {filename}"
        page.update()

    # Обновление прогресса для этапа разбиения
    def update_expand_progress(current, total):
        progress_bar.value = current / total if total > 0 else 0
        progress_text.value = f"Разбиение данных: {current}/{total} строк"
        page.update()

    # Обновление прогресса для этапа классификации"
    def update_classification_progress(step, total, message):
        progress_bar.value = step / total if total > 0 else 0
        progress_text.value = message
        page.update()
    

# ==================== ВЗАИМОДЕЙСТВИЕ ====================

    # Сохранение готового датасета
    def save_dataset(e):
        nonlocal output_path, prepared_df
        
        if prepared_df is None:
            update_status("Нет данных для сохранения. Сначала выполните подготовку датасета.", True)
            return
        
        if not output_path:
            update_status("Выберите папку для сохранения", True)
            return
        
        output_file = os.path.join(output_path, "Dataset_06_24_Classes.xlsx")
        
        try:
            prepared_df.to_excel(output_file, index=False)
            update_status(f"Датасет сохранен: {output_file}")
        except Exception as ex:
            update_status(f"Ошибка сохранения: {str(ex)}", True)

    # Инициализируем сервисы диалогов
    file_picker = ft.FilePicker()
    directory_picker = ft.FilePicker()
    
    # Асинхронный вызов диалога выбора файлов
    async def pick_files_click(e):
        nonlocal selected_files
        # Запускаем системное окно выбора файлов
        files = await file_picker.pick_files(allow_multiple=True)
        
        if files:
            selected_files = [f.path for f in files]
            files_list.controls = [ft.Text(f, size=12) for f in selected_files]
            files_container.content = ft.Column(files_list.controls, spacing=5, scroll=ft.ScrollMode.AUTO)
            files_container.visible = True
            update_status(f"Выбрано файлов: {len(selected_files)}")
        else:
            update_status("Файлы не выбраны", True)
        page.update()
    
    # Асинхронный вызов диалога выбора папки для сохранения
    async def pick_output_click(e):
        nonlocal output_path
        # Запускаем системное окно выбора папки
        path = await directory_picker.get_directory_path()
        
        if path:
            output_path = path
            output_text.value = output_path
            update_status(f"Папка сохранения: {output_path}")   
        page.update()
    
    # Загрузка и обработка данных
    def prepare_dataset(e):
        nonlocal prepared_df, classification_stats
        
        if not selected_files:
            update_status("Сначала выберите файлы для загрузки", True)
            return
        
        update_status("Начало подготовки датасета...")
        
        # Шаг 1: Загрузка файлов
        update_status("Шаг 1/5: Загрузка файлов...")
        success, msg = data_loader.load_files(selected_files, update_progress)
        if not success:
            update_status(msg, True)
            return
        
        # Шаг 2: Очистка данных
        update_status("Шаг 2/5: Очистка данных...")
        cleaned_df, msg = data_cleaner.clean_dataframe(data_loader.get_dataframe(), update_progress)
        if cleaned_df is None:
            update_status(msg, True)
            return
        
        # Шаг 3: Добавление временных признаков и фильтрация
        update_status("Шаг 3/5: Добавление временных признаков...")
        cleaned_df = feature_engineer.add_time_features(cleaned_df)
        cleaned_df = data_cleaner.filter_valid_records(cleaned_df)
        
        # Шаг 4: Разбиение на строки по тестам концентраций
        update_status("Шаг 4/5: Разбиение на строки по тестам...")
        expanded_df, msg = data_expander.expand_dataset(cleaned_df, update_expand_progress)

        expanded_df['Week_of_month'] = expanded_df['Week_of_month'].fillna(0).astype(int)
        expanded_df['Days_since_Catch'] = expanded_df['Days_since_Catch'].fillna(0).astype(int)
        expanded_df['Months_since_Catch'] = expanded_df['Months_since_Catch'].fillna(0).astype(int)
        expanded_df['Days_between_Tests'] = expanded_df['Days_between_Tests'].fillna(0).astype(int)
        expanded_df['Months_between_Tests'] = expanded_df['Months_between_Tests'].fillna(0).astype(int)
        
        if expanded_df is None:
            update_status(msg, True)
            return
        
        # Шаг 5: Автоматическая расстановка классов
        update_status("Шаг 5/5: Автоматическая расстановка классов...")
        prepared_df, stats, msg = classifier_engine.run_classification(
            expanded_df, 
            update_classification_progress
        )
        
        if prepared_df is None:
            update_status(msg, True)
            return
        
        classification_stats = stats
        update_status(f"Подготовка датасета завершена! Получено {len(prepared_df)} строк")
        show_preview()
        show_stats()
        save_btn.disabled = False
        progress_bar.value = 0
        progress_text.value = ""
        
        page.update()
    
    # Показ предпросмотра готового датасета
    def show_preview():
        if prepared_df is None:
            return
        
        # Получаем информацию о столбцах
        column_info = ""
        if len(prepared_df.columns) > 0:
            cols = list(prepared_df.columns)
            column_info = f"{', '.join(cols[:10])}"
            if len(cols) > 10:
                column_info += f"... и еще {len(cols) - 10} столбцов"
        
        preview_text.value = f"""
            СТАТИСТИКА ПОДГОТОВЛЕННОГО ДАТАСЕТА:
            ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                • Количество строк: {len(prepared_df):,}
                • Количество столбцов: {len(prepared_df.columns)}
                • Уникальных партий: {prepared_df['ID_Batch'].nunique() if 'ID_Batch' in prepared_df.columns else 'N/A'}
                • Уникальных промывок: {prepared_df['ID_Batch_Part'].nunique() if 'ID_Batch_Part' in prepared_df.columns else 'N/A'}
                • Уникальных концентраций: {prepared_df['Concentration_H2O2'].nunique() if 'Concentration_H2O2' in prepared_df.columns else 'N/A'}
            """
        preview_container.visible = True
        page.update()

    # Показ статистики по классам
    def show_stats():
        if classification_stats is None:
            return
        
        stats_text.value = f"""
            РАСПРЕДЕЛЕНИЕ ПО КЛАССАМ (4 класса):
            ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                • Класс 22 (100% высокое): {classification_stats['class4_counts'][22]} промывок
                • Класс 21 (высокая вероятность): {classification_stats['class4_counts'][21]} промывок
                • Класс 12 (потенциально высокое): {classification_stats['class4_counts'][12]} промывок
                • Класс 11 (потенциально низкое): {classification_stats['class4_counts'][11]} промывок

            РАСПРЕДЕЛЕНИЕ ПО КЛАССАМ (2 класса):
            ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                • Класс 1 (высокое качество): {classification_stats['class2_counts'][1]} промывок ({classification_stats['class2_percent'][1]}%)
                • Класс 0 (низкое качество): {classification_stats['class2_counts'][0]} промывок ({classification_stats['class2_percent'][0]}%)

            ОБЩАЯ СТАТИСТИКА:
            ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
                • Всего промывок: {classification_stats['total_washes']}
                • Всего строк в датасете: {classification_stats['total_rows']}
            """
        stats_container.visible = True
        page.update()
    
# ==================== ИНТЕРФЕЙС ====================
    
    # Кнопки для выхода
    async def exit_app(e):
        await page.window.close()
    
    # Верхнее меню
    page.appbar = ft.AppBar(
        leading_width=40,
        title=ft.Text("Arsal App", size=20, weight=ft.FontWeight.BOLD),
        center_title=False,
        bgcolor=ft.Colors.SURFACE_CONTAINER_HIGHEST,
        actions=[
            ft.IconButton(icon=ft.Icons.HELP, tooltip="Справка"),
            ft.IconButton(
                icon=ft.Icons.LOGOUT, 
                tooltip="Выход",
                on_click=exit_app
            ),
        ],
    )
    
    # ==================== ПАНЕЛЬ НАВИГАЦИИ (КНОПКИ РЕЖИМОВ) ====================
    
    btn_mode1 = ft.Button(
        "Подготовка датасета",
        icon=ft.Icons.DATASET,
        on_click=show_preparation_mode,
        style=ft.ButtonStyle(
            bgcolor=ft.Colors.BLUE_700,
            color=ft.Colors.WHITE,
        )
    )
    
    btn_mode2 = ft.Button(
        "Обучение моделей",
        icon=ft.Icons.MODEL_TRAINING,
        on_click=show_train_mode,
        style=ft.ButtonStyle(
            bgcolor=ft.Colors.SURFACE_CONTAINER_HIGHEST,
            color=ft.Colors.ON_SURFACE,
        )
    )
    
    btn_mode3 = ft.Button(
        "Классификация промывок",
        icon=ft.Icons.ANALYTICS,
        on_click=show_classify_mode,
        style=ft.ButtonStyle(
            bgcolor=ft.Colors.SURFACE_CONTAINER_HIGHEST,
            color=ft.Colors.ON_SURFACE,
        )
    )
    
    # ==================== РЕЖИМ 1: ПОДГОТОВКА ДАТАСЕТА ====================
    
    # Заголовок
    title = ft.Text(
        "Система подготовки датасета",
        size=24,
        weight=ft.FontWeight.BOLD,
        text_align=ft.TextAlign.CENTER
    )
    
    subtitle = ft.Text(
        "Загрузка и предобработка данных",
        size=14,
        color=ft.Colors.GREY_600,
        text_align=ft.TextAlign.CENTER
    )

    def on_submode_change(e):
        if stats_text.value:
            stats_container.visible = (submode_radio.value == "dataset")
        if error_report_text.value:
            error_report_container.visible = (submode_radio.value == "classify")
        page.update()

    submode_radio = ft.RadioGroup(
        content=ft.Row(
            [
                ft.Radio(value="dataset", label="Подготовка датасета"),
                ft.Radio(value="classify", label="Режим классификации"),
            ],
            alignment=ft.MainAxisAlignment.CENTER,
            spacing=30
        ),
        value="dataset", # По умолчанию выбран первый
        on_change=on_submode_change
    )
    
    # Кнопки
    select_files_btn = ft.Button(
        "Выбрать файлы (Excel/CSV)",
        icon=ft.Icons.UPLOAD_FILE,
        on_click=pick_files_click,
    )
    
    select_output_btn = ft.Button(
        "Выбрать папку для сохранения",
        icon=ft.Icons.FOLDER_OPEN,
        on_click=pick_output_click,
    )
    
    process_btn = ft.Button(
        "Загрузить и обработать",
        icon=ft.Icons.PLAY_ARROW,
        color=ft.Colors.WHITE,
        bgcolor=ft.Colors.BLUE_700,
        on_click=prepare_dataset,
    )
    
    save_btn = ft.Button(
        "Сохранить датасет",
        icon=ft.Icons.SAVE,
        color=ft.Colors.WHITE,
        bgcolor=ft.Colors.GREEN_700,
        on_click=save_dataset,
    )
    
    # Статус
    status_text = ft.Text("Ожидание действий...", size=12, color=ft.Colors.GREY_600)
    
    # Прогресс
    progress_bar = ft.ProgressBar(width=400, value=0)
    progress_text = ft.Text("", size=11)
    
    # Список файлов
    files_list = ft.Column(spacing=5)
    files_container = ft.Container(
        content=ft.Column([ft.Text("Выбранные файлы:", weight=ft.FontWeight.BOLD), files_list]),
        visible=False,
        padding=10,
        border=ft.Border.all(1, ft.Colors.GREY_400),
        border_radius=10
    )
    
    # Папка сохранения
    output_text = ft.Text("", size=12)
    output_container = ft.Container(
        content=ft.Column([ft.Text("Папка сохранения:", weight=ft.FontWeight.BOLD), output_text]),
        visible=False,
        padding=10,
        border=ft.Border.all(1, ft.Colors.GREY_400),
        border_radius=10
    )
    
    # Предпросмотр
    preview_text = ft.Text("", size=11, selectable=True)
    preview_container = ft.Container(
    content=ft.Column(
        [preview_text],
        scroll=ft.ScrollMode.AUTO # Перенесли параметр скролла сюда
    ),
    visible=False,
    padding=10,
    border=ft.Border.all(1, ft.Colors.GREY_400),
    border_radius=10,
    height=400
    )

    # Статистика классификации
    stats_text = ft.Text("", size=11, selectable=True)
    stats_container = ft.Container(
        content=ft.Column([ft.Text("", weight=ft.FontWeight.BOLD), stats_text]),
        visible=False,
        padding=10,
        border=ft.Border.all(1, ft.Colors.GREY_400),
        border_radius=10,
        margin=ft.Margin.only(top=10)
    )

    # Контейнер для отчета ошибок
    error_report_text = ft.Text("", size=11, selectable=True)
    error_report_container = ft.Container(
        content=ft.Column([ft.Text("Отчет ошибок по промывкам:", weight=ft.FontWeight.BOLD), error_report_text]),
        visible=False,
        padding=10,
        border=ft.Border.all(1, ft.Colors.GREY_400),
        border_radius=10,
        margin=ft.Margin.only(top=10)
    )
    
    # Контейнер для режима подготовки
    preparation_container = ft.Container(
        content=ft.Column(
            [
                title,
                subtitle,
                ft.Divider(height=20),

                ft.Container(content=submode_radio, alignment=ft.Alignment(0, 0)),
                ft.Divider(height=10),
                
                ft.Row(
                    [select_files_btn, select_output_btn],
                    alignment=ft.MainAxisAlignment.CENTER,
                    spacing=20
                ),
                ft.Row(
                    [process_btn, save_btn],
                    alignment=ft.MainAxisAlignment.CENTER,
                    spacing=20
                ),
                
                files_container,
                output_container,
                
                ft.Row([status_text], alignment=ft.MainAxisAlignment.CENTER),
                ft.Row([progress_bar, progress_text], alignment=ft.MainAxisAlignment.CENTER, spacing=10),
                
                ft.Divider(height=10),
                
                ft.Container(content=preview_container, expand=True),
            ],
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            expand=True,
            scroll=ft.ScrollMode.AUTO
        ),
        visible=True,
        expand=True
    )
    
    # ==================== РЕЖИМ 2: ОБУЧЕНИЕ МОДЕЛЕЙ ====================
    
    train_status = ft.Text("Ожидание загрузки данных...", size=12, color=ft.Colors.GREY_600)
    
    train_load_btn = ft.Button(
        "Загрузить подготовленный датасет",
        icon=ft.Icons.UPLOAD_FILE
        #on_click=load_training_data,
    )
    
    train_start_btn = ft.Button(
        "Начать обучение",
        icon=ft.Icons.PLAY_ARROW,
        color=ft.Colors.WHITE,
        bgcolor=ft.Colors.PURPLE_700
        #on_click=start_training,
    )
    
    train_container = ft.Container(
        content=ft.Column(
            [
                ft.Text(
                    "Обучение моделей классификации",
                    size=24,
                    weight=ft.FontWeight.BOLD,
                    text_align=ft.TextAlign.CENTER
                ),
                ft.Text(
                    "Выберите подготовленный датасет для обучения моделей",
                    size=14,
                    color=ft.Colors.GREY_600,
                    text_align=ft.TextAlign.CENTER
                ),
                ft.Divider(height=30),
                
                ft.Row(
                    [train_load_btn, train_start_btn],
                    alignment=ft.MainAxisAlignment.CENTER,
                    spacing=20
                ),
                
                ft.Divider(height=20),
                ft.Row([train_status], alignment=ft.MainAxisAlignment.CENTER),
                
                ft.Container(
                    content=ft.Column([
                        ft.Text("Доступные модели:", weight=ft.FontWeight.BOLD, size=16),
                        ft.Text("• Random Forest Classifier"),
                        ft.Text("• XGBoost Classifier"),
                        ft.Text("• Logistic Regression"),
                        ft.Divider(height=10),
                        ft.Text("Настройки обучения:", weight=ft.FontWeight.BOLD, size=16),
                        ft.Text("• Автоматическая оптимизация гиперпараметров"),
                        ft.Text("• Кросс-валидация (5-fold)"),
                        ft.Text("• Сохранение лучшей модели"),
                    ]),
                    padding=20,
                    border=ft.Border.all(1, ft.Colors.GREY_400),
                    border_radius=10,
                    margin=ft.Margin.all(20)
                )
            ],
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            expand=True
        ),
        visible=False,
        expand=True
    )
    
    # ==================== РЕЖИМ 3: КЛАССИФИКАЦИЯ ПРОМЫВОК ====================
    
    classify_status = ft.Text("Ожидание загрузки модели...", size=12, color=ft.Colors.GREY_600)
    
    classify_load_model_btn = ft.Button(
        "Загрузить модель",
        icon=ft.Icons.MODEL_TRAINING
        #on_click=load_model_file,
    )
    
    classify_load_data_btn = ft.Button(
        "Загрузить данные промывок",
        icon=ft.Icons.UPLOAD_FILE
        #on_click=load_wash_data,
    )
    
    classify_run_btn = ft.Button(
        "Выполнить классификацию",
        icon=ft.Icons.ANALYTICS,
        color=ft.Colors.WHITE,
        bgcolor=ft.Colors.ORANGE_700
        #on_click=run_classification,
    )
    
    classify_container = ft.Container(
        content=ft.Column(
            [
                ft.Text(
                    "Классификация качества промывок",
                    size=24,
                    weight=ft.FontWeight.BOLD,
                    text_align=ft.TextAlign.CENTER
                ),
                ft.Text(
                    "Загрузите обученную модель и данные для классификации",
                    size=14,
                    color=ft.Colors.GREY_600,
                    text_align=ft.TextAlign.CENTER
                ),
                ft.Divider(height=30),
                
                ft.Row(
                    [classify_load_model_btn, classify_load_data_btn, classify_run_btn],
                    alignment=ft.MainAxisAlignment.CENTER,
                    spacing=20,
                    wrap=True
                ),
                
                ft.Divider(height=20),
                ft.Row([classify_status], alignment=ft.MainAxisAlignment.CENTER),
                
                ft.Container(
                    content=ft.Column([
                        ft.Text("Результаты классификации:", weight=ft.FontWeight.BOLD, size=16),
                        ft.Container(
                            content=ft.Text("Здесь будет отображен результат классификации...", italic=True),
                            padding=20,
                            border=ft.Border.all(1, ft.Colors.GREY_400),
                            border_radius=10,
                            bgcolor=ft.Colors.SURFACE_CONTAINER_LOWEST
                        ),
                        ft.Divider(height=15),
                        ft.Text("Интерпретация классов:", weight=ft.FontWeight.BOLD, size=16),
                        ft.Text("• Класс 11 - Потенциально низкое качество"),
                        ft.Text("• Класс 12 - Потенциально высокое качество"),
                        ft.Text("• Класс 21 - Высокая вероятность высокого качества"),
                        ft.Text("• Класс 22 - 100% высокое качество"),
                    ]),
                    padding=20,
                    border=ft.Border.all(1, ft.Colors.GREY_400),
                    border_radius=10,
                    margin=ft.Margin.all(20)
                )
            ],
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            expand=True,
            scroll=ft.ScrollMode.AUTO
        ),
        visible=False,
        expand=True
    )
    
    # Добавляем все элементы на страницу
    page.add(
        ft.Row(
            [btn_mode1, btn_mode2, btn_mode3],
            alignment=ft.MainAxisAlignment.CENTER,
            spacing=15
        ),
        ft.Divider(height=10),
        preparation_container,
        train_container,
        classify_container,
    )
    
    # Инициализация - показываем режим подготовки
    show_preparation_mode(None)

# ==================== ЗАПУСК ПРИЛОЖЕНИЯ ====================

if __name__ == "__main__":
    ft.run(main, assets_dir="assets")