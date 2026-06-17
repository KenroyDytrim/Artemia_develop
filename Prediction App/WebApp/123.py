async def show_model_predict(self, e=None):
    self.from_train = False
    self.from_predict = True

    access_token = self.page.session.get("user_access_token")

    if not access_token:
        self.show_login_required()
        return

    user_info = await get_user_info(access_token)

    self.content.controls = [
        ft.Card(
            content=ft.Container(
                # bgcolor=ft.colors.GREY_200,
                border_radius=10,
                content=ft.Column([
                    ft.Text(f"Сделать прогноз",
                            size=26, weight=ft.FontWeight.BOLD),
                    self.show_predict_model_params(),
                    self.show_predict_data_params(),
                    self.show_predictors()
                ], spacing=20, alignment=ft.MainAxisAlignment.CENTER),
                padding=20
            )
        ),
        ft.Row([
                   self.show_pred_res_model_button(),
                   self.show_pred_model_button(),
                   self.show_back_to_train_button(),
                   self.show_exit_button()
               ] if user_info.get("role_id") in [3, 4] else [
            self.show_pred_model_button(),
            self.show_exit_button()
        ]),
        ft.Row(height=50),
    ]
    self.page.add(self.content)

def show_predict_model_params(self):
    return ft.Column([
        ft.Text("Выберите модель:", size=20, weight=ft.FontWeight.BOLD),
        ft.Row([
            ft.SubmenuButton(
                content=ft.Text(self.selected_model_type, color=ft.colors.INDIGO_400),
                style=ft.ButtonStyle(
                    shape=ft.StadiumBorder(),
                    side={
                        ft.ControlState.DEFAULT: ft.BorderSide(1, ft.colors.INDIGO_400),
                        ft.ControlState.HOVERED: ft.BorderSide(2, ft.colors.INDIGO_400),
                    }),
                leading=ft.Icon(ft.icons.COLORIZE, color=ft.colors.INDIGO_400),
                controls=[
                    ft.MenuItemButton(
                        content=ft.Text(model_type, color=ft.colors.INDIGO_400),
                        style=ft.ButtonStyle(bgcolor={ft.ControlState.HOVERED: ft.colors.GREY_300}),
                        on_click=self.pick_model_type_on_server,
                        # on_hover=handle_on_hover,
                    ) for model_type in self.model_types_list
                ]
            ),
            ft.SubmenuButton(
                content=ft.Text(self.selected_model, color=ft.colors.INDIGO_400),
                style=ft.ButtonStyle(
                    shape=ft.StadiumBorder(),
                    side={
                        ft.ControlState.DEFAULT: ft.BorderSide(1, ft.colors.INDIGO_400),
                        ft.ControlState.HOVERED: ft.BorderSide(2, ft.colors.INDIGO_400),
                    }),
                leading=ft.Icon(ft.icons.COLORIZE, color=ft.colors.INDIGO_400),
                controls=[
                    ft.MenuItemButton(
                        content=ft.Text(model, color=ft.colors.INDIGO_400),
                        style=ft.ButtonStyle(bgcolor={ft.ControlState.HOVERED: ft.colors.GREY_300}),
                        on_click=self.pick_model_on_server,
                        # on_hover=handle_on_hover,
                    ) for model in self.models
                ]
            ),
        ], alignment=ft.MainAxisAlignment.CENTER, spacing=10)
    ])

    def show_predict_data_params(self):
        return ft.Column([
                            ft.Text("Выберите или создайте файл датасета:", size=20, weight=ft.FontWeight.BOLD),
                            ft.Text("* файл с расширением .csv", size=14),
                            ft.Row([
                                ft.SubmenuButton(
                                    content=ft.Text(self.selected_pred_filename, color=ft.colors.INDIGO_400),
                                    style=ft.ButtonStyle(
                                        shape=ft.StadiumBorder(),
                                        side={
                                            ft.ControlState.DEFAULT: ft.BorderSide(1, ft.colors.INDIGO_400),
                                            ft.ControlState.HOVERED: ft.BorderSide(2, ft.colors.INDIGO_400),
                                        }),
                                    leading=ft.Icon(ft.icons.COLORIZE, color=ft.colors.INDIGO_400),
                                    controls=[
                                        ft.MenuItemButton(
                                            content=ft.Text(filename, color=ft.colors.INDIGO_400),
                                            style=ft.ButtonStyle(bgcolor={ft.ControlState.HOVERED: ft.colors.GREY_300}),
                                            on_click=self.pick_pred_file,
                                            # on_hover=handle_on_hover,
                                        ) for filename in self.pred_files_list
                                    ]
                                ),
                                ft.ElevatedButton(
                                    text="Выбрать файл датасета",
                                    style=ft.ButtonStyle(
                                        shape=ft.StadiumBorder(),
                                        side={
                                            ft.ControlState.DEFAULT: ft.BorderSide(1, ft.colors.INDIGO_400),
                                            ft.ControlState.HOVERED: ft.BorderSide(2, ft.colors.INDIGO_400),
                                        },
                                    ),
                                    icon=ft.icons.UPLOAD_FILE,
                                    on_click=lambda _: self.file_picker.pick_files(allow_multiple=False,
                                                                                   file_type=ft.FilePickerFileType.ANY)
                                ),
                                ft.ElevatedButton(
                                    "Сохранить",
                                    style=ft.ButtonStyle(
                                        shape=ft.StadiumBorder(),
                                        side={
                                            ft.ControlState.DEFAULT: ft.BorderSide(1, ft.colors.INDIGO_400),
                                            ft.ControlState.HOVERED: ft.BorderSide(2, ft.colors.INDIGO_400),
                                        },
                                    ),
                                    icon=ft.icons.SEND,
                                    on_click=self.send_pred_file_to_api
                                ),
                            ], alignment=ft.MainAxisAlignment.CENTER, spacing=10),
                            ft.Row(height=10)
                        ])

    def show_predictors(self):
        return ft.Column([
                            ft.Row([
                                self.predict_data_column,
                                self.show_pred_bps_column(),
                            ], height=300),
                            ft.Row([
                                ft.ElevatedButton(
                                    "Заполнить таблицу",
                                    style=ft.ButtonStyle(
                                        shape=ft.StadiumBorder(),
                                        side={
                                            ft.ControlState.DEFAULT: ft.BorderSide(1, ft.colors.INDIGO_400),
                                            ft.ControlState.HOVERED: ft.BorderSide(2, ft.colors.INDIGO_400),
                                        }),
                                    icon=ft.icons.TABLE_ROWS,
                                    on_click=self.pred_table_load
                                ),
                                ft.Row(height=10)
                            ]),
                            ft.Text("Введите данные тестов:", size=16, weight=ft.FontWeight.BOLD),
                            ft.Row([
                                ft.Column([self.predict_table, ft.Row(height=10)])
                            ], spacing=20, expand=True, scroll=ft.ScrollMode.ADAPTIVE, alignment=ft.MainAxisAlignment.CENTER),
                            ft.Row([
                                ft.ElevatedButton(
                                    "Добавить тест",
                                    style=ft.ButtonStyle(
                                        shape=ft.StadiumBorder(),
                                        side={
                                            ft.ControlState.DEFAULT: ft.BorderSide(1, ft.colors.INDIGO_400),
                                            ft.ControlState.HOVERED: ft.BorderSide(2, ft.colors.INDIGO_400),
                                        }),
                                    icon=ft.icons.PLUS_ONE,
                                    on_click=self.pred_table_append
                                ),
                                ft.ElevatedButton(
                                    "Удалить тест",
                                    style=ft.ButtonStyle(
                                        shape=ft.StadiumBorder(),
                                        side={
                                            ft.ControlState.DEFAULT: ft.BorderSide(1, ft.colors.INDIGO_400),
                                            ft.ControlState.HOVERED: ft.BorderSide(2, ft.colors.INDIGO_400),
                                        }),
                                    icon=ft.icons.EXPOSURE_MINUS_1,
                                    on_click=self.pred_table_extend
                                ),
                                ft.ElevatedButton(
                                    "Очистить таблицу",
                                    style=ft.ButtonStyle(
                                        shape=ft.StadiumBorder(),
                                        side={
                                            ft.ControlState.DEFAULT: ft.BorderSide(1, ft.colors.INDIGO_400),
                                            ft.ControlState.HOVERED: ft.BorderSide(2, ft.colors.INDIGO_400),
                                        }),
                                    icon=ft.icons.CLEAR,
                                    on_click=self.pred_table_clear
                                ),
                                ft.ElevatedButton(
                                    "Сохранить таблицу",
                                    style=ft.ButtonStyle(
                                        shape=ft.StadiumBorder(),
                                        side={
                                            ft.ControlState.DEFAULT: ft.BorderSide(1, ft.colors.INDIGO_400),
                                            ft.ControlState.HOVERED: ft.BorderSide(2, ft.colors.INDIGO_400),
                                        }),
                                    icon=ft.icons.SAVE,
                                    on_click=self.pred_table_save
                                ),
                            ]),
                        ])