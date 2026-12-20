from io import BytesIO

import numpy as np
import pandas as pd

options = {
    'fuel': ['Petrol', 'Diesel', 'CNG', 'LPG'],
    'transmission': ['Manual', 'Automatic'],
    'seller_type': ['Individual', 'Dealer', 'Trustmark Dealer'],
    'owner': ['First Owner', 'Second Owner', 'Third Owner', 'Fourth & Above Owner', 'Test Drive Car']
}
seat_options = [2, 4, 5, 6, 7, 8, 9, 10, 14]
numbers = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'seats']

def check_rows(mask, column, message):
    if mask.any():
        row = mask[mask].index[0] + 1
        raise ValueError(f'строка данных {row}, столбец {column} — {message}')

def read_batch(content, model):
    try:
        table = pd.read_csv(BytesIO(content), dtype=str, encoding='utf-8-sig')
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
        raise ValueError('нужен непустой CSV в кодировке UTF-8 с разделителем-запятой')

    if table.empty:
        raise ValueError('в таблице есть заголовки, но нет данных')

    table.columns = table.columns.str.strip()
    if table.columns.has_duplicates:
        raise ValueError('названия столбцов должны быть уникальными')

    for column in model.feature_names_in_:
        if column not in table:
            raise ValueError(f'в таблице нет столбца {column}')

    df = table[model.feature_names_in_].copy()
    for column in df:
        df[column] = df[column].str.strip()

    for column, values in options.items():
        check_rows(~df[column].isin(values), column, 'допустимы ' + ', '.join(values))

    # уберём единицы измерения
    df['engine'] = df['engine'].str.lower().str.removesuffix('cc')
    df['max_power'] = df['max_power'].str.lower().str.removesuffix('bhp')
    df['mileage'] = df['mileage'].str.lower().str.removesuffix('kmpl').str.removesuffix('km/kg')

    for column in numbers:
        text = df[column].str.strip().replace('', np.nan)
        values = pd.to_numeric(text, errors='coerce')
        check_rows(text.notna() & ~np.isfinite(values), column, 'нужно число')
        check_rows(values < 0, column, 'значение не может быть отрицательным')
        df[column] = values

    for column in ['year', 'km_driven', 'engine', 'seats']:
        values = df[column]
        check_rows(values.notna() & (values % 1 != 0), column, 'нужно целое число')

    year = df['year']
    check_rows(year.notna() & ~year.between(1983, 2020), 'year', 'нужен год с 1983 по 2020')
    seats = df['seats']
    check_rows(seats.notna() & ~seats.isin(seat_options), 'seats', 'такого числа мест в train нет')
    check_rows(df[numbers].isna().all(axis=1), 'year', 'заполните числовые признаки')
    return df

def predict_batch(df, model):
    result = df.copy()
    result['prediction'] = model.predict(df)
    result['status'] = 'оценка'
    result.loc[result['prediction'] <= 0, 'status'] = 'проверить вручную'
    return result

