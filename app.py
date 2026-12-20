import pickle
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from predict import options, seat_options, predict_batch, read_batch

st.set_page_config(page_title='цена автомобиля', layout='wide')
root = Path(__file__).parent
data = root / 'data'

with open(root / 'model.pickle', 'rb') as file:
    model = pickle.load(file)

cars = pd.read_csv(data / 'eda.csv')
metrics = pd.read_csv(data / 'metrics.csv', index_col='модель')
example = (data / 'example.csv').read_bytes()

labels = {
    'Petrol': 'бензин', 'Diesel': 'дизель', 'CNG': 'метан', 'LPG': 'пропан',
    'Manual': 'механика', 'Automatic': 'автомат',
    'Individual': 'частное лицо', 'Dealer': 'дилер', 'Trustmark Dealer': 'дилер Trustmark',
    'First Owner': 'первый', 'Second Owner': 'второй', 'Third Owner': 'третий',
    'Fourth & Above Owner': 'четвёртый или следующий', 'Test Drive Car': 'тест-драйв',
    'year': 'год выпуска', 'km_driven': 'пробег', 'mileage': 'км на единицу топлива',
    'engine': 'объём двигателя', 'max_power': 'мощность'
}

def number(value):
    return f'{value:,.0f}'.replace(',', ' ')

def translate(value):
    return labels.get(value, value)

# обновляем только текущую вкладку
@st.fragment
def single_car():
    form, result = st.columns([2, 1], gap='large')
    car = {}

    with form:
        st.subheader('характеристики автомобиля')
        st.caption('прогноз меняется автоматически при изменении любого поля')
        left, right = st.columns(2)

        with left:
            car['year'] = st.number_input('год выпуска', 1983, 2020, 2016)
            car['km_driven'] = st.number_input('пробег, км', 0, 2360457, 60000, step=1000)
            car['fuel'] = st.selectbox('топливо', options['fuel'], format_func=translate)
            unit = 'км/л'
            if car['fuel'] in ['CNG', 'LPG']:
                unit = 'км/кг'
            car['mileage'] = st.number_input(f'пробег на единицу топлива, {unit}', 0.1, 42.0, 18.0)
            car['seats'] = st.selectbox('число мест', seat_options, index=2)

        with right:
            car['engine'] = st.number_input('объём двигателя, см³', 624, 3604, 1197)
            car['max_power'] = st.number_input('мощность, bhp', 0.1, 400.0, 82.0)
            car['transmission'] = st.selectbox('коробка передач', options['transmission'],
                format_func=translate)
            car['owner'] = st.selectbox('владелец по счёту', options['owner'], format_func=translate)
            car['seller_type'] = st.selectbox('продавец', options['seller_type'], format_func=translate)

    row = pd.DataFrame([car], columns=model.feature_names_in_)
    price = model.predict(row)[0]
    same_year = cars['year'] == car['year']
    same_gearbox = cars['transmission'] == car['transmission']
    group = cars[same_year & same_gearbox]

    with result:
        with st.container(border=True):
            if price > 0:
                st.metric('прогноз цены', number(price))
                st.caption('цена указана в единицах исходной выборки')
            else:
                st.warning(f'модель вернула {number(price)}. нужна ручная оценка')

            if not group.empty:
                st.divider()
                st.metric('медиана в группе', number(group['selling_price'].median()))
                st.caption(f'машин того же года с такой же коробкой передач в группе — {len(group)}')

        if car['owner'] == 'Test Drive Car' or car['seats'] in [2, 14]:
            st.warning('в обучении меньше пяти таких примеров, оценка ненадёжна')

        hits = metrics.loc['ridge с категориями', 'попаданий']
        st.write(f'прогнозов с ошибкой до 10% включительно — {hits} из 1 000')
        st.caption('модель не учитывает марку, состояние и изменения рынка после 2020 года')

@st.fragment
def csv_page():
    st.subheader('оценка нескольких машин')
    st.write('нужен CSV в кодировке UTF-8. разделитель — запятая, десятичный знак — точка')
    st.download_button('скачать пример', example, 'example.csv', 'text/csv', on_click='ignore')

    with st.expander('формат таблицы'):
        st.code(','.join(model.feature_names_in_), language='text')
        for column, values in options.items():
            st.write(column + ' — ' + ', '.join(values))
        st.write('можно загрузить исходный cars_test.csv. лишние столбцы игнорируются')
        st.write('пустые числовые поля модель заполняет медианами из обучающей выборки')

    upload = st.file_uploader('таблица с характеристиками', type='csv')
    demo = st.checkbox('попробовать на трёх машинах из примера', disabled=upload is not None)

    if upload is not None:
        content = upload.getvalue()
    elif demo:
        content = example
    else:
        return

    try:
        table = read_batch(content, model)
        result = predict_batch(table, model)
    except ValueError as error:
        st.error(str(error))
        return

    missing = table.isna().sum().sum()
    if missing > 0:
        st.info(f'пропусков в таблице — {missing}. для расчёта взяты медианы из train')

    bad = (result['prediction'] <= 0).sum()
    if bad > 0:
        st.warning(f'неположительных прогнозов — {bad}. эти машины требуют ручной оценки')

    st.write(f'обработано строк — {number(len(result))}. порядок сохранён')
    columns = ['prediction', 'status'] + list(table.columns)
    st.dataframe(result[columns].round(2), hide_index=True)
    csv = result.to_csv(index=False).encode('utf-8-sig')
    st.download_button('скачать прогнозы', csv, 'predictions.csv', 'text/csv', on_click='ignore')

@st.fragment
def charts():
    st.subheader('обучающая выборка после очистки')
    left, right = st.columns(2)
    gearbox = left.selectbox('коробка', ['все'] + options['transmission'], format_func=translate)
    fuel = right.selectbox('топливо для сравнения', ['все'] + options['fuel'], format_func=translate)

    group = cars.copy()
    if gearbox != 'все':
        group = group[group['transmission'] == gearbox]
    if fuel != 'все':
        group = group[group['fuel'] == fuel]
    if group.empty:
        st.info('машин с таким сочетанием признаков нет. измените один из фильтров')
        return

    a, b, c = st.columns(3)
    a.metric('автомобилей', number(len(group)))
    b.metric('медианная цена', number(group['selling_price'].median()))
    c.metric('медианная мощность, bhp', round(group['max_power'].median(), 1))

    if st.toggle('показать цены до 95-го перцентиля', value=True):
        limit = group['selling_price'].quantile(0.95)
        group = group[group['selling_price'] <= limit]

    st.caption(f'число машин на графиках — {number(len(group))}. показатели выше учитывают всю группу')
    left, right = st.columns(2)
    with left:
        st.markdown('**распределение цен**')
        histogram = alt.Chart(group).mark_bar(color='#087f75').encode(
            x=alt.X('selling_price:Q', bin=alt.Bin(maxbins=30), title='цена'),
            y=alt.Y('count():Q', title='число машин'),
            tooltip=[alt.Tooltip('count():Q', title='машин')]
        )
        st.altair_chart(histogram, use_container_width=True)

    with right:
        st.markdown('**мощность и цена**')
        scatter = alt.Chart(group).mark_circle(size=30, opacity=0.4).encode(
            x=alt.X('max_power:Q', title='мощность, bhp'),
            y=alt.Y('selling_price:Q', title='цена'),
            color=alt.Color('transmission:N', title='коробка',
                scale=alt.Scale(range=['#355b93', '#087f75']),
                legend=alt.Legend(orient='bottom')),
            tooltip=['year', 'max_power', 'selling_price', 'transmission']
        )
        st.altair_chart(scatter, use_container_width=True)

def plot_weights(weights):
    table = weights.reset_index()
    table.columns = ['признак', 'вес']
    table['цвет'] = '#087f75'
    table.loc[table['вес'] < 0, 'цвет'] = '#c06739'

    chart = alt.Chart(table).mark_bar(size=16).encode(
        x=alt.X('вес:Q', title='изменение прогноза'),
        y=alt.Y('признак:N', sort='-x', title=None, axis=alt.Axis(labelLimit=220)),
        color=alt.Color('цвет:N', scale=None, legend=None),
        tooltip=['признак', alt.Tooltip('вес:Q', format=',.0f')]
    )
    st.altair_chart(chart.properties(height=90 + 35 * len(table)), use_container_width=True)

@st.fragment
def coefficients():
    st.subheader('коэффициенты Ridge')
    names = model['prep'].get_feature_names_out()
    weights = pd.Series(model['model'].coef_, index=names)

    st.markdown('**числовые признаки**')
    st.write('на сколько меняется прогноз при росте признака на одно стандартное отклонение')
    numeric = weights[['year', 'km_driven', 'mileage', 'engine', 'max_power']]
    plot_weights(numeric.rename(index=labels))
    st.caption('зелёные столбцы показывают рост цены, оранжевые — снижение при прочих равных')

    st.markdown('**категории**')
    st.write('база для сравнения — дизель, частный продавец, механика, первый владелец и пять мест')
    groups = {'fuel': 'топливо', 'seller_type': 'продавец', 'transmission': 'коробка',
              'owner': 'владелец', 'seats': 'места'}
    group = st.radio('группа признаков', list(groups), format_func=groups.get, horizontal=True)
    prefix = group + '_'
    selected = weights[weights.index.str.startswith(prefix)].copy()
    selected.index = selected.index.str.removeprefix(prefix).str.removesuffix('.0')
    plot_weights(selected.rename(index=labels))
    if group == 'owner':
        st.caption('для тест-драйва есть всего четыре наблюдения. такой вес может быть нестабилен')

    with st.expander('все коэффициенты и свободный член'):
        st.write('свободный член', number(model['model'].intercept_))
        st.dataframe(weights.rename('вес').round(2))
    with st.expander('результаты моделей на тесте'):
        st.dataframe(metrics[['R² test', 'MSE test', 'попаданий']])

st.title('цена подержанного автомобиля')
st.caption('модель Ridge  ·  5 840 автомобилей в обучении  ·  годы выпуска 1983–2020')

single, batch, explore, weights_tab = st.tabs(['один автомобиль', 'загрузка CSV', 'данные', 'коэффициенты'])
with single:
    single_car()
with batch:
    csv_page()
with explore:
    charts()
with weights_tab:
    coefficients()

