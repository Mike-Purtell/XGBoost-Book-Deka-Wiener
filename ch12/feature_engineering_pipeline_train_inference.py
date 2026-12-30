import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Import all dependencies
    """)
    return


@app.cell
def _():
    # ----------------------------------------
    # filename feature_engineering_pipeline_train_inference
    # author Partha Deka
    # revision 1.0
    # revision history 1.0 - initial script
    from datetime import date
    from pathlib import Path

    import numpy as np
    import plotly.graph_objects as go
    import plotly.express as px
    import plotly.io as pio
    import polars as pl
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    from xgboost import XGBRegressor

    pio.templates.default = 'simple_white'
    pio.defaults.default_width = 800
    pio.defaults.default_height = 350
    px.defaults.template = 'simple_white'
    px.defaults.width = 800
    px.defaults.height = 350
    return (
        ColumnTransformer,
        OneHotEncoder,
        Path,
        Pipeline,
        SimpleImputer,
        StandardScaler,
        XGBRegressor,
        date,
        go,
        mean_squared_error,
        np,
        pl,
        r2_score,
        train_test_split,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Timeseries Forecasting: `End-End Pipeline Code`
    - The initial code for time series model training and prediction is based on the associated with `Chapter 9`
    """)
    return


@app.cell
def _(Pipeline, StandardScaler, XGBRegressor, date, np, pl, train_test_split):
    class LagFeatureTransformer:
        def __init__(self, lags=3):
            self.lags = lags

        def transform(self, frame: pl.DataFrame) -> pl.DataFrame:
            return (
                frame.with_columns(
                    pl.col('Value').shift(lag).alias(f'lag_{lag}')
                    for lag in range(1, self.lags + 1)
                )
                .drop_nulls()
            )

    _dates = pl.date_range(
        start=date(2020, 1, 1),
        end=date(2020, 4, 9),
        interval='1d',
        eager=True,
    )
    _data = pl.DataFrame(
        {
            'Date': _dates,
            'Value': np.random.randn(100).cumsum(),
        }
    )
    _lagged_data = LagFeatureTransformer(lags=3).transform(_data)
    _time_X = _lagged_data.select(
        f'lag_{lag}' for lag in range(1, 4)
    ).to_numpy()
    _time_y = _lagged_data.get_column('Value').to_numpy()
    _time_dates = _lagged_data.get_column('Date').to_list()

    (
        _time_X_train,
        _time_X_test,
        _time_y_train,
        time_y_test,
        _time_dates_train,
        time_dates_test,
    ) = train_test_split(
        _time_X,
        _time_y,
        _time_dates,
        test_size=0.2,
        shuffle=False,
        random_state=0,
    )

    _time_pipeline = Pipeline(
        steps=[
            ('scaler', StandardScaler()),
            ('model', XGBRegressor(objective='reg:squarederror')),
        ]
    )
    _time_pipeline.fit(_time_X_train, _time_y_train)
    time_y_pred = _time_pipeline.predict(_time_X_test)
    return time_dates_test, time_y_pred, time_y_test


@app.cell
def _(
    go,
    mean_squared_error,
    pl,
    r2_score,
    time_dates_test,
    time_y_pred,
    time_y_test,
):
    _time_mse = mean_squared_error(time_y_test, time_y_pred)
    _time_r_squared = r2_score(time_y_test, time_y_pred)
    print(f'Mean Squared Error: {_time_mse}')
    print(f'R squared: {_time_r_squared}')

    _time_result = pl.DataFrame(
        {
            'Date': time_dates_test,
            'Actual': time_y_test,
            'Predicted': time_y_pred,
        }
    )
    print(_time_result.head())

    _time_fig = go.Figure()
    _time_fig.add_trace(
        go.Scatter(x=time_dates_test, y=time_y_test, mode='lines', name='Actual')
    )
    _time_fig.add_trace(
        go.Scatter(x=time_dates_test, y=time_y_pred, mode='lines', name='Predicted')
    )
    _time_fig.update_layout(
        title='Actual and Predicted Values',
        xaxis_title='Date',
        yaxis_title='Value',
    )
    _time_fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Housing Prediction with all Feature Engineering: `End-End Pipeline Code`
    - The initial code with feature engineering steps is based on `Chapter 7`
    """)
    return


@app.cell
def _(
    ColumnTransformer,
    OneHotEncoder,
    Path,
    Pipeline,
    SimpleImputer,
    StandardScaler,
    XGBRegressor,
    pl,
    train_test_split,
):
    _housing_data = pl.read_csv(
        Path(__file__).with_name('house_pricing.csv'),
        null_values='NA',
    )
    _numeric_features = [
        'LotArea',
        'YearBuilt',
        '1stFlrSF',
        '2ndFlrSF',
        'GrLivArea',
    ]
    _categorical_features = [
        'Neighborhood',
        'HouseStyle',
        'GarageType',
        'SaleCondition',
    ]

    _cat_vars_with_na = [
        column
        for column in _categorical_features
        if _housing_data.get_column(column).null_count() > 0
    ]
    _null_rates = {
        column: _housing_data.get_column(column).null_count() / _housing_data.height
        for column in _cat_vars_with_na
    }
    _for_missing_string = [
        column for column in _cat_vars_with_na if _null_rates[column] > 0.1
    ]
    _for_frequent_category = [
        column for column in _cat_vars_with_na if _null_rates[column] < 0.1
    ]

    for column in _for_missing_string:
        _housing_data = _housing_data.with_columns(
            pl.col(column).fill_null('Missing').alias(column)
        )
    for column in _for_frequent_category:
        frequent_category = (
            _housing_data.get_column(column).drop_nulls().mode().first()
        )
        _housing_data = _housing_data.with_columns(
            pl.col(column).fill_null(frequent_category).alias(column)
        )

    _housing_X = _housing_data.select(
        _numeric_features + _categorical_features
    ).to_numpy()
    _housing_y = _housing_data.get_column('SalePrice').to_numpy()
    (
        _housing_X_train,
        _housing_X_test,
        _housing_y_train,
        housing_y_test,
    ) = train_test_split(
        _housing_X,
        _housing_y,
        test_size=0.2,
        random_state=42,
    )

    _numeric_indices = list(range(len(_numeric_features)))
    _categorical_indices = list(
        range(
            len(_numeric_features),
            len(_numeric_features) + len(_categorical_features),
        )
    )
    _numeric_transformer = Pipeline(
        steps=[
            ('imputer', SimpleImputer(strategy='mean')),
            # Handle missing values
            ('scaler', StandardScaler()),
        ]
    )
    _categorical_transformer = Pipeline(
        steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            # Handle missing categorical values
            ('onehot', OneHotEncoder(handle_unknown='ignore')),
        ]
    )
    _preprocessor = ColumnTransformer(
        transformers=[
            ('num', _numeric_transformer, _numeric_indices),
            ('cat', _categorical_transformer, _categorical_indices),
        ]
    )
    _housing_pipeline = Pipeline(
        steps=[
            ('preprocessor', _preprocessor),
            ('model', XGBRegressor(objective='reg:squarederror')),
        ]
    )
    _housing_pipeline.fit(_housing_X_train, _housing_y_train)
    housing_y_pred = _housing_pipeline.predict(_housing_X_test)
    return housing_y_pred, housing_y_test


@app.cell
def _(go, housing_y_pred, housing_y_test, mean_squared_error, pl):
    _housing_mse = mean_squared_error(housing_y_test, housing_y_pred)
    print(f'Mean Squared Error: {_housing_mse}')

    _housing_result = pl.DataFrame(
        {
            'Actual': housing_y_test,
            'Predicted': housing_y_pred,
        }
    )
    print(_housing_result.head())

    _housing_fig = go.Figure()
    _housing_fig.add_trace(
        go.Scatter(
            x=_housing_result.get_column('Actual'),
            y=_housing_result.get_column('Predicted'),
            mode='markers',
            name='Predictions',
        )
    )
    _housing_fig.update_layout(
        title='Actual vs. Predicted Sale Prices',
        xaxis_title='Actual Sale Price',
        yaxis_title='Predicted Sale Price',
    )
    _housing_fig
    return


if __name__ == "__main__":
    app.run()
