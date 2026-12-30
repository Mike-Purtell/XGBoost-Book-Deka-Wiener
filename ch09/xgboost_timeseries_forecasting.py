import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    # ----------------------------------------
    # filename xgboost_timeseries_forecasting.ipynb
    # author Partha Deka
    # revision 1.0
    # revision history 1.0 - initial script
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Chapter 9
    ### How to Use XGBoost for Time Series Forecasting
    This notebook is a companion to the book *XGBoost for Regression Predictive Modeling and Time Series Analysis*.
    In this chapter, we will explore how to apply XGBoost for time series forecasting.
    This hands-on guide will take you through the entire process, from preparing the data with lag features
    and rolling statistics to training the XGBoost model and evaluating its performance.
    By the end of this notebook, you'll have practical experience building a time series forecasting model using XGBoost.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Creating Lag Features
    """)
    return


@app.cell
def _():
    import numpy as np
    import polars as pl
    from datetime import datetime as _datetime

    date_range = pl.datetime_range(
        start=_datetime(2020, 1, 1),
        end=_datetime(2020, 4, 9),
        interval='1d',
        eager=True,
    )
    data = pl.DataFrame({
        'Date': date_range,
        'Value': np.random.randn(100).cumsum(),
    })

    def create_lagged_features(df, lags=3):
        lagged = df
        for lag in range(1, lags + 1):
            lagged = (
                lagged
                .with_columns(
                    pl.col('Value')
                    .shift(lag)
                    .alias(f'lag_{lag}')
                )
            )
        return lagged.drop_nulls()

    lagged_data = create_lagged_features(data, lags=3)
    return data, lagged_data, np, pl


@app.cell
def _(data):
    data
    return


@app.cell
def _(lagged_data):
    lagged_data
    return


@app.cell
def _(data):
    import plotly.graph_objects as _go_synthetic

    _synthetic_fig = _go_synthetic.Figure()
    _synthetic_fig.add_trace(
        _go_synthetic.Scatter(
            x=data['Date'].to_numpy(),
            y=data['Value'].to_numpy(),
            mode='lines+markers',
            name='Value',
        )
    )
    _synthetic_fig.update_layout(
        title='Trend graph',
        xaxis_title='Date',
        yaxis_title='Value',
        width=800,
        height=300,
        template='simple_white',
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Adding Date-based Features
    """)
    return


@app.cell
def _(lagged_data, pl):
    def add_date_features(df):
        return (
            df
            .with_columns(
                pl.col('Date').dt.month().alias('month'),
                pl.col('Date').dt.weekday().alias('day_of_week'),
            )
            .with_columns(
                (pl.col('day_of_week') >= 6)
                .cast(pl.Int8)
                .alias('is_weekend')
            )
        )

    lagged_data_1 = add_date_features(lagged_data)
    print(lagged_data_1.head())
    return (lagged_data_1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Adding Rolling Statistics
    """)
    return


@app.cell
def _(lagged_data_1, pl):
    def add_rolling_features(df, window=3):
        return (
            df
            .with_columns(
                pl.col('Value')
                .rolling_mean(window_size=window)
                .shift(1)
                .alias('rolling_mean'),
                pl.col('Value')
                .rolling_std(window_size=window)
                .shift(1)
                .alias('rolling_std'),
            )
            .drop_nulls()
        )

    lagged_data_2 = add_rolling_features(lagged_data_1, window=3)
    lagged_data_2
    return (lagged_data_2,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Splitting the data
    """)
    return


@app.cell
def _(lagged_data_2):
    train_size = int(lagged_data_2.height * 0.8)  # 80% of the rows for training.
    train_data = lagged_data_2.head(train_size)  # first 80% of rows as training data.
    test_data = lagged_data_2.slice(train_size)  # remaining 20% as test data.

    feature_columns = [
        column
        for column in lagged_data_2.columns
        if column not in ('Date', 'Value')
    ]
    X_train = train_data.select(feature_columns).to_numpy()
    y_train = train_data['Value'].to_numpy()
    X_test = test_data.select(feature_columns).to_numpy()
    y_test = test_data['Value'].to_numpy()
    test_dates = test_data['Date'].to_numpy()
    return X_test, X_train, test_dates, y_test, y_train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Training the XGboost Model
    """)
    return


@app.cell
def _(X_test, X_train, y_train):
    from xgboost import XGBRegressor

    model = XGBRegressor(
        objective='reg:squarederror',
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_pred
    return model, y_pred


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Evaluating the Model
    """)
    return


@app.cell
def _(test_dates, y_pred, y_test):
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    import plotly.graph_objects as _go_eval

    _mse = mean_squared_error(y_test, y_pred)
    _mae = mean_absolute_error(y_test, y_pred)
    print(f'Mean Squared Error: {_mse}')
    print(f'Mean Absolute Error: {_mae}')

    _eval_fig = _go_eval.Figure()
    _eval_fig.add_trace(_go_eval.Scatter(
        x=test_dates,
        y=y_test,
        mode='lines',
        name='Actual',
    ))
    _eval_fig.add_trace(_go_eval.Scatter(
        x=test_dates,
        y=y_pred,
        mode='lines',
        name='Predicted',
    ))
    _eval_fig.update_layout(
        title='Actual vs Predicted Values',
        xaxis_title='Date',
        yaxis_title='Value',
        xaxis_tickangle=-45,
        width=800,
        height=300,
        template='simple_white',
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Forecasting Future Time Steps
    """)
    return


@app.cell
def _(np):
    def forecast_future(model, initial_data, steps=10):
        future_values = []
        input_data = initial_data[-1:].reshape(1, -1)

        for _ in range(steps):
            prediction = model.predict(input_data)
            future_values.append(prediction[0])
            input_data = np.roll(input_data, -1)
            input_data[0, -1] = prediction[0]

        return future_values

    return (forecast_future,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Forecasting Future Values
    """)
    return


@app.cell
def _(X_test, forecast_future, model):
    latest_data = X_test[-1:]
    future_forecast = forecast_future(model, latest_data, steps=10)
    print(f'Future Predictions for the next 10 steps: {future_forecast}')
    return (future_forecast,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Visualizing the forecast
    """)
    return


@app.cell
def _(future_forecast, test_dates, y_test):
    import plotly.graph_objects as _go_future
    from datetime import timedelta as _timedelta

    last_test_date = test_dates[-1]
    if hasattr(last_test_date, 'item'):
        last_test_date = last_test_date.item()

    future_dates = [
        last_test_date + _timedelta(days=step)
        for step in range(1, 11)
    ]

    _future_fig = _go_future.Figure()
    _future_fig.add_trace(_go_future.Scatter(
        x=test_dates,
        y=y_test,
        mode='lines',
        name='Actual',
    ))
    _future_fig.add_trace(_go_future.Scatter(
        x=future_dates,
        y=future_forecast,
        mode='lines',
        line={'dash': 'dash'},
        name='Predicted',
    ))
    _future_fig.update_layout(
        title='Future Time Series Forecasting with XGBoost',
        xaxis_title='Date',
        yaxis_title='Values',
        xaxis_tickangle=-45,
        width=800,
        height=300,
        template='simple_white',
    )
    return


if __name__ == "__main__":
    app.run()
