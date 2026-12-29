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
    # Chapter 5
    ## Classification and Regression Trees, Ensembles, and Deep Learning Models – what’s best for your data?
    This notebook is a companion to the book _XGBoost for Regression Predictive Modeling and Time Series Analysis_.
    This chapter builds on the work you did in chapter four. In chapter four, you built a regression model to predict the value of a house based on multiple parameters. We will use the same dataset to examine the preformance of different models: CART, gradient boosted trees, random forest, and XGBoost
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Setting up the python environment and ingesting the housing dataset
    """)
    return


@app.cell
def _():
    # ----------------------------------------
    # filename housingvaluemodelcomparison.ipynb
    # purpose compare predictions of house value 
    # by different models 
    # author Joyce Weiner
    # revision 1.0
    # revision history 1.0 - initial script
    # ----------------------------------------

    import polars as pl
    import numpy as np
    import plotly.graph_objects as go
    import plotly.io as pio
    from plotly.subplots import make_subplots

    pio.templates.default = 'simple_white'
    pio.defaults.default_width = 800
    pio.defaults.default_height = 300

    def regression_plot(actual, predicted, actual_label, predicted_label):
        actual = np.asarray(actual)
        predicted = np.asarray(predicted)
        slope, intercept = np.polyfit(actual, predicted, 1)
        x_line = np.linspace(actual.min(), actual.max(), 100)

        figure = go.Figure()
        figure.add_trace(
            go.Scatter(
                x=actual,
                y=predicted,
                mode='markers',
                marker={'color': 'grey', 'opacity': 0.5},
                name='Observations',
            )
        )
        figure.add_trace(
            go.Scatter(
                x=x_line,
                y=slope * x_line + intercept,
                mode='lines',
                line={'color': 'black'},
                name='Linear fit',
            )
        )
        figure.update_layout(
            xaxis_title=actual_label,
            yaxis_title=predicted_label,
            height=600,
        )
        return figure

    return go, make_subplots, np, pl, regression_plot


@app.cell
def _(pl):
    # load the California Housing data set from scikit-learn
    from sklearn import datasets

    housing = datasets.fetch_california_housing()
    housingX = pl.DataFrame(housing.data, schema=housing.feature_names)
    housingy = pl.Series('MedHouseVal', housing.target)
    return housingX, housingy


@app.cell
def _(housingX):
    housingX
    return


@app.cell
def _(housingy):
    housingy
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data preparation
    Next, we'll split the data into training and test sets using the scikit-learn train_test_split function
    """)
    return


@app.cell
def _(housingX, housingy, np):
    from sklearn.model_selection import train_test_split

    train_indices, test_indices = train_test_split(
        np.arange(len(housingy)), test_size=0.2, random_state=17
    )
    X_train, X_test = housingX[train_indices], housingX[test_indices]
    y_train, y_test = housingy[train_indices], housingy[test_indices]
    return X_test, X_train, y_test, y_train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Comparing XGBoost to linear regression and CART
    Now let's see how a linear fit model performs. We'll fit the data and look at the RMSE and R<sup>2</sup> values.

    ### Linear regression
    """)
    return


@app.cell
def _(X_train, y_train):
    from sklearn.linear_model import LinearRegression
    housing_linear_regression = LinearRegression().fit(X_train, y_train)
    return (housing_linear_regression,)


@app.cell
def _(X_test, housing_linear_regression, y_test):
    from sklearn.metrics import root_mean_squared_error
    from math import sqrt
    housing_linreg_ypred = housing_linear_regression.predict(X_test)
    housing_linreg_mse = root_mean_squared_error(y_test, housing_linreg_ypred)
    return housing_linreg_ypred, root_mean_squared_error


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Linear regression RMSE calculation
    """)
    return


@app.cell
def _(housing_linreg_ypred, root_mean_squared_error, y_test):
    housing_linreg_rmse = root_mean_squared_error(y_true=y_test, y_pred=housing_linreg_ypred)
    print(f'Linear regression RMSE is {housing_linreg_rmse:.2f}')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Linear regression R<sup>2</sup> calculation
    """)
    return


@app.cell
def _(X_test, housing_linear_regression, y_test):
    housing_linreg_r2 = housing_linear_regression.score(X_test, y_test)
    print(f'Linear regression Rsquared is {housing_linreg_r2:.2f}')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Plot the predicted versus true values for the text dataset
    """)
    return


@app.cell
def _(housing_linreg_ypred, regression_plot, y_test):
    regression_plot(
        y_test.to_numpy(),
        housing_linreg_ypred,
        'True median house value',
        'Predicted median house value',
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Classification and Regression Tree (CART)
    """)
    return


@app.cell
def _(X_train, y_train):
    from sklearn.tree import DecisionTreeRegressor
    housing_CART = DecisionTreeRegressor()
    housing_CART_regression = housing_CART.fit(X_train, y_train)
    return (housing_CART_regression,)


@app.cell
def _(X_test, housing_CART_regression):
    housing_cart_ypred = housing_CART_regression.predict(X_test)
    return (housing_cart_ypred,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    CART RMSE
    """)
    return


@app.cell
def _(housing_cart_ypred, root_mean_squared_error, y_test):
    housing_cart_rmse = root_mean_squared_error(y_true=y_test, y_pred=housing_cart_ypred)
    print(f'CART RMSE is {housing_cart_rmse:.2f}')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    CART R<sup>2</sup>
    """)
    return


@app.cell
def _(X_test, housing_CART_regression, y_test):
    housing_cart_r2 = housing_CART_regression.score(X_test, y_test)
    print(f'CART Rsquared is {housing_cart_r2:.2f}')
    return


@app.cell
def _(housing_cart_ypred, regression_plot, y_test):
    regression_plot(
        y_test.to_numpy(),
        housing_cart_ypred,
        'True median house value',
        'Predicted median house value',
    )
    return


@app.cell
def _():
    # Plotting the tree takes over 20 minutes, uncomment this cell if you'd like to execute it yourself
    # from sklearn import tree
    # tree.plot_tree(housing_CART)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Comparing XGBoost to gradient boosting, and random forest
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Gradient Boosting in scikit-learn
    """)
    return


@app.cell
def _(X_train, y_train):
    from sklearn.ensemble import GradientBoostingRegressor
    housing_gbt = GradientBoostingRegressor(random_state=17, max_depth=6)
    housing_gbt_regression = housing_gbt.fit(X_train, y_train)
    return (housing_gbt_regression,)


@app.cell
def _(X_test, housing_gbt_regression):
    housing_gbt_ypred = housing_gbt_regression.predict(X_test)
    return (housing_gbt_ypred,)


@app.cell
def _(housing_gbt_ypred, root_mean_squared_error, y_test):
    housing_gbt_rmse = root_mean_squared_error(y_true=y_test, y_pred=housing_gbt_ypred)
    print(f'Gradient boosting regressor RMSE is {housing_gbt_rmse:.2f}')
    return


@app.cell
def _(X_test, housing_gbt_regression, y_test):
    housing_gbt_r2 = housing_gbt_regression.score(X_test, y_test)
    print(f'Gradient boosting regressor Rsquared is {housing_gbt_r2:.2f}')
    return (housing_gbt_r2,)


@app.cell
def _(housing_gbt_ypred, regression_plot, y_test):
    regression_plot(
        y_test.to_numpy(),
        housing_gbt_ypred,
        'True median house value',
        'Predicted median house value',
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Random forest in scikit-learn
    """)
    return


@app.cell
def _(X_test, X_train, root_mean_squared_error, y_test, y_train):
    from sklearn.ensemble import RandomForestRegressor
    housing_rf = RandomForestRegressor(random_state=17)
    housing_rf_regression = housing_rf.fit(X_train, y_train)
    _housing_rf_ypred = housing_rf_regression.predict(X_test)
    _housing_rf_rmse = root_mean_squared_error(y_true=y_test, y_pred=_housing_rf_ypred)
    print(f'Random forest regressor RMSE is {_housing_rf_rmse:.2f}')
    return (housing_rf_regression,)


@app.cell
def _(X_test, housing_rf_regression):

    housing_rf_ypred = housing_rf_regression.predict(X_test)
    return (housing_rf_ypred,)


@app.cell
def _(housing_rf_ypred, root_mean_squared_error, y_test):
    housing_rf_rmse = root_mean_squared_error(y_true=y_test, y_pred=housing_rf_ypred)
    print(f'Random Forest RMSE is {housing_rf_rmse:.2f}')
    return


@app.cell
def _(X_test, housing_gbt_r2, housing_rf_regression, y_test):
    housing_rf_r2 = housing_rf_regression.score(X_test, y_test)
    print(f'Random forest Rsquared is {housing_gbt_r2:.2f}')
    return


@app.cell
def _(housing_rf_ypred, regression_plot, y_test):
    regression_plot(
        y_test.to_numpy(),
        housing_rf_ypred,
        'True median house value',
        'Predicted median house value',
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## XGBoost model settings and model training
    this code is the same as in Chapter 4 and is repeated here so you can reference the execution time and RMSE and R<sup>2</sup> values
    """)
    return


@app.cell
def _(X_test, X_train, y_test, y_train):
    import xgboost as xgb
    from sklearn.metrics import r2_score    # , mean_squared_error

    housevalue_regressor = xgb.XGBRegressor()
    housevalue_regressor.fit(X_train,y_train, eval_set=[(X_test,y_test),(X_train,y_train)])
    return housevalue_regressor, r2_score


@app.cell
def _(X_test, housevalue_regressor):
    y_score = housevalue_regressor.predict(X_test)
    return (y_score,)


@app.cell
def _(root_mean_squared_error, y_score, y_test):
    xgboost_rmse = root_mean_squared_error(y_true=y_test, y_pred=y_score)
    print(f'XGBoost RMSE is {xgboost_rmse:.2f}')
    return


@app.cell
def _(r2_score, y_score, y_test):
    xgboost_r2 = r2_score(y_true=y_test, y_pred= y_score)
    print(f'XGBoost Rsquared is {xgboost_r2:.2f}')
    return


@app.cell
def _(regression_plot, y_score, y_test):
    regression_plot(
        y_test.to_numpy(),
        y_score,
        'True median house value',
        'Predicted median house value',
    )
    return


@app.cell
def _(X_test, pl, y_score, y_test):
    residuals = y_test.to_numpy() - y_score
    X_testResiduals = X_test.with_columns(pl.Series('MedHouseVal', residuals))
    return (X_testResiduals,)


@app.cell
def _(X_test, X_testResiduals, go, make_subplots):
    figure = make_subplots(rows=1, cols=len(X_test.columns))

    for column_index, column in enumerate(X_test.columns, start=1):
        figure.add_trace(
            go.Scatter(
                x=X_testResiduals[column].to_numpy(),
                y=X_testResiduals['MedHouseVal'].to_numpy(),
                mode='markers',
                marker={'color': 'grey', 'opacity': 0.5},
                showlegend=False,
            ),
            row=1,
            col=column_index,
        )
        figure.update_xaxes(title_text=column, row=1, col=column_index)

    figure.update_yaxes(title_text='Residual', row=1, col=1)
    figure.update_layout(height=400, width=1600)
    figure
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Compare gradient boosting preditions to XGBoost predictions
    """)
    return


@app.cell
def _(housing_gbt_ypred, regression_plot, y_score):
    regression_plot(
        y_score,
        housing_gbt_ypred,
        'XGBoost predicted median house value',
        'Gradient boosting predicted median house value',
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Compare random forest predictions to XGBoost predictions
    """)
    return


@app.cell
def _(housing_rf_ypred, regression_plot, y_score):
    regression_plot(
        y_score,
        housing_rf_ypred,
        'XGBoost predicted median house value',
        'Random forest predicted median house value',
    )
    return


if __name__ == "__main__":
    app.run()
