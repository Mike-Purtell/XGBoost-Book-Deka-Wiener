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
    # Chapter 4
    ## Adding on to the Quick Start: Switching Out the Dataset with Housing Data Case Study
    This notebook is a companion to the book _XGBoost for Regression Predictive Modeling and Time Series Analysis_.
    This chapter builds on the work you did in chapter two. In chapter two, you built a model that classified irises by species based on sepal and petal measurements. In this chapter we will build a regression model to predict the cost of a house based on multiple parameters. We will use another famous dataset, the housing data. The intent of this example is to allow you to understand what parts of the code are dataset specific when using XGBoost, and what are the same each time.

    ## Housing value Predicter
    We will be using a dataset that contains information about houses. We will train a model to predict the value of a house based on these characteristics.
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
    # filename housingvaluepredicter.ipynb
    # purpose predict house value based on
    # characteristics such as location, number 
    # of rooms, number of bedrooms
    # author Joyce Weiner
    # revision 1.0
    # revision history 1.0 - initial script
    # ----------------------------------------

    import polars as pl
    import numpy as np
    import plotly.express as px
    import plotly.graph_objects as go
    import plotly.io as pio
    from plotly.subplots import make_subplots

    pio.templates.default = "simple_white"
    pio.defaults.default_width = 800
    pio.defaults.default_height = 300
    px.defaults.template = "simple_white"
    px.defaults.width = 800
    px.defaults.height = 300

    return go, make_subplots, np, pl, px


@app.cell
def _(pl):
    # load the California Housing dataset from scikit-learn
    from sklearn import datasets

    # housing is <class 'sklearn.utils._bunch.Bunch'>
    housing = datasets.fetch_california_housing(as_frame=False)
    housingX = (
        pl.DataFrame(housing["data"], schema=housing["feature_names"])
        .with_columns(
            pl.col('MedInc').cast(pl.Float32),
            pl.col('HouseAge').cast(pl.UInt8),
            pl.col('AveRooms').cast(pl.Float32),
            pl.col('AveBedrms').cast(pl.Float32),
            pl.col('Population').cast(pl.UInt32),
            pl.col('AveOccup').cast(pl.Float32),
            pl.col('Latitude').cast(pl.Float32),
            pl.col('Longitude').cast(pl.Float32)    

        )
    )
    housingy = pl.Series("MedHouseVal", housing["target"])
    return housingX, housingy


@app.cell
def _(housingX):
    housingX   # view with marimo dataframe tool
    return


@app.cell
def _(housingy):
    housingy   # view with marimo dataframe tool
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Exploring the dataset by making graphs
    Next, we want to take a look at the dataset to check for missing data or other problems. To do this we'll make some plots using Plotly Express.
    We use grey markers so the output matches a print-oriented, low-distraction presentation.
    """)
    return


@app.cell
def _(housingy, px):
    graphy = px.histogram(
        housingy.to_frame(),   # convert polars series to a dataframe for plotting
        x="MedHouseVal",
        title="Distribution of California housing values",
        color_discrete_sequence=["#BACABA"],
        nbins=51
    )
    graphy.update_traces(marker_line_color="black", marker_line_width=2)
    graphy.update_layout(bargap=0)
    graphy
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Looking for relationships with x-y plots
    Now, we want to see how the data relate to each other by making some x-y plots. Plotly Express provides a scatter matrix for this purpose.
    """)
    return


@app.cell
def _(go, housingX, make_subplots):
    _features = housingX.columns
    graphx = make_subplots(
        rows=len(_features),
        cols=len(_features),
        shared_xaxes=False,
        shared_yaxes=False,
        horizontal_spacing=0.025,
        vertical_spacing=0.025,
    )

    # use every 2nd row for plotting to reduce data size and avoid marimo error
    _plot_data = housingX[::2]  
    for _row, _y_feature in enumerate(_features, start=1):
        for _col, _x_feature in enumerate(_features, start=1):
            if _row == _col:
                graphx.add_trace(
                    go.Histogram(
                        x=housingX[_x_feature].to_numpy(),
                        nbinsx=50,
                        marker={
                            "color": "#BACABA",
                            "line": {"color": "black", "width": 1},
                        },
                        showlegend=False,
                    ),
                    row=_row,
                    col=_col,
                )
            else:
                graphx.add_trace(
                    go.Scattergl(
                        x=_plot_data[_x_feature].to_numpy(),
                        y=_plot_data[_y_feature].to_numpy(),
                        mode="markers",
                        marker={"color": "grey", "size": 3, "opacity": 0.35},
                        showlegend=False,
                    ),
                    row=_row,
                    col=_col,
                )

    graphx.update_layout(
        title="California housing feature relationships",
        height=1200,
        width=1200,
    )
    for _row, _y_feature in enumerate(_features, start=1):
        for _col, _x_feature in enumerate(_features, start=1):
            graphx.update_xaxes(
                showticklabels=_row == len(_features),
                title_text=_x_feature if _row == len(_features) else "",
                row=_row, col=_col,
            )
            graphx.update_yaxes(
                showticklabels=_col == 1,
                title_text=_y_feature if _col == 1 else "",
                row=_row, col=_col,
            )
    graphx
    return


@app.cell
def _(go, housingX, housingy, make_subplots):
    def housing_scatter_matrix(data, title):
        features = data.columns
        plot_data = data[::10]
        fig = make_subplots(
            rows=len(features),
            cols=len(features),
            horizontal_spacing=0.025,
            vertical_spacing=0.025,
        )

        for row, y_feature in enumerate(features, start=1):
            for col, x_feature in enumerate(features, start=1):
                if row == col:
                    trace = go.Histogram(
                        x=data[x_feature].to_numpy(),
                        nbinsx=50,
                        marker={"color": "#BACABA", "line": {"color": "black", "width": 1}},
                        showlegend=False,
                    )
                else:
                    trace = go.Scattergl(
                        x=plot_data[x_feature].to_numpy(),
                        y=plot_data[y_feature].to_numpy(),
                        mode="markers",
                        marker={"color": "grey", "size": 3, "opacity": 0.35},
                        showlegend=False,
                    )
                fig.add_trace(trace, row=row, col=col)
                fig.update_xaxes(
                    showticklabels=row == len(features),
                    title_text=x_feature if row == len(features) else "",
                    row=row, col=col,
                )
                fig.update_yaxes(
                    showticklabels=col == 1,
                    title_text=y_feature if col == 1 else "",
                    row=row, col=col,
                )

        fig.update_layout(title=title, height=1200, width=1200)
        return fig

    housingxy = housingX.hstack(housingy.to_frame())
    graphxy = housing_scatter_matrix(housingxy, "Housing features and target relationships")
    graphxy

    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data preparation
    Next, we'll split the data into training and test sets using the scikit-learn train_test_split function
    """)
    return


@app.cell
def _(housingX, housingy):
    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(housingX,housingy, test_size=0.2, random_state=17)
    return X_test, X_train, y_test, y_train


@app.cell
def _(X_train):
    X_train   # view with marimo dataframe tool
    return


@app.cell
def _(X_test):
    X_test   # view with marimo dataframe tool
    return


@app.cell
def _(y_train):
    y_train   # view with marimo dataframe tool
    return


@app.cell
def _(y_test):
    y_test  
    return


@app.cell
def _(X_test):
    X_test   # view with marimo dataframe tool
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Next, we'll set up XGBoost to perform a prediction using regression.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## XGBoost model settings and model training
    """)
    return


@app.cell
def _(X_test, X_train, y_test, y_train):
    import xgboost as xgb
    from sklearn.metrics import r2_score
    from sklearn.metrics import mean_squared_error

    housevalue_regressor = xgb.XGBRegressor()

    housevalue_regressor.fit(
        X_train.to_numpy(),
        y_train.to_numpy(),
        eval_set=[
            (X_test.to_numpy(), y_test.to_numpy()),
            (X_train.to_numpy(), y_train.to_numpy()),
        ],
    )
    return housevalue_regressor, mean_squared_error, r2_score


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Making a prediction using XGBoost
    Now our model is trained, and we can use it to classify irises based on their measurements. Let's test out how well it does on our test dataset. We use the predict method and pass it the X_test data.
    """)
    return


@app.cell
def _(X_test, housevalue_regressor):
    y_score = housevalue_regressor.predict(X_test.to_numpy())
    return (y_score,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Use the model with example data not in the test or training set (inference).
    """)
    return


@app.cell
def _(housevalue_regressor, np):
    X_example = np.array([12.5,10,9,3,4000,3,33.98,-118.45])
    X_example = X_example.reshape(1,8)
    y_example = housevalue_regressor.predict(X_example)
    print(y_example)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    That's all we need to do to use the model.
    Now, we look at how well the model is working.
    """)
    return


@app.cell
def _(r2_score, y_score, y_test):
    predicter_r2 = r2_score(y_true=y_test.to_numpy(), y_pred=y_score)
    print(predicter_r2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    To do RMSE we take the square root of the mean_squared_error.
    """)
    return


@app.cell
def _(mean_squared_error, np, y_score, y_test):
    predicter_rmse = mean_squared_error(
        y_true=y_test.to_numpy(),
        y_pred=y_score,
    )
    predicter_rmse = np.sqrt(predicter_rmse)
    print (predicter_rmse)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Our R2 is pretty good and the RMSE is middle of the range (lower is better). Let's plot the modeled values, the actuals and the residuals.
    """)
    return


@app.cell
def _(go, np, y_score, y_test):
    actual = y_test.to_numpy()
    slope, intercept = np.polyfit(actual, y_score, 1)
    line_x = np.array([actual.min(), actual.max()])
    line_y = slope * line_x + intercept

    modeled_actual = go.Figure()
    modeled_actual.add_trace(
        go.Scatter(
            x=actual,
            y=y_score,
            mode="markers",
            marker={"color": "grey", "opacity": 0.5},
            name="Predictions",
        )
    )
    modeled_actual.add_trace(
        go.Scatter(
            x=line_x,
            y=line_y,
            mode="lines",
            line={"color": "black"},
            name="Trend",
        )
    )
    modeled_actual.update_layout(
        title="Modeled values versus actual values",
        xaxis_title="Actual housing value",
        yaxis_title="Predicted housing value",
        height=600,
        width=600,
    )
    modeled_actual
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    To wrap this up, let's calculate and plot the residuals
    """)
    return


@app.cell
def _(pl, y_score, y_test):
    residuals = pl.DataFrame({"MedHouseVal": y_test.to_numpy() - y_score})
    print (residuals)
    return (residuals,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Visualize the residuals. First combine X_test and the residuals into one dataframe, then plot the residuals against each x parameter in a row of eight x-y scatter plots.
    """)
    return


@app.cell
def _(X_test, residuals):
    X_testResiduals = X_test.hstack(residuals)
    return (X_testResiduals,)


@app.cell
def _(X_testResiduals):
    X_testResiduals.head()
    return


@app.cell
def _(X_test, X_testResiduals, go, make_subplots):
    residual_fig = make_subplots(
        rows=2,
        cols=4,
        subplot_titles=X_test.columns,
        horizontal_spacing=0.02,
    )
    _residual_values = X_testResiduals["MedHouseVal"].to_numpy()

    for _index, _feature_name in enumerate(X_test.columns):
        residual_fig.add_trace(
            go.Scatter(
                x=X_testResiduals[_feature_name].to_numpy(),
                y=_residual_values,
                mode="markers",
                marker={"color": "grey", "opacity": 0.5},
                showlegend=False,
            ),
            row=_index // 4 + 1,
            col=_index % 4 + 1,
        )

    residual_fig.update_layout(
        title="Residuals by housing feature",
        height=800,
        width=1200,
    )
    residual_fig
    return


@app.cell
def _(X_testResiduals, go, make_subplots):
    _residual_values = X_testResiduals["MedHouseVal"].to_numpy()
    _feature_names = [
        "MedInc",
        "HouseAge",
        "AveRooms",
        "AveBedrms",
        "Population",
        "AveOccup",
        "Latitude",
        "Longitude",
    ]
    residual_grid = make_subplots(
        rows=2,
        cols=4,
        subplot_titles=_feature_names,
        shared_yaxes=True,
    )
    for _index, _feature_name in enumerate(_feature_names):
        row = _index // 4 + 1
        col = _index % 4 + 1
        residual_grid.add_trace(
            go.Scatter(
                x=X_testResiduals[_feature_name].to_numpy(),
                y=_residual_values,
                mode="markers",
                marker={"color": "grey", "opacity": 0.5},
                showlegend=False,
            ),
            row=row,
            col=col,
        )
    residual_grid.update_layout(
        title="Residuals by housing feature",
        height=800,
        width=1200,
    )
    residual_grid
    return


if __name__ == "__main__":
    app.run()
