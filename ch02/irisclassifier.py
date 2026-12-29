# /// script
# dependencies = [
#     "marimo>=0.26.1",
#     "numpy==2.5.5",
#     "pandas==3.1.2",
#     "plotly==7.2.0",
#     "polars==2.2.0",
#     "pyarrow==26.0.1",
#     "scikit-learn==1.10.0",
#     "xgboost==3.4.1",
# ]
# ///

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
    # Chapter 2
    ## XGBoost Quick Start Guide with Iris data Case Study
    This notebook is a companion to the book _XGBoost for Regression Predictive Modeling and Time Series Analysis_.
    This chapter is a quick start guide designed to give you hands-on experience using XGBoost in Python and get you started. We will present source code and walk you through the steps of ingesting data, training a model, and making a prediction.

    ## Iris data classifier
    In the case of the iris dataset we have numeric measurements of iris flower characteristics and a column with the type of iris these data are from. We will train a model to classify the type of iris flower based on the measurements of the petals and sepals.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Setting up the python environment and ingesting the iris dataset
    """)
    return


@app.cell
def _():
    # ----------------------------------------
    # filename irisclassifier.ipynb
    # purpose classify iris flowers by species based on measurements of the sepal and petal
    # author Joyce Weiner
    # converted from Jupyter to Marimo with polars, plotly by Mike Purtell
    # ----------------------------------------

    import polars as pl
    import numpy as np
    import plotly.express as px
    import plotly.io as pio
    import sklearn

    pio.templates.default = 'simple_white'
    pio.defaults.default_width = 800
    pio.defaults.default_height = 300
    px.defaults.template = 'simple_white'
    px.defaults.width = 800
    px.defaults.height = 300

    return np, pl, px


@app.cell
def _():
    # load the iris data set from scikit-learn
    from sklearn import datasets

    irisarray = datasets.load_iris()
    return (irisarray,)


@app.cell
def _(irisarray):
    print(irisarray)
    return


@app.cell
def _(irisarray, pl):
    # bring the array into a Polars dataframe and label the headers
    # have to concatenate the data and the target -- which is already converted from words to numbers
    feature_columns = irisarray["feature_names"]
    irisdata = pl.DataFrame(
        irisarray["data"],
        schema=feature_columns,
    ).with_columns(
        pl.Series("Species", irisarray["target"]),
        pl.Series(
            "Species name",
            irisarray["target_names"][irisarray["target"]],
        ),
    )
    return feature_columns, irisdata


@app.cell
def _(irisdata):
    irisdata.head()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Exploring the dataset by making graphs
    Next, we want to take a look at the dataset to check for missing data or other problems. To do this we'll make some plots using Plotly Express.
    First, we want to check that there are an even number of observations for each of the three species type. We do this by making a bar graph.
    I'm setting the color palette to "Greys" so that the output on your screen matches what's printed in the book. While color is fun, it also districts the viewer from the data. According to Edward Tufte, a leading expert in data visualization, we should stive to show the data "above all else" when making graphs.
    """)
    return


@app.cell
def _(irisarray, irisdata, px):
    px.histogram(
        irisdata,
        x="Species name",
        color="Species name",
        category_orders={"Species name": irisarray["target_names"].tolist()},
        color_discrete_sequence=['#BACABA'],
        title="Iris species counts",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Next, we want to look at each parameter, comparing between the species. To do this we'll build a grid of four box plots.
    """)
    return


@app.cell
def _(feature_columns, irisarray, irisdata, px):
    _iris_measurements = irisdata.unpivot(
        on=feature_columns,
        index="Species name",
        variable_name="Measurement",
        value_name="Measurement (cm)",
    )
    px.box(
        _iris_measurements,
        x="Species name",
        y="Measurement (cm)",
        color="Species name",
        facet_col="Measurement",
        facet_col_wrap=2,
        category_orders={
            "Species name": irisarray["target_names"].tolist(),
            "Measurement": feature_columns,
        },
        title="Iris measurements by species",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Looking for relationships with x-y plots
    Now, we want to see how the data relate to eachother by making some x-y plots. Plotly Express makes this easy with a scatter matrix.
    """)
    return


@app.cell
def _(feature_columns, irisarray, irisdata, px):
    px.scatter_matrix(
        irisdata,
        dimensions=feature_columns,
        color="Species name",
        category_orders={"Species name": irisarray["target_names"].tolist()},
        title="Iris measurements by species",
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Data preparation
    Next, we'll split the data into training and test sets using the scikit-learn train_test_split function
    """)
    return


@app.cell
def _(irisdata):
    from sklearn.model_selection import train_test_split

    training_data, testing_data = train_test_split(irisdata, test_size=0.2, random_state=17)
    return testing_data, training_data


@app.cell
def _(training_data):
    training_data  # show dataframe with marimo dataframe explorer
    return


app._unparsable_cell(
    r"""
    testing_data   show dataframe with marimo dataframe explorer
    """,
    name="_"
)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Next, we'll set up XGBoost to perform classification using the measurement columns sepal length, sepal width, petal length and petal width as inputs or Xs and set the species as the output or y.
    """)
    return


@app.cell
def _(training_data):
    X_train= training_data [[
        'sepal length (cm)','sepal width (cm)',
        'petal length (cm)','petal width (cm)'
    ]]

    X_train    # show dataframe with marimo dataframe explorer
    return (X_train,)


@app.cell
def _(training_data):
    y_train = training_data[['Species']]

    y_train # show dataframe with marimo dataframe explorer
    return (y_train,)


@app.cell
def _(testing_data):
    X_test= testing_data [[
        'sepal length (cm)','sepal width (cm)',
        'petal length (cm)','petal width (cm)'
    ]]
    y_test= testing_data [['Species']]
    return X_test, y_test


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## XGBoost model settings and model training
    """)
    return


@app.cell
def _(X_test, X_train, y_test, y_train):
    import xgboost as xgb
    from sklearn.metrics import confusion_matrix
    from sklearn.metrics import classification_report

    iris_classifier = xgb.XGBClassifier(eval_metric="auc")

    iris_classifier.fit(
        X_train, y_train.to_numpy().ravel(),
        eval_set=[
            (X_test, y_test.to_numpy().ravel()),
            (X_train, y_train.to_numpy().ravel()),
        ],
    )
    return classification_report, confusion_matrix, iris_classifier


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Making a prediction using XGBoost
    Now our model is trained, and we can use it to classify irises based on their measurements. Let's test out how well it does on our test dataset. We use the predict method and pass it the X_test data.
    """)
    return


@app.cell
def _(X_test, iris_classifier):
    y_score = iris_classifier.predict(X_test)
    y_score
    return (y_score,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Use the model with example data not in the test or training set (inference). Say for example we've measured an iris and it has sepal length of 4.5 cm, sepal width of 3.0 cm, petal length of 1.5 cm, and petal width of 0.25 cm. Which type of iris is it?
    """)
    return


@app.cell
def _(iris_classifier, np):
    X_example = np.array([4.5, 3.0, 1.5, 0.25])
    X_example = X_example.reshape(1,4)
    y_example = iris_classifier.predict(X_example)
    print(y_example)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    That's all we need to do to use the model.
    Now, we look at how well the model is working. Does it correctly classify irises?
    """)
    return


@app.cell
def _(classification_report, y_score, y_test):
    print(classification_report(y_test,y_score))
    return


@app.cell
def _(confusion_matrix, irisarray, px, y_score, y_test):
    conf = confusion_matrix(y_test, y_score)
    print("Confusion matrix\n", conf)

    px.imshow(
        conf,
        x=irisarray["target_names"],
        y=irisarray["target_names"],
        text_auto=True,
        color_continuous_scale="Greys",
        labels={
            "x": "Predicted species",
            "y": "Actual species",
            "color": "Count",
        },
        title="Iris classification confusion matrix",
    )
    return


if __name__ == "__main__":
    app.run()
