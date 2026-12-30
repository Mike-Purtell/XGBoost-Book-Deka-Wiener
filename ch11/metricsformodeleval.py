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
    # Chapter 11
    ## Metrics for model evaluations and comparisons
    This notebook is a companion to the book _XGBoost for Regression Predictive Modeling and Time Series Analysis_.
    This chapter examines differnet metrics for evaluating model performance.
    """)
    return


@app.cell
def _():
    # ----------------------------------------
    # filename metricsformodeleval.ipynb
    # purpose use metrics to evaluate model
    # performance
    # author Joyce Weiner
    # Updated by - Partha Deka
    # revision 1.1
    # revision history 1.0 - initial script
    # 1.1 - compared XGBoost with the scikit-learn API
    #       to the native Python API
    # ----------------------------------------
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Comparing the scikit-learn and Python APIs for XGBoost
    """)
    return


@app.cell
def _():
    import os
    import polars as pl
    import plotly.express as px
    import plotly.graph_objects as go
    import plotly.io as pio
    import xgboost as xgb
    from sklearn.model_selection import train_test_split
    from sklearn.datasets import fetch_california_housing

    pio.templates.default = "simple_white"
    pio.defaults.default_width = 800
    pio.defaults.default_height = 350
    px.defaults.template = "simple_white"
    px.defaults.width = 800
    px.defaults.height = 350

    # Set proxy environment variables (replace with your actual proxy URL and port)
    # os.environ["http_proxy"] = "http://proxy-chain.intel.com:911"
    # os.environ["https_proxy"] = "https://proxy-chain.intel.com:912"

    # load the dataset and split the data
    housingX, housingy = fetch_california_housing(return_X_y=True, as_frame=False)
    feature_names = fetch_california_housing().feature_names
    housingX = pl.DataFrame(housingX, schema=feature_names)
    housingy = pl.Series("MedHouseVal", housingy)

    X_train, X_test, y_train, y_test = train_test_split(
        housingX,
        housingy,
        test_size=0.2,
        random_state=17,
    )
    return X_test, X_train, go, pl, px, xgb, y_test, y_train


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Use scikit-learn API for XGBoost to train a model and make a prediction
    """)
    return


@app.cell
def _(X_test, X_train, xgb, y_train):
    sklearn_model = xgb.XGBRegressor(objective="reg:squarederror", max_depth=3, learning_rate=0.1, n_estimators=100)

    # Train the model
    sklearn_model.fit(X_train, y_train)

    # Make predictions
    sklearn_preds = sklearn_model.predict(X_test)
    return (sklearn_preds,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Use the native Python API in XGBoost to train a model and make a prediction
    """)
    return


@app.cell
def _(X_test, X_train, xgb, y_test, y_train):
    dtrain = xgb.DMatrix(X_train.to_numpy(), label=y_train.to_numpy())
    dtest = xgb.DMatrix(X_test.to_numpy(), label=y_test.to_numpy())
    return dtest, dtrain


@app.cell
def _():
    params = {
        "objective": "reg:squarederror",
        "max_depth": 3,
        "learning_rate": 0.1,
    }
    return (params,)


@app.cell
def _(dtrain, params, xgb):
    xgbapi_model = xgb.train(params, dtrain, num_boost_round=100)
    return (xgbapi_model,)


@app.cell
def _(dtest, xgbapi_model):
    xgbapi_preds = xgbapi_model.predict(dtest)
    return (xgbapi_preds,)


@app.cell
def _(pl, px, sklearn_preds, xgbapi_preds):
    prediction_data = pl.DataFrame(
        {
            "Scikit-learn Predictions": sklearn_preds,
            "XGBoost API Predictions": xgbapi_preds,
        }
    )
    _fig = px.scatter(
        prediction_data,
        x="Scikit-learn Predictions",
        y="XGBoost API Predictions",
        title="Scatter Plot of Predictions: Scikit-learn vs XGBoost API",
        opacity=0.5,
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Binary classifier metrics: precision, recall, and F1 score
    """)
    return


@app.cell
def _():
    y_pred = [0,0,0,0,0,0,0,1,1,1,0,1,1,1,1,1,1,1,1,1] 
    y_true = [0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1]
    return y_pred, y_true


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Calculate accuracy
    """)
    return


@app.cell
def _(y_pred, y_true):
    from sklearn.metrics import accuracy_score
    accuracy = accuracy_score(y_true, y_pred)
    print("Accuracy = ", accuracy)
    return (accuracy_score,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Calculate precision and recall
    """)
    return


@app.cell
def _(y_pred, y_true):
    from sklearn.metrics import precision_score, recall_score, f1_score
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)

    print("Precision = ", precision)
    print("Recall = ", recall)
    return f1_score, precision_score, recall_score


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Calculate F<sub>1</sub> score
    """)
    return


@app.cell
def _(f1_score, y_pred, y_true):
    f1 = f1_score(y_true, y_pred)
    print(f"F1 Score = {f1:.3f}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Calculate accuracy, precision, recall, and F1 score for a model with imbalanced data (few defects):
    """)
    return


@app.cell
def _(accuracy_score, f1_score, precision_score, px, recall_score):
    from sklearn.metrics import confusion_matrix
    y_true_imbalanced = [0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    y_pred_imbalanced = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    accuracy_imbalanced = accuracy_score(y_true_imbalanced, y_pred_imbalanced)
    precision_imbalanced = precision_score(y_true_imbalanced, y_pred_imbalanced)
    recall_imbalanced = recall_score(y_true_imbalanced, y_pred_imbalanced)
    f1_imbalanced = f1_score(y_true_imbalanced, y_pred_imbalanced)
    print("Accuracy, precision, recall, F1 score for imbalanced classifier")
    print(f"Accuracy = {accuracy_imbalanced:.3f}")
    print(f"Precision = {precision_imbalanced:.3f}")
    print(f"Recall = {recall_imbalanced:.3f}")
    print(f"F1 Score = {f1_imbalanced:.3f}")
    cm = confusion_matrix(y_true_imbalanced, y_pred_imbalanced)
    _fig = px.imshow(
        cm,
        labels={"x": "Predicted Class", "y": "True Class", "color": "Count"},
        x=["No Defect", "Defect"],
        y=["No Defect", "Defect"],
        text_auto=True,
        color_continuous_scale="Greens",
        title="Confusion Matrix for<br>Imbalanced Defect Classification",
    )
    _fig
    return (confusion_matrix,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Calculate accuracy, precision, recall, and F1 score for a model with imbalanced data (mostly defects):
    """)
    return


@app.cell
def _(
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    px,
    recall_score,
):
    y_true_defects = [1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    y_pred_defects = [1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    accuracy_defects = accuracy_score(y_true_defects, y_pred_defects)
    precision_defects = precision_score(y_true_defects, y_pred_defects)
    recall_defects = recall_score(y_true_defects, y_pred_defects)
    f1_defects = f1_score(y_true_defects, y_pred_defects)
    print("Accuracy, precision, recall, F1 score for defect classifier")
    print(f"Accuracy = {accuracy_defects:.3f}")
    print(f"Precision = {precision_defects:.3f}")
    print(f"Recall = {recall_defects:.3f}")
    print(f"F1 Score = {f1_defects:.3f}")
    cm_1 = confusion_matrix(y_true_defects, y_pred_defects)
    _fig = px.imshow(
        cm_1,
        labels={"x": "Predicted Class", "y": "True Class", "color": "Count"},
        x=["No Defect", "Defect"],
        y=["No Defect", "Defect"],
        text_auto=True,
        color_continuous_scale="Greens",
        title="Confusion Matrix for<br>Defect Classification",
    )
    _fig
    return (cm_1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Graphical analysis of binary classification ROC-AUC curves and confusion matrix
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### ROC-AUC Curve
    """)
    return


@app.cell
def _(go, pl, px, y_pred, y_true):
    from sklearn.metrics import roc_curve

    false_positive_rate, true_positive_rate, _ = roc_curve(y_true, y_pred)
    roc_data = pl.DataFrame(
        {
            "False Positive Rate": false_positive_rate,
            "True Positive Rate": true_positive_rate,
        }
    )
    _fig = px.line(
        roc_data,
        x="False Positive Rate",
        y="True Positive Rate",
        title="ROC-AUC Curve",
        markers=True,
    )
    _fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line={"dash": "dash", "color": "gray"},
            name="Random classifier",
            showlegend=True,
        )
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Confusion matrix
    """)
    return


@app.cell
def _(cm_1, px):
    _fig = px.imshow(
        cm_1,
        labels={"x": "Predicted Class", "y": "True Class", "color": "Count"},
        x=["No Defect", "Defect"],
        y=["No Defect", "Defect"],
        text_auto=True,
        color_continuous_scale="Greens",
        title="Confusion Matrix for<br>Defect Classification",
    )
    _fig
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Multi-class classifier metrics: Micro and Macro Averages
    """)
    return


@app.cell
def _(confusion_matrix, px):
    grades = ["Excellent", "Good", "Fair", "Poor"]
    y_true_tomatoes = [1, 1, 1, 1, 2, 2, 2, 2, 2, 3, 3, 3, 4, 4, 4, 4]
    y_pred_tomatoes = [2, 1, 3, 1, 2, 2, 2, 3, 4, 3, 4, 2, 4, 4, 3, 4]
    cm_2 = confusion_matrix(y_true_tomatoes, y_pred_tomatoes)
    _fig = px.imshow(
        cm_2,
        labels={"x": "Predicted Grade", "y": "True Grade", "color": "Count"},
        x=grades,
        y=grades,
        text_auto=True,
        color_continuous_scale="Greens",
        title="Confusion Matrix for<br>Tomato Grades Classification",
    )
    _fig
    return grades, y_pred_tomatoes, y_true_tomatoes


@app.cell
def _(grades, y_pred_tomatoes, y_true_tomatoes):
    from sklearn.metrics import classification_report

    print(classification_report(y_true_tomatoes, y_pred_tomatoes, target_names=grades))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Measure the time it takes for execution of a block of code
    """)
    return


@app.cell
def _():
    import time
    start_time = time.perf_counter()

    # replace this for loop with what you want to measure
    for i in range(10):
        print(i)

    end_time = time.perf_counter()

    elapsed_time = end_time - start_time
    print(f"The code executed in {1e6*elapsed_time:.5f} microseconds")
    return


if __name__ == "__main__":
    app.run()
