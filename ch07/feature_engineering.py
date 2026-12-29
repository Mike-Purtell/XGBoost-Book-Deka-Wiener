# dependencies = ["joblib", "numpy", "plotly", "polars", "scikit-learn", "scipy"]

import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    # Author: Partha Deka
    # Version: 1.0
    # Date: 2024-03-03
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Chapter 7
    ### Fearture Engineering with the Housing Price Dataset
    This notebook is a companion to the book XGBoost for Regression Predictive Modeling and Time Series Analysis. This chapter is a hands on guide for feature enineering designed to give you experience with exploratory data anslysis and different feature engineering techniques

    ### Citing some the sources I took some inspiration from

    - [Comprehensive data exploration with Python](https://www.kaggle.com/pmarcelino/comprehensive-data-exploration-with-python) - Kaggle kernel
    - [kaggle Houysing price prediction](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/) - Kaggle kernel
    - [Deploying Machine Learnin models](https://intel.udemy.com/organization/search/?src=ukw&q=Deploying+machine+learning+models) - Online Course
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Feature Engineering with the housing Price dataset

    The house price data is available here -[housing_price_data](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)

    #### Citation for this dataset: `Dean De Cock(2011) Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project, Journal of Statistics Education, 19:3, DOI: 10.1080/10691898.2011.11889627. `

    - importing dependencies
    - loading the data into `polars`
    """)
    return


@app.cell
def _():
    import polars as pl
    import polars.selectors as cs
    import numpy as np
    import plotly.express as px
    import plotly.graph_objects as go
    import plotly.io as pio
    from plotly.subplots import make_subplots
    import scipy.stats as stats
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler
    import joblib

    pio.templates.default = "simple_white"
    px.defaults.width = 600
    px.defaults.height = 400
    return MinMaxScaler, make_subplots, np, pl, px, train_test_split


@app.cell
def _(mo, pl):
    # load dataset
    data = (
        pl.read_csv(
            'house_pricing.csv',
            infer_schema_length=None,
            null_values='NA',
            schema_overrides={
                'LotFrontage': pl.Float32,
                '1stFlrSF': pl.Float32,
                'GrLivArea': pl.Float32,
                'LotArea': pl.Float32,
                'MasVnrArea': pl.String,
                'GarageYrBlt': pl.String,
            },
        )
        .with_columns(
            pl.col([
                'MSSubClass', 'OverallQual', 'OverallCond', 'BsmtFullBath',
                'BsmtHalfBath', 'FullBath', 'HalfBath', 'BedroomAbvGr',
                'KitchenAbvGr', 'TotRmsAbvGrd', 'Fireplaces', 'GarageCars',
                'MoSold',
            ]).cast(pl.UInt8),
            pl.col([
                'Id', 'YearBuilt', 'YearRemodAdd', 'BsmtFinSF1',
                'BsmtFinSF2', 'BsmtUnfSF', 'TotalBsmtSF',
                '2ndFlrSF', 'LowQualFinSF', 'GarageArea',
                'WoodDeckSF', 'OpenPorchSF', 'EnclosedPorch', '3SsnPorch',
                'ScreenPorch', 'PoolArea', 'MiscVal', 'YrSold',
            ]).cast(pl.UInt16),
            pl.col(['MasVnrArea', 'GarageYrBlt'])
            .str.strip_chars()
            .str.replace(r'\.0+$', '')
            .cast(pl.UInt16),
            pl.col('SalePrice').cast(pl.UInt32),
        )
        # use floats where mean imputation used for missing values
        .with_columns(   
            pl.col([
                "MasVnrArea","GarageYrBlt"
            ]).cast(pl.Float32)
        )
    )
    mo.ui.table(data,max_columns=None)
    return (data,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # First & Foremost: `Separate dataset into train and test`

    It is critical to separate our data intro training and testing set at the beginning. While engineering features some of the techniques learn the parameters from the data, its import to learn the parameters from the train set only, if we learn from the whole dataset then we are leaking informastion from the train dataset to the test

    Some of the feature engineering techniques we will learn from the train set are below

    - mean
    - mode
    - category frequency
    - and category to number mappings
    """)
    return


@app.cell
def _(data, np, pl, train_test_split):
    # Separating the dataset into train and test set, we will keep a randomseed so that we can reproduce the exact same train test set

    # data.drop(["Id", "SalePrice"] --> Variables to predict the target
    # data["SalePrice"]  ---> target
    # test_size=0.1 --> percetange data allocate for Test
    # random_state=0  --> randomseed for reproducing the train and test dataset

    # train_idx contains the indices for the training set
    # test_idx contains the indices for the test set
    train_idx, test_idx = train_test_split(
        np.arange(data.height),
        test_size=0.1,
        random_state=0,
    )
    # polars .gather() method gathers rows based on the indices provided
    # X_train_1 and X_test_1: feature columns for training and testing
    # y_train_1 and y_test_1: target column for training and testing
    drop_cols = ['Id', 'SalePrice']
    X_train_1 = data.select(pl.exclude(drop_cols)).gather(train_idx)
    X_test_1 = data.select(pl.exclude(drop_cols)).gather(test_idx)
    y_train_1 = data['SalePrice'].gather(train_idx)
    y_test_1 = data['SalePrice'].gather(test_idx)

    print(X_train_1.shape, X_test_1.shape)
    return X_test_1, X_train_1, y_test_1, y_train_1


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Performing feature Engineering

    Some of the feature engineering techinques dicussed below will handle the following :

    - Missing values
    - Temporal variables
    - putting variables in `similar scale`
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Handling `Missing values` for `categorical variables`

    We will perform the following steps
    - Replace missing variable with the string "missing" for those variables with a lot of missing data
    - Replace missing values with the most frequent category for those variables with few missing observations
    """)
    return


@app.cell
def _(X_test_1, X_train_1, data, pl):
    # identifying the catagorical variables 

    vars_cat = [var for var in data.columns if data[var].dtype in (pl.String, pl.Categorical, pl.Object)]

    # We will add the variable MSSubClass to the list of catagorical variables. Please find the definition of 
    # variable in the data_description.txt available in the kaggle website (https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data?select=data_description.txt)


    # MSSubClass: Identifies the type of dwelling involved in the sale.	

    #         20	1-STORY 1946 & NEWER ALL STYLES
    #         30	1-STORY 1945 & OLDER
    #         40	1-STORY W/FINISHED ATTIC ALL AGES
    #         45	1-1/2 STORY - UNFINISHED ALL AGES
    #         50	1-1/2 STORY FINISHED ALL AGES
    #         60	2-STORY 1946 & NEWER
    #         70	2-STORY 1945 & OLDER
    #         75	2-1/2 STORY ALL AGES
    #         80	SPLIT OR MULTI-LEVEL
    #         85	SPLIT FOYER
    #         90	DUPLEX - ALL STYLES AND AGES
    #        120	1-STORY PUD (Planned Unit Development) - 1946 & NEWER
    #        150	1-1/2 STORY PUD - ALL AGES
    #        160	2-STORY PUD - 1946 & NEWER
    #        180	PUD - MULTILEVEL - INCL SPLIT LEV/FOYER
    #        190	2 FAMILY CONVERSION - ALL STYLES AND AGES


    vars_cat = vars_cat + ["MSSubClass"]

    # casting all categorical variables as object type
    X_train_2 = (
        X_train_1
        .with_columns(pl.col(vars_cat)
            .cast(pl.String)
        )
    )
    X_test_2 = (
        X_test_1
        .with_columns(pl.col(vars_cat)
            .cast(pl.String)
        )
    )

    # number of categorical variables
    len(vars_cat)
    print("Number of categorical variables:", len(vars_cat))
    print("Categorical variables:", vars_cat)
    X_train_2
    return X_test_2, X_train_2, vars_cat


@app.cell
def _(X_train_2, pl, vars_cat):
    #categorical variables that contain missing values

    cat_vars_with_na = [
        var
        for var in vars_cat
        if X_train_2.select(pl.col(var).is_null().sum()).item() > 0
    ]

    # cat_vars_with_na = [
    #     var
    #     for var in vars_cat
    #     if X_train_2.select(pl.col(var).is_null().sum()).item() > 0
    # ]


    # percentage of missing for each of these variables
    missing_pct = sorted(
        [
            (var, X_train_2.select(pl.col(var).is_null().mean()).item())
            for var in cat_vars_with_na
        ],
        key=lambda item: item[1],
        reverse=True,
    )
    print(cat_vars_with_na)
    print(missing_pct)
    return (cat_vars_with_na,)


@app.cell
def _(X_train_2, cat_vars_with_na):
    # variables with missing value to replace with string missing -- we are keeping 10 % as the threshold
    for_missing_string = [
        var 
        for var in cat_vars_with_na 
        if X_train_2[var].is_null().mean() > 0.1
    ]
    for_missing_string
    return (for_missing_string,)


@app.cell
def _(X_test_2, X_train_2, for_missing_string, pl):
    # replace missing values with 'missing' string

    X_train_3 = (
        X_train_2
        .with_columns(pl.col(for_missing_string)
            .fill_null('Missing')
        )
    )
    X_test_3 = (
        X_test_2
        .with_columns(pl.col(for_missing_string)
            .fill_null('Missing')
        )
    )
    return X_test_3, X_train_3


@app.cell
def _(X_train_3, cat_vars_with_na):
    # list cat_vars where missing values are less than 10 %
    # the missing values in these columns will be replaced with 
    # the most frequent category
    for_frequent_category = [
        var 
        for var in cat_vars_with_na 
        if X_train_3[var].is_null().mean() < 0.1
    ]
    return (for_frequent_category,)


@app.cell
def _(X_test_3, X_train_3, for_frequent_category, pl):
    # replace missing values with the most frequent category
    _train, _test = X_train_3, X_test_3
    for _var in for_frequent_category:
        mode = _train[_var].mode()[0]    # mode most frequent category 
        print(_var, mode)
        _train = (
            _train
            .with_columns(pl.col(_var)
                .fill_null(mode)
            )
        )
        _test = (
            _test
            .with_columns(pl.col(_var)
                .fill_null(mode)
            )
        )
    X_train_4, X_test_4 = _train, _test
    return X_test_4, X_train_4


@app.cell
def _(X_train_4, cat_vars_with_na):
    # check missing or null values in engineered features or 
    #variables in the train set

    {
        var: 
        X_train_4[var].is_null().sum() for var in cat_vars_with_na
    }
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Handling `Missing values` for `numerical variables`

    - first, creating a new binary indicator variable
    - second, replacing missing values with the mean value in the original variables
    """)
    return


@app.cell
def _(X_train_4, vars_cat):
    # now let's identify the numerical variables

    vars_num = [
        var 
        for var in X_train_4.columns 
        if var not in vars_cat and var != "SalePrice"
    ]

    # number of numerical variables
    len(vars_num)
    return (vars_num,)


@app.cell
def _(X_train_4, vars_num):
    # the numerical variables that contain missing values
    vars_num_na = [
        var 
        for var 
        in vars_num if X_train_4[var].is_null().sum() > 0
    ]

    # percentage of missing values per variable
    {
        var: 
        X_train_4[var].is_null().mean() 
        for var in vars_num_na
    }
    return (vars_num_na,)


@app.cell
def _(X_test_4, X_train_4, pl, vars_num_na):
    # creating binary variables and replacing null value 
    # with mean as described above
    _train, _test = X_train_4, X_test_4
    for _var in vars_num_na:
        mean_val = _train[_var].mean()
        _train = (
            _train
            .with_columns(pl.when(pl.col(_var).is_null())
                .then(pl.lit(1))
                .otherwise(pl.lit(0))
                .alias(_var + '_na'),
                pl.col(_var)
                .fill_null(mean_val),
            )
        )
        _test = (
            _test
            .with_columns(pl.when(pl.col(_var).is_null())
                .then(pl.lit(1))
                .otherwise(pl.lit(0))
                .alias(_var + '_na'),
                pl.col(_var)
                .fill_null(mean_val),
            )
        )
    X_train_5, X_test_5 = _train, _test
    X_train_5[vars_num_na]
    vars_num_na
    return X_test_5, X_train_5


@app.cell
def _(X_train_5, vars_num_na):
    # check if we have missing values any more in train set
    {var: X_train_5[var].is_null().sum() for var in vars_num_na}
    return


@app.cell
def _(X_test_5, vars_num_na):
    # check if we have missing values any more in test set
    {var: X_test_5[var].is_null().sum() for var in vars_num_na}
    return


@app.cell
def _(X_train_5):
    # lets check the binary indicator variables

    X_train_5[["LotFrontage_na", "MasVnrArea_na", "GarageYrBlt_na"]]# .head()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Handling `numerical varibles with some transformations`

    ### Performing `Log transform`

    We will perform log transformstion on the postive numerical variables for which the distribution is not normal( https://github.com/PacktPublishing/XGBoost-for-Regression-Predictive-Modeling-and-Time-Series-Analysis/blob/partha1/ch7/exploratory_data_analysis.ipynb)

    This will tranform these variables to be more Gaussian-like distribution. Please refer the data description to learn more on these variables - https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data?select=data_description.txt
    """)
    return


@app.function
def histogram_axis_range(column, name):
    values = column.drop_nulls().drop_nans()
    values = values.filter(values.is_finite())
    if values.is_empty():
        raise ValueError(f"No finite values to plot for {name}")

    q1 = values.quantile(0.25, interpolation='linear')
    q3 = values.quantile(0.75, interpolation='linear')
    iqr = q3 - q1
    inliers = values.filter(values.is_between(q1 - (3.5 * iqr), q3 + (3.5 * iqr)))
    x_min, x_max = inliers.min(), inliers.max()
    span = x_max - x_min
    padding = span * 0.02 if span else max(abs(x_min) * 0.02, abs(x_max) * 0.02)
    # print(f"{name}: q1={q1}, q3={q3}, padding={padding}")
    # print(f"{name}: x_min={x_min}, x_max={x_max}, padding={padding}")
    return x_min - padding, x_max + padding


@app.cell
def _(X_train_5, make_subplots, pl, px):
    var_for_log_trans = ['LotFrontage', '1stFlrSF', 'GrLivArea', 'LotArea']
    _n_bins=25
    _figure = make_subplots(
        rows=1,
        cols=4,
        shared_yaxes=True,
        subplot_titles=var_for_log_trans,
    )
    for _index, _column in enumerate(var_for_log_trans, start=1):
        _axis_min, _axis_max = histogram_axis_range(X_train_5[_column], _column)

        _histogram = px.histogram(
            X_train_5.select(pl.col(_column).drop_nulls()),
            x=_column,
            color_discrete_sequence=['#BACABA'],
        )
        _histogram.update_traces(
            bingroup=None, # let each subplot have it own bins
            xbins=dict(
                start=_axis_min,
                end=_axis_max,
                size=(_axis_max - _axis_min) / _n_bins,
            )
        )
        _figure.add_trace(_histogram.data[0], row=1, col=_index)
        _figure.update_xaxes(range=[_axis_min, _axis_max], row=1, col=_index)
    # _figure.update_layout(width=1000, height=300)
    _figure.update_layout(template='simple_white', width=1000, height=300)
    _figure.show()
    return (var_for_log_trans,)


@app.cell
def _(X_test_5, X_train_5, np, pl, var_for_log_trans):
    _train, _test = X_train_5, X_test_5
    for _var in var_for_log_trans:
        _train = (
            _train
            .with_columns(pl.Series('log_' + _var, np.log(_train[_var].to_numpy())))
        )
        _test = (
            _test
            .with_columns(pl.Series('log_' + _var, np.log(_test[_var].to_numpy())))
        )
    X_train_6, X_test_6 = _train, _test
    X_train_6
    return X_test_6, X_train_6


@app.cell
def _(X_train_6, make_subplots, px):
    log_trans = [
        'log_LotFrontage', 'log_1stFlrSF', 'log_GrLivArea', 'log_LotArea'
    ]
    _figure = make_subplots(
        rows=1,
        cols=4,
        shared_yaxes=True,
        subplot_titles=log_trans,
    )
    for _index, _column in enumerate(log_trans, start=1):
        _axis_min, _axis_max = histogram_axis_range(X_train_6[_column], _column)
        _histogram = px.histogram(
            X_train_6,
            x=_column,
            # nbins=15,
            color_discrete_sequence=['#BACABA'],
        )
        _histogram.update_traces(
            xbins=dict(
                start=_axis_min,
                end=_axis_max,
                size=(_axis_max - _axis_min) / 15,
            )
        )
        _figure.add_trace(_histogram.data[0], row=1, col=_index)
        _figure.update_xaxes(range=[_axis_min, _axis_max], row=1, col=_index)
    _figure.update_layout(template='simple_white', width=1000, height=300)
    _figure.show()
    return (log_trans,)


@app.cell
def _(X_train_6, log_trans):
    # check for missing values in these transformed variables in train set
    {var: X_train_6[var].is_null().sum() for var in log_trans}
    return


@app.cell
def _(X_test_6, log_trans):
    # check for missing values in these transformed variables in test set
    {var: X_test_6[var].is_null().sum() for var in log_trans}
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Apply Log scale on Target
    """)
    return


@app.cell
def _(np, y_test_1, y_train_1):
    y_train_log = np.log(y_train_1)
    y_test_log = np.log(y_test_1)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Handling `skewed variables by transforming into binary variables`

    As dicussed in the exploratory data analysis notebook, we will transform the skewed variables into binary variables.
    """)
    return


@app.cell
def _(X_train_6, px):
    skewed_vars = ['ScreenPorch', 'EnclosedPorch']
    for _column in skewed_vars:
        px.histogram(
            X_train_6,
            x=_column,
            nbins=15,
            color_discrete_sequence=['#BACABA'],
            template='simple_white',
            title=f'Histogram of {_column}',
        ).show()
    return (skewed_vars,)


@app.cell
def _(X_test_6, X_train_6, pl, skewed_vars):
    _train, _test = X_train_6, X_test_6
    for _var in skewed_vars:
        _train = (
            _train
            .with_columns(pl.when(pl.col(_var) == 0)
                .then(pl.lit(0))
                .otherwise(pl.lit(1))
                .alias('binary_' + _var)
            )
        )
        _test = (
            _test
            .with_columns(pl.when(pl.col(_var) == 0)
                .then(pl.lit(0))
                .otherwise(pl.lit(1))
                .alias('binary_' + _var)
            )
        )
    X_train_7, X_test_7 = _train, _test
    return X_test_7, X_train_7


@app.cell
def _(X_train_7, px):
    binary_trans = ['binary_ScreenPorch', 'binary_EnclosedPorch']
    for _column in binary_trans:
        px.histogram(
            X_train_7,
            x=_column,
            nbins=15,
            color_discrete_sequence=['#BACABA'],
            template='simple_white',
            title=f'Histogram of {_column}',
        ).show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Scaling features

    For most linear machine learning models (except decision tree based models) we need to scale features. Here we will perform min max scaling.
    Please read about Min max scaler here if you are not already familiar with it - https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html
    """)
    return


@app.cell
def _(X_train_7, vars_num):
    # work with the numberic columns only
    X_train_num = X_train_7[vars_num]
    X_train_num
    return (X_train_num,)


@app.cell
def _(X_test_7, vars_num):
    X_test_num = X_test_7[vars_num]
    X_test_num # .head()
    return (X_test_num,)


@app.cell
def _(MinMaxScaler):
    # set the scale from the sklearn library import at the beginning of this notebook
    set_scale = MinMaxScaler()
    return (set_scale,)


@app.cell
def _(X_train_num, set_scale):
    # fit it on the train dataset
    scaler = set_scale.fit(X_train_num.to_numpy())
    return (scaler,)


@app.cell
def _(X_test_num, X_train_num, pl, scaler):
    # now with this fit, transform both train and test dataset
    X_train_scale = pl.DataFrame(
        scaler.transform(X_train_num.to_numpy()),
        schema=X_train_num.columns,
    )
    X_test_scale = pl.DataFrame(
        scaler.transform(X_test_num.to_numpy()),
        schema=X_test_num.columns,
    )
    return (X_train_scale,)


@app.cell
def _(X_train_scale):
    X_train_scale # .head()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Handling `Temporal variables`

    As dicussed in the previous data exploration notebook there are three temporal variables:
    - GarageYrBlt: Year garage was built
    - YearBuilt: Original construction date
    - YearRemodAdd: Remodel date

    For these variables, we will capture the difference in time between these variables and the year in which the house was sold
    """)
    return


@app.function
def years_diff(df, var):
    return (
        df
        .with_columns((df['YrSold'] - df[var])
            .alias('YrSold_-_' + var)
        )
    )


@app.cell
def _(X_test_7, X_train_7):
    _train, _test = X_train_7, X_test_7
    for _var in ['YearBuilt', 'YearRemodAdd', 'GarageYrBlt']:
        _train = years_diff(_train, _var)
        _test = years_diff(_test, _var)
    X_train_diff, X_test_diff = _train, _test
    return X_test_diff, X_train_diff


@app.cell
def _(X_train_7, X_train_diff):
    print('Original table: ', *(X_train_7[row, col] for row in [0] for col in ['YrSold', 'YearBuilt', 'YearRemodAdd', 'GarageYrBlt']))
    print('Date difference: ', *(X_train_diff[0, col] for col in ['YrSold', 'YrSold_-_YearBuilt', 'YrSold_-_YearRemodAdd', 'YrSold_-_GarageYrBlt']))
    return


@app.cell
def _(X_test_diff, X_train_diff):
    # lets drop "YrSold" from both train and test set
    X_train_diff_dropped = X_train_diff.drop(['YrSold'])
    X_test_diff_dropped = X_test_diff.drop(['YrSold'])
    return (X_train_diff_dropped,)


@app.cell
def _(X_train_diff_dropped, mo):
    mo.ui.table(X_train_diff_dropped, max_columns=None)

    # X_train_diff_dropped # .glimpse()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Transforming `Categorical variables`

    We will apply order mappings according to order or related quality etc. Please refer data description here -https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data?select=data_description.txt
    """)
    return


@app.cell
def _(X_test_7, X_train_7, pl):
    # mappings string to numbers based on quality
    map_quality = {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5, 'Missing': 0, 'NA': 0}
    vars_qual = ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'HeatingQC', 'KitchenQual', 'FireplaceQu', 'GarageQual', 'GarageCond']
    _train, _test = X_train_7, X_test_7
    for _var in vars_qual:
        _train = (
            _train
            .with_columns(pl.col(_var)
                .replace(map_quality)
                .alias('map_' + _var)
            )
        )
        _test = (
            _test
            .with_columns(pl.col(_var)
                .replace(map_quality)
                .alias('map_' + _var)
            )
        )
    X_train_8, X_test_8 = _train, _test
    return X_test_8, X_train_8, vars_qual


@app.cell
def _(X_train_8, mo):
    mo.ui.table(X_train_8[[
        "ExterQual", 
        "map_ExterQual",
        "BsmtQual",
        "map_BsmtQual",
        "FireplaceQu",
        "map_FireplaceQu"
        ]], max_columns=None)
    return


@app.cell
def _(X_test_8, X_train_8, pl):
    map_exposure = {'No': 1, 'Mn': 2, 'Av': 3, 'Gd': 4}

    var_expose = 'BsmtExposure'

    X_train_9 = (
        X_train_8
        .with_columns(pl.col(var_expose)
            .replace(map_exposure)
            .alias('map_' + var_expose)
        )
    )
    X_test_9 = (
        X_test_8
        .with_columns(pl.col(var_expose)
            .replace(map_exposure)
            .alias('map_' + var_expose)
        )
    )
    return X_test_9, X_train_9, var_expose


@app.cell
def _(X_test_9, X_train_9, pl):
    map_finish = {'Missing': 0, 'NA': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6}
    vars_finish = ['BsmtFinType1', 'BsmtFinType2']
    _train, _test = X_train_9, X_test_9
    for _var in vars_finish:
        _train = (
            _train
            .with_columns(pl.col(_var)
                .replace(map_finish)
                .alias('map_' + _var)
            )
        )
        _test = (
            _test
            .with_columns(pl.col(_var)
                .replace(map_finish)
                .alias('map_' + _var)
            )
        )
    X_train_10, X_test_10 = _train, _test
    return X_test_10, X_train_10, vars_finish


@app.cell
def _(X_test_10, X_train_10, pl):
    map_garage = {'Missing': 0, 'NA': 0, 'Unf': 1, 'RFn': 2, 'Fin': 3}

    var_garage = 'GarageFinish'

    X_train_11 = (
        X_train_10
        .with_columns(pl.col(var_garage)
            .replace(map_garage)
            .alias('map_' + var_garage)
        )
    )
    X_test_11 = (
        X_test_10
        .with_columns(pl.col(var_garage)
            .replace(map_garage)
            .alias('map_' + var_garage)
        )
    )
    return X_test_11, X_train_11, var_garage


@app.cell
def _(X_test_11, X_train_11, pl):
    map_fence = {'Missing': 0, 'NA': 0, 'MnWw': 1, 'GdWo': 2, 'MnPrv': 3, 'GdPrv': 4}

    var_fence = 'Fence'

    X_train_12 = (
        X_train_11
        .with_columns(pl.col(var_fence)
            .replace(map_fence)
            .alias('map_' + var_fence)
        )
    )
    X_test_12 = (
        X_test_11
        .with_columns(pl.col(var_fence)
            .replace(map_fence)
            .alias('map_' + var_fence)
        )
    )
    return X_test_12, X_train_12, var_fence


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Identify rarelabels for rest of the categorical variables`

    All values of categorical variables that are shared by less than 1% of houses, well be replaced by the string "Rare".
    """)
    return


@app.cell
def _(var_expose, var_fence, var_garage, vars_cat, vars_finish, vars_qual):
    # make a list of all catergorical 

    vars_qual_all  = vars_qual + [var_expose] + vars_finish + [var_garage] + [var_fence]

    #rest of the variales
    cat_others = [ var for var in vars_cat if var not in vars_qual_all ]

    len(cat_others)
    return (cat_others,)


@app.function
# this function will find rare labels
def find_rare_labels(df, var, perc):
    import polars as pl
    # find the counts per catergorical value
    tmp_cat = (
        df
        .group_by(var)
        .len()
        .with_columns((pl.col('len') / df.height)
            .alias('fraction')
        )
    )

    # return categories that very rare
    return tmp_cat.filter(pl.col('fraction') < perc)[var].to_list()


@app.cell
def _(X_test_12, X_train_12, cat_others, pl):
    _train, _test = X_train_12, X_test_12
    for _var in cat_others:
        rare_arr = find_rare_labels(_train, _var, 0.01)
        print(_var, rare_arr)  # find the rare labels list
        print()
        _train = (
            _train
            .with_columns(pl.when(pl.col(_var).is_in(rare_arr))
                .then(pl.lit('Rare'))
                .otherwise(pl.col(_var))
                .alias('rare_' + _var)
            )
        )
        _test = (
            _test
            .with_columns(pl.when(pl.col(_var).is_in(rare_arr))
                .then(pl.lit('Rare'))
                .otherwise(pl.col(_var))
                .alias('rare_' + _var)
            )
        )
    X_train_13, X_test_13 = _train, _test
    return X_test_13, X_train_13


@app.cell
def _(X_train_13):
    rare_cat_others = [col for col in X_train_13.columns if col.startswith("rare_")]
    X_train_13[rare_cat_others].head()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Encoding Categorical variables

    Here, we will transform the strings values in to numbers. Here, we will keep it simple, we will capture the relationship between the label and the target

    In Chapter 8, we will have a comprehensive learning and handson eeperince with various categorical encoding techniques
    """)
    return


@app.cell
def _(pl):
    # function to assign integers to catergories order by mean salePrice low to high

    def impute_category(X_train, X_test, y_train, var, target):

        df_tmp = pl.concat([
            X_train,
            pl.DataFrame({'SalePrice': y_train.to_numpy()}),
        ], how='horizontal')

        #create the list of catgorical values for a variable sorted by the mean Sale Price less to high
        category_order = (
            df_tmp.group_by(var)
            .agg(pl.col(target).mean().alias('mean_target'))
            .sort('mean_target')[var]
            .to_list()
        )

        # create mapping for each category value to an integer in increasing order
        ordered_num_labels = {k: i for i, k in enumerate(category_order)}

        #e.g.: {k: i for i, k in enumerate(['a','b','c','d'])}
        # {'a': 0, 'b': 1, 'c': 2, 'd': 3}

        print(var, ordered_num_labels)
        print()

        # use the mapping asbe to replace categories
        X_train = (
            X_train
            .with_columns(pl.col(var)
                .replace(ordered_num_labels)
                .alias('encode_' + var)
            )
        )
        X_test = (
            X_test
            .with_columns(pl.col(var)
                .replace(ordered_num_labels)
                .alias('encode_' + var)
            )
        )
        return X_train, X_test

    return (impute_category,)


@app.cell
def _(X_test_13, X_train_13, cat_others, impute_category, y_train_1):
    _train, _test = X_train_13, X_test_13
    for _var in cat_others:
        _train, _test = impute_category(_train, _test, y_train_1, _var, 'SalePrice')
    X_train, X_test = _train, _test
    return X_test, X_train


@app.cell
def _(X_train):
    # check for null values in train set
    [var for var in X_train.columns if X_train[var].is_null().sum() > 0]
    return


@app.cell
def _(X_test):
    # check for null values in test  set
    [var for var in X_test.columns if X_test[var].is_null().sum() > 0]
    return


@app.cell
def _(X_train, np, pl, y_train_1):
    encode_columns = [col for col in X_train.columns if col.startswith('encode_')]
    df_tmp = pl.concat([
        X_train.select(encode_columns),
        pl.DataFrame({'SalePrice': np.log(y_train_1.to_numpy())}),
    ], how='horizontal')
    df_tmp.head()
    return (df_tmp,)


@app.cell
def _(cat_others, df_tmp, make_subplots, pl, px):
    #there are 30 variables in the list that have been encoded
    _x_vars = ['encode_' + _var for _var in cat_others]
    # encoded values are strings, so cast them to get a numeric x-axis
    _df = (
        df_tmp
        .with_columns(pl.col(_x_vars)
            .cast(pl.Int32)
        )
    )
    _n_cols = 5
    _n_rows = -(-len(_x_vars) // _n_cols)  # round up
    _figure = make_subplots(
        rows=_n_rows,
        cols=_n_cols,
        shared_yaxes=True,
        subplot_titles=_x_vars,
        horizontal_spacing=0.02,
        vertical_spacing=0.05,
    )
    for _index, _x_var in enumerate(_x_vars):
        _row, _col = divmod(_index, _n_cols)
        # browsers limit WebGL plots, which leaves some blank, so use SVG
        _scatter = px.scatter(_df, x=_x_var, y='SalePrice', render_mode='svg')
        _figure.add_trace(_scatter.data[0], row=_row + 1, col=_col + 1)
        _figure.update_xaxes(
            range=[_df[_x_var].min() - 0.5, _df[_x_var].max() + 0.5],
            row=_row + 1,
            col=_col + 1,
        )
    _figure.update_layout(template='simple_white', width=1200, height=250 * _n_rows)
    _figure.show()
    return


@app.cell
def _(X_train, cat_others, np, pl, px, y_train_1):
    # Lets analyse relationship betwwen these variables and the target
    def plot_cat_vars(X_train, y_train, var):
        df_tmp = pl.concat([
            X_train,
            pl.DataFrame({'SalePrice': np.log(y_train.to_numpy())}),
        ], how='horizontal')
        tmp = (
            df_tmp.group_by('encode_' + var)
            .agg(pl.col('SalePrice').mean().alias('Mean SalePrice'))
            .sort('encode_' + var)
        )
        px.bar(
            tmp,
            x='encode_' + var,
            y='Mean SalePrice',
            template='simple_white',
            title='encode_' + var,
            color_discrete_sequence=['grey'],
        ).show()
    for _var in cat_others:
        plot_cat_vars(X_train, y_train_1, _var)
    return (plot_cat_vars,)


@app.cell
def _(X_train, cat_others, plot_cat_vars, y_train_1):
    for _var in cat_others[:3]:
        plot_cat_vars(X_train, y_train_1, _var)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Here, we can a see monotonic relationship between the variable and the target mean price, higher integer represents higher sale price and lower integer represents lower sale Price
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Thank you for getting to the end of this notebook. Hopefully this notebook has given a very hands on experince with different feature engineering techniques on different
    types of attributes
    """)
    return


if __name__ == "__main__":
    app.run()
