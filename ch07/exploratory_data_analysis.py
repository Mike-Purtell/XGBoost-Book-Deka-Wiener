# /// script
# dependencies = ["numpy", "plotly", "polars", "scipy"]
# ///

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
    ### Exploratory data analysis with Housing Price Dataset
    This notebook is a companion to the book XGBoost for Regression Predictive Modeling and Time Series Analysis. This chapter is a hands on guide for feature enineering designed to give you hands-on experience with exploratory data anslysis and different feature engineering techniques

    ### Citing some the sources I took some inspiration from

    - [Comprehensive data exploration with Python](https://www.kaggle.com/pmarcelino/comprehensive-data-exploration-with-python) - Kaggle kernel
    - [kaggle Houysing price prediction](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/) - Kaggle kernel
    - [Deploying Machine Learnin models](https://intel.udemy.com/organization/search/?src=ukw&q=Deploying+machine+learning+models) - Online Course
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### House Pricing Data Analysis.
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

    pio.templates.default = 'simple_white'
    pio.defaults.default_width = 800
    pio.defaults.default_height = 300
    px.defaults.template = 'simple_white'
    px.defaults.width = 800
    px.defaults.height = 300

    import scipy.stats as stats

    from pprint import pprint

    import gc

    return cs, gc, go, np, pl, pprint, px, stats


@app.cell
def _(cs, pl):
    # load dataset
    data = (
        pl.read_csv('house_pricing.csv', infer_schema_length=2000)
        .drop('Id')  # drop id column - as it is just an id
        .with_columns(cs.string().replace('NA', None))
        .with_columns(
            pl.col('LotFrontage').cast(pl.UInt16),
            pl.col('LotArea').cast(pl.UInt32),
            pl.col('GarageYrBlt').cast(pl.UInt16, strict=False),
            pl.col(['MasVnrArea','BsmtFullBath', 'FullBath', 'HalfBath']).cast(pl.UInt16)
        )
    )

    data['GarageYrBlt']
    return (data,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Analysing the Data
    **we will perform the following analysis**
    - Analysis the target variable

    - Variable data types – categorical and numerical

    - Missing data analysis

    - Analysing numerical variables  such as discrete, continous,Distributions and Transformations

    - Analysing categorical variables such as cardinality, Rare Labels, Special mappings
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Target

    - Analyse the Target variable's distribution
    """)
    return


@app.cell
def _(data, px):
    _fig = px.histogram(
        data,
        x='SalePrice',
        nbins=50,
        histnorm='probability density',
        labels={'SalePrice': 'Sale Price'},
        color_discrete_sequence=['#BACABA'],
    )
    _fig.update_layout(yaxis_title='House Count')
    _fig.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The distribution of the target variable is skewed to the right, there is scope to make it more `Gaussian`
    """)
    return


@app.cell
def _(data, np, pl, px):
    # Performing log transformation of the Target variable

    _plot_data = (
        pl.DataFrame(
            {'Log of Sale Price': np.log(data['SalePrice'].to_numpy())}
            )
    )
    _fig = px.histogram(
        _plot_data,
        x='Log of Sale Price',
        nbins=50,
        histnorm='probability density',
        color_discrete_sequence=['#BACABA'],
    )
    _fig.update_layout(yaxis_title='House Count')
    _fig.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The Distribution looks more Gaussian
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Identifying variable types
    - Identifying the categorical and numerical variables
    """)
    return


@app.cell
def _(data, pl):
    #Identifying the categorical variables

    cat_vars = [var for var in data.columns if data[var].dtype in (pl.String, pl.Categorical, pl.Object)]
    cat_vars
    return (cat_vars,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    MSSubClass is also a categorical variable although it numeric - you can find the definition of the variables in the data_description.txt
    [here](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)
    """)
    return


@app.cell
def _(cat_vars):
    # Adding MSSubClass to the list of cat_vars
    cat_vars_1 = cat_vars + ['MSSubClass']
    print(cat_vars_1)
    #printing the categorical variables
    print('       ')
    print('       ')
    #printing the number of categorical variables
    cat_vars_1
    return (cat_vars_1,)


@app.cell
def _(cat_vars_1, data, pl):
    #cast all categorical variables as variable
    _data = data.with_columns(pl.col(cat_vars_1).cast(pl.String))
    num_vars = [var for var in _data.columns if var not in cat_vars_1 and var != 'SalePrice']
    # Identify the numerical variables
    num_vars
 
    return (num_vars,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Analysing the missing values

    - we will find the variables in the dataset that contain missing values
    """)
    return


@app.cell
def _(data):
    vars_missing = [var for var in data.columns if data[var].is_null().sum() > 0]

    #find the percentage of missing values

    [
        (var, data[var].is_null().mean())
        for var in vars_missing
    ]
    return (vars_missing,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - Vizualizing the percentage of missing variables
    """)
    return


@app.cell
def _(data, go, vars_missing):
    missing = (
        {var: data[var].is_null().mean() for var in vars_missing}
    )
    missing_sorted = dict(sorted(missing.items(), key=lambda item: item[1], reverse=True))
    _fig = go.Figure(go.Bar(x=list(missing_sorted.keys()), y=list(missing_sorted.values())))
    _fig.update_layout(
        yaxis_title='Percentage of missing data',
        xaxis={'tickangle': -45},
        height=600,
    )
    for level, color in [(0.90, 'red'), (0.80, 'green'), (0.70, 'yellow'), (0.60, 'yellow'), (0.50, 'yellow')]:
        _fig.add_hline(y=level, line_color=color)
    _fig.show()
    return


@app.cell
def _(cat_vars_1, num_vars, vars_missing):
    cat_missing = [var for var in vars_missing if var in cat_vars_1]
    num_missing = [var for var in vars_missing if var in num_vars]
    print('Number of categorical variables with na: ', len(cat_missing))
    print('Number of numerical variables with na: ', len(num_missing))
    return cat_missing, num_missing


@app.cell
def _(num_missing, pprint):
    pprint(num_missing)
    return


@app.cell
def _(cat_missing, pprint):
    pprint(cat_missing)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Relationship between missing variables and the `Target variable` ($Sale Price$)
    """)
    return


@app.cell
def _(data, gc, pl, px, vars_missing):
    # let's run the function on each variable with missing data
    for _var in vars_missing:
        _df = (
            data
            .with_columns(
                pl.when(pl.col(_var).is_null()).then(pl.lit(1)).otherwise(pl.lit(0)).alias(_var)
            )
        )
        _tmp = _df.group_by(_var).agg(
            pl.col('SalePrice').mean().alias('mean'),
            pl.col('SalePrice').std().alias('std'),
        ).sort(_var)
        _fig = px.bar(
            _tmp,
            x='mean',
            y=_var,
            error_x='std',
            orientation='h',
            title='Sale Price',
        )
        _fig.update_layout(showlegend=False)
        gc.collect()
        _fig.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **An error bar is a line through a point on a graph, parallel to one of the axes, which represents the uncertainty or variation of the corresponding coordinate of the point**
     **. The reliability of the mean value as a representative number for the data set.  In other words, how accurately the mean value represents the data (small SD bar = more reliable, larger SD bar = less reliable)**
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Lets check the `numerical variables`
    """)
    return


@app.cell
def _(data, num_vars):
    print('Number of numerical variables: ', len(num_vars))

    # visualise the numerical variables
    data[num_vars].head()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Analysing `Temporal variables`

    These are the following `Year` variables (please refer the data dscription [here](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)) :

    - GarageYrBlt: Year garage was built
    - YearBuilt: Original construction date
    - YearRemodAdd: Remodel date
    """)
    return


@app.cell
def _(num_vars):
    time_vars = [x for x in num_vars if 'Yr' in x or 'Year' in x]

    time_vars
    return (time_vars,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Lets explore these temporal variables
    """)
    return


@app.cell
def _(data, time_vars):
    for x in time_vars:
        print (x, data[x].unique().to_list())
        print ()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Lets plot the temporables by the median `sales Price`
    """)
    return


@app.cell
def _(data, pl, px):
    _tmp = data.group_by('YearBuilt').agg(pl.col('SalePrice').median().alias('Median House Price')).sort('YearBuilt')
    _fig = px.line(_tmp, x='YearBuilt', y='Median House Price')
    _fig.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We can see that newly built / younger houses tend to be more expensive.
    """)
    return


@app.cell
def _(data, pl, px):
    _tmp = data.group_by('YearRemodAdd').agg(pl.col('SalePrice').median().alias('Median House Price')).sort('YearRemodAdd')
    _fig = px.line(_tmp, x='YearRemodAdd', y='Median House Price')
    _fig.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We can also see that latest remodelled houses tend to be more expensive
    """)
    return


@app.cell
def _(data, pl, px):
    _tmp = data.group_by('GarageYrBlt').agg(pl.col('SalePrice').median().alias('Median House Price')).sort('GarageYrBlt')
    _fig = px.line(_tmp, x='GarageYrBlt', y='Median House Price')
    _fig.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We can also see the house for which Garage is built recently tend to be more expensive
    """)
    return


@app.cell
def _(data, pl, px):
    _tmp = data.group_by('YrSold').agg(pl.col('SalePrice').median().alias('Median House Price')).sort('YrSold')
    _fig = px.line(_tmp, x='YrSold', y='Median House Price')
    _fig.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    We can also see that the recently sold houses tend to be less expensive

    Lets see if older houses are sold recently

    For this, we will analyse yers difference between the Year variables and the year in which the house was sold
    """)
    return


@app.cell
def _(pl, px):
    def year_var_analyse(df, var):
        df_fig = (
            df
            .with_columns((pl.col('YrSold') - pl.col(var)).alias(var))
        )
        tmp = df_fig.group_by('YrSold').agg(pl.col(var).median().alias('Time from ' + var)).sort('YrSold')
        fig = px.line(tmp, x='YrSold', y='Time from ' + var)
        fig.show()

    return (year_var_analyse,)


@app.cell
def _(data, time_vars, year_var_analyse):
    for _var in time_vars:
        if _var != 'YrSold':
            year_var_analyse(data, _var)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    From the above plots we can see:
    - Recently Old house were sold
    - There is gap in years in remodelling of houses for the recently sold houses
    - For the recently sold houses, there seemed to be gap in years when the Garages are built
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Lets plot the sales Price by the:
    - `Time from YearBuilt`
    - `Time from YearRemodAdd`
    - `Time from GarageYrBlt`
    """)
    return


@app.cell
def _(pl, px):
    def year_var_analyse_2(df, var):
        df_fig = (
            df
            .with_columns((pl.col('YrSold') - pl.col(var)).alias(var))
        )
        _fig = px.scatter(
            df_fig,
            x=var,
            y='SalePrice',
            labels={'x': 'Time from ' + var},
        )
        _fig.show()

    return (year_var_analyse_2,)


@app.cell
def _(time_vars):
    time_vars
    return


@app.cell
def _(data, year_var_analyse_2):
    year_var_analyse_2(data, 'YearBuilt')
    return


@app.cell
def _(data, year_var_analyse_2):
    year_var_analyse_2(data, 'YearRemodAdd')
    return


@app.cell
def _(data, year_var_analyse_2):
    year_var_analyse_2(data, 'GarageYrBlt')
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **we can see that longer the time between the house was built/remodeled/GarageBuilt and sale date, the lower the sale Price**
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Analysing `Discrete variables`
    - Now, lets analyse the discrete variables within the numerical variables with < 30 unique/finite values
    """)
    return


@app.cell
def _(data, num_vars, pprint, time_vars):
    discrete_vars = [var for var in num_vars if data[var].n_unique() < 30 and var not in time_vars]


    print('Number of discrete variables: ', len(discrete_vars))
    print ()
    pprint(discrete_vars)
    return (discrete_vars,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Analysing the distribution of these discrete variable to Target `Sales Price`
    """)
    return


@app.cell
def _(data, discrete_vars, px):
    for _var in discrete_vars:
        _fig = px.box(
            data,
            x=_var,
            y='SalePrice',
            points='all',
        )
        _fig.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    - we can see for most of them an increase in the sale price, with the overall quality, overall condition, or number of rooms,  etc.

    - or some , we don't see any trend. These variables may not be good predictors of sales Price
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Analysing the distribution of the of `numerical(continous variables)` (not temporal or discrete)
    """)
    return


@app.cell
def _(discrete_vars, num_vars, time_vars):
    # make list of continuous variables
    cont_vars = [var for var in num_vars if var not in discrete_vars+time_vars]

    print('Number of continuous variables: ', len(cont_vars))
    return (cont_vars,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Visualizing the continous variables
    """)
    return


@app.cell
def _(cont_vars, data):
    data[cont_vars].head()
    return


@app.cell
def _(cont_vars, data, px):
    # plotting the contious variables
    for _var in cont_vars:
        _fig = px.histogram(
            data, 
            x=_var, 
            nbins=30, 
            color_discrete_sequence=['#BACABA'],
        )
        _fig.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Most of these variables are not normally distributed, some them are extremely skewed such as ScreenPorch and EnclosedPorch. We will apply binary transofmartion to the extremely skewed variables and for the rest we will apply Yeo-Johnson transformation. You can read more about Yeo-Johnson transformation here https://en.wikipedia.org/wiki/Power_transform
    """)
    return


@app.cell
def _(cont_vars):
    # List of skewed variables
    Skewed_vars = ['ScreenPorch', 'EnclosedPorch']
    #list of ther continous variables
    cont_vars_1 = [var for var in cont_vars if var not in Skewed_vars]
    return Skewed_vars, cont_vars_1


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Let's analyse the distributions of the variables after applying a yeo-johnson transformation
    """)
    return


@app.cell
def _(cont_vars_1, data, np, pl, px, stats):
    for _var in cont_vars_1:
        values = data[_var].to_numpy()
        if not np.all(np.isfinite(values)):
            values = np.nan_to_num(values)
        transformed, param = stats.yeojohnson(values)
        data_copy = data.with_columns(pl.Series(_var, transformed))
    for _var in cont_vars_1:
        _fig = px.histogram(
            data_copy,
            x=_var,
            nbins=30,
            color_discrete_sequence=['#BACABA'],
        )
        _fig.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    For some of the variables, this transformstion did not do good job. For, some the spread seems to be evenly distributed. Whether this transformation improves
    the predictive power of the variables, we really need to train model. Anyways let plot scatter plots with the target variable for the original variable and then the transfromed variables.
    """)
    return


@app.cell
def _(data_1):
    data_1.head(3)
    return


@app.cell
def _(cont_vars_1, data, np, pl, px):
    for _var in cont_vars_1:
        _plot_data = pl.DataFrame({
            'Original ' + _var: data[_var].to_numpy(),
            'Transformed ' + _var: data[_var].to_numpy(),
            'Log Sale Price': np.log(data['SalePrice'].to_numpy()),
        })
        px.scatter(
            _plot_data,
            x='Original ' + _var,
            y='Log Sale Price',
        ).show()
        px.scatter(
            _plot_data,
            x='Transformed ' + _var,
            y='Log Sale Price',
        ).show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    By looking at the plots, It seems like the transformation is imporving the relationships of LotArea with the target Sale Price

    Lets do logarithmic trasformation for the following variables for which we don't have zero vales ["LotFrontage", "1stFlrSF", "GrLivArea"]
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    \### Let's analyse the distributions of the variables after performing `Logarithmic Transformation`
    """)
    return


@app.cell
def _(data, np, pl, px):
    for _var in ['LotFrontage', '1stFlrSF', 'GrLivArea']:
        _data_copy = data.with_columns(
            pl.Series(_var, np.log(data[_var].to_numpy() + 1e-07))
        )
    # for var in ['LotFrontage', '1stFlrSF', 'GrLivArea']:
        px.histogram(
            _data_copy,
            x=_var,
            nbins=30,
            color_discrete_sequence=['#BACABA'],
        ).show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    These transformed variables seem to have better spread
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    lets analyze the relationship of these variables with the target Sale Price
    """)
    return


@app.cell
def _(data, np, pl, px):
    for _var in ['LotFrontage', '1stFlrSF', 'GrLivArea']:
        _plot_data = pl.DataFrame({
            'Original ' + _var: data[_var].to_numpy(),
            'Transformed ' + _var: data[_var].to_numpy(),
            'Log Sale Price': np.log(data['SalePrice'].to_numpy()),
        })
        px.scatter(
            _plot_data,
            x='Original ' + _var,
            y='Log Sale Price',
        ).show()
        px.scatter(
            _plot_data,
            x='Transformed ' + _var,
            y='Log Sale Price',
        ).show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The transformed variables seems have to improved relationship with the target variable, they would have better predictive value

    ## Skewed variables

    Transforming the skewed variables into binary variables and analyse how predictivity :
    """)
    return


@app.cell
def _(Skewed_vars, data, pl, px):
    for _var in Skewed_vars:
        _data_copy = data.with_columns(
            pl.when(pl.col(_var) == 0).then(pl.lit(0)).otherwise(pl.lit(1)).alias(_var)
        )
        tmp = _data_copy.group_by(_var).agg(
            pl.col('SalePrice').mean().alias('mean'),
            pl.col('SalePrice').std().alias('std'),
        ).sort(_var)
        px.bar(
            tmp,
            x='mean',
            y=_var,
            error_x='std',
            orientation='h',
            title='Sale Price',
            color_discrete_sequence=['purple'],
        ).show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The mapped values have difference in Sale Price. The confidence intervals also overlap, so it looks these variables are not predictive of the Sale Price
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Analysing `Categorical` Variables
    """)
    return


@app.cell
def _(cat_vars_1, data):
    # Vizualizing the categorical variables
    data[cat_vars_1].head()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### cardinality of the variables

    Let's vizualize the the number unique categories present in each variable
    """)
    return


@app.cell
def _(cat_vars_1, data, pl, px):
    cardinality = {var: data[var].n_unique() for var in cat_vars_1}
    cardinality_sorted = dict(
        sorted(cardinality.items(), key=lambda item: item[1], reverse=True)
    )

    _cardinality_df = pl.DataFrame({
        'Variable': list(cardinality_sorted),
        'Unique categories': list(cardinality_sorted.values()),
    })

    px.bar(
        _cardinality_df,
        x='Variable',
        y='Unique categories',
        color_discrete_sequence=['green'],
        width=1000  # wider than default, want all categories visible
    ).show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    All these variables seems to have low cardinality

    ## Handling `Quality variables`

    Some variables suach as 'ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond' refer to the quality of the house .
    Lets replace these categories with numbers increasing with the quality of the place or room.

    Here are few of the mappings available in the kaggle website

    - Ex = Excellent
    - Gd = Good
    - TA = Average/Typical
    - Fa =	Fair
    - Po = Poor
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Mapping strings to number by quality
    """)
    return


@app.cell
def _(data, pl):
    maps_qual = {'Po': 1, 'Fa': 2, 'TA': 3, 'Gd': 4, 'Ex': 5, 'Missing': 0, 'NA': 0}
    vars_qual = ['ExterQual', 'ExterCond', 'BsmtQual', 'BsmtCond', 'HeatingQC', 'KitchenQual', 'FireplaceQu', 'GarageQual', 'GarageCond']
    _data = data
    data_1 = data.with_columns(
        pl.col(vars_qual).replace_strict(maps_qual, return_dtype=pl.Int64)
    )
    data_1

    return data_1, vars_qual


@app.cell
def _(data, pl):
    maps_expos= {'No': 1, 'Mn': 2, 'Av': 3, 'Gd': 4, 'Missing': 0, 'NA': 0}

    var_expos = 'BsmtExposure'

    data_2 = data.with_columns(pl.col(var_expos).replace(maps_expos).alias(var_expos))
    data_2
    return (var_expos,)


@app.cell
def _(data_1, pl):
    maps_finish = {'Missing': 0, 'NA': 0, 'Unf': 1, 'LwQ': 2, 'Rec': 3, 'BLQ': 4, 'ALQ': 5, 'GLQ': 6}
    vars_finish = ['BsmtFinType1', 'BsmtFinType2']
    for _var in vars_finish:
        data_5 = data_1.with_columns(pl.col(_var).replace(maps_finish).alias(_var))
    return data_5, vars_finish


@app.cell
def _(data_5, pl):
    maps_garage = {'Missing': 0, 'NA': 0, 'Unf': 1, 'RFn': 2, 'Fin': 3}

    var_garage = 'GarageFinish'

    data_6 = data_5.with_columns(pl.col(var_garage).replace(maps_garage).alias(var_garage))
    return data_6, var_garage


@app.cell
def _(data_6, pl):
    maps_fence = {'Missing': 0, 'NA': 0, 'MnWw': 1, 'GdWo': 2, 'MnPrv': 3, 'GdPrv': 4}

    var_fence = 'Fence'

    data_7 = data_6.with_columns(pl.col(var_fence).replace(maps_fence).alias(var_fence))
    return data_7, var_fence


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Plotting the sale price distribution based on the quality of the various variables or attributes
    """)
    return


@app.cell
def _(data_7, px, var_expos, var_fence, var_garage, vars_finish, vars_qual):
    vars_qual_1 = vars_qual + [var_expos] + vars_finish + [var_garage] + [var_fence]
    for _var in vars_qual_1:
        px.box(
            data_7,
            x=_var,
            y='SalePrice',
            points='all',
        ).show()
    return (vars_qual_1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    For most them, its quite clear that the house price increases with the value of the variable
    """)
    return


@app.cell
def _(cat_vars_1, vars_qual_1):
    # the remaining categorical variables which not in the mapping process above
    vars_cat_other = [var for var in cat_vars_1 if var not in vars_qual_1]
    len(vars_cat_other)
    return (vars_cat_other,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Analysing  `Rare Labels`

    Lets find out lables that are present only in small number of houses
    """)
    return


@app.function
def find_rare_labels(df, var, perc):
    import polars as pl
    # find the observations per category
    tmp_cat = df.group_by(var).agg(
        (pl.len() / df.height).alias('fraction')
    )

    # return categories that very rare
    return tmp_cat.filter(pl.col('fraction') < perc)


@app.cell
def _(data_1, vars_cat_other):
    # find the categories that are present in less than 1 % of the observations
    for _var in vars_cat_other:
        print(find_rare_labels(data_1, _var, 0.01))
        print()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Some of these varaiables have muliple labels that are present in less than 1% of the houses. These labels tend to overfit a machine learning model as they
    are under represented. We may want to remove them

    Finally, lets analyse the relationship of these other categorical variables with the house sale price
    """)
    return


@app.cell
def _(data, px, vars_cat_other):
    figures = []

    for _var in vars_cat_other:
        _fig = px.box(
            data,
            x=_var,
            y='SalePrice',
            points='all',
        )
        figures.append(_fig)

    figures
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Here we can see how different categories in each of the variables show different Sales Price distribution with different media vales
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Thank you for getting to the end of this notebook. Hopefully this notebook has given a very hands on understanding of different types exploratory on your data.
    """)
    return


if __name__ == "__main__":
    app.run()
