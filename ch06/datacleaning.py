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
    # Chapter 6
    ## Data cleaning, Imbalanced Data, and Other Data Problems
    This notebook is a companion to the book _XGBoost for Regression Predictive Modeling and Time Series Analysis_.
    This chapter covers how to address common problems with real-life data sets and this code is a series of Python data cleaning functions.
    """)
    return


@app.cell
def _():
    # ----------------------------------------
    # filename datacleaning.ipynb, converted to Marimo as datacleaning.py
    # Python functions to perform common data cleaning tasks
    # author Joyce Weiner
    # revision 1.0
    # revision history 1.0 - initial script
    # ----------------------------------------

    import polars as pl
    import numpy as np
    import plotly.express as px
    import plotly.io as pio

    pio.templates.default = 'simple_white'
    pio.defaults.default_width = 800
    pio.defaults.default_height = 300
    px.defaults.template = 'simple_white'
    px.defaults.width = 800
    px.defaults.height = 300
    return np, pl, pio, px


@app.cell
def _(np, pl):
    # Create a test dataframe to use to verify the functions work correctly
    testdf = pl.DataFrame(np.random.randn(5250, 3), schema=['A', 'B', 'C'], orient='row')
    categories = np.select(
        [np.arange(5250) < 3000, np.arange(5250) < 4500],
        ['Category A', 'CategoryB'],
        default='Cat C',
    )
    dates = np.random.choice(
        np.arange(
            np.datetime64('2022-10-01'),
            np.datetime64('2024-12-01'),
            dtype='datetime64[D]',
        ),
        len(testdf),
    )
    testdf = testdf.with_columns(
        pl.Series('category', categories),
        pl.Series('Date', dates, dtype=pl.Date),
    )

    testdf # view marimo's interactive dataframe explorer
    return (testdf,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Example of multimodal data using the Iris dataset
    """)
    return


@app.cell
def _(np, pl):
    # load the iris data set from scikit-learn
    from sklearn import datasets

    irisarray = datasets.load_iris()  # bring the array into a Polars dataframe and label the headers
    # have to concatenate the data and the target -- which is already converted from words to numbers
    irisdata = pl.DataFrame(
        np.c_[irisarray['data'], irisarray['target']],
        schema=irisarray['feature_names'] + ['Species'],
        orient='row',
    ).with_columns(pl.col('Species').cast(pl.Int64))
    irisdata # view marimo's interactive dataframe explorer
    return (irisdata,)


@app.cell
def _(irisdata, pl, px):
    px.histogram(
        irisdata.with_columns(pl.col('petal length (cm)').round(0)),
        x='petal length (cm)', 
        # nbins=20, 
        color_discrete_sequence=['#BACABA'],
    )
    return


@app.cell
def _(irisdata, px):
    px.histogram(
        irisdata,
        x='petal length (cm)',
        color='Species',
        nbins=30,
        color_discrete_sequence=['#BACABA'],
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4-pseudo sigma filter for continuous data
    """)
    return


@app.cell
def _(pl):
    # Filter continuous data using a 4 pseudo sigma filter
    # dataframe = Polars dataframe to modify
    # parameter = name of column in dataframe to filter

    def pseudosigmafilter(dataframe, parameter):
        mean = dataframe.select(pl.col(parameter).mean()).item()
        stdev = dataframe.select(pl.col(parameter).std()).item()
        lowerfiltervalue = mean - (4*stdev)
        upperfiltervalue = mean + (4*stdev)
        # print(mean)
        # print(stdev)
        # print(lowerfiltervalue)
        # print(upperfiltervalue)

        return dataframe.with_columns(
            pl.when(
                (pl.col(parameter) > lowerfiltervalue)
                & (pl.col(parameter) < upperfiltervalue)
            )
            .then(pl.col(parameter))
            .otherwise(None)
            .alias('filter_' + parameter)
        )

    return (pseudosigmafilter,)


@app.cell
def _(pl, pseudosigmafilter, testdf):
    # Inject a huge value in Category A and test that it is filtered
    testdf_1 = testdf.with_row_index('_row').with_columns(
        pl.when(pl.col('_row') == 0).then(11).otherwise(pl.col('A')).alias('A')
    ).drop('_row')

    testdf_2 = pseudosigmafilter(testdf_1, 'A')
    testdf_2  # view marimo's interactive dataframe explorer
    return (testdf_2,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Standardizing continuous data
    """)
    return


@app.cell
def _(testdf_2):
    from sklearn import preprocessing
    continuous = testdf_2.select(['A', 'B', 'C'])
    continuous   # view marimo's interactive dataframe explorer
    return continuous, preprocessing


@app.cell
def _(continuous, preprocessing):
    standardized = preprocessing.StandardScaler().fit(continuous.to_numpy())
    return (standardized,)


@app.cell
def _(continuous, standardized):
    standardized_1 = standardized.transform(continuous.to_numpy())
    print(standardized_1)
    return (standardized_1,)


@app.cell
def _(pl, standardized_1):
    standardizeddf = pl.DataFrame(
        standardized_1,
        schema=['A_standardized', 'B_standardized', 'C_standardized'],
        orient='row',
    )
    standardizeddf  # view marimo's interactive dataframe explorer
    return (standardizeddf,)


@app.cell
def _(pl, standardizeddf, testdf_2):
    standardizedtestdf = pl.concat([testdf_2, standardizeddf], how='horizontal')
    standardizedtestdf  # view marimo's interactive dataframe explorer
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Centering data
    """)
    return


@app.cell
def _(continuous, preprocessing):
    centered = preprocessing.StandardScaler(with_std=False).fit(continuous.to_numpy())
    print(centered.transform(continuous.to_numpy()))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Normalizing continuous data
    """)
    return


@app.cell
def _(pl, preprocessing):
    def normalizecolumn(dataframe, parameter):
        colarray = dataframe.get_column(parameter).to_numpy()
        normalizedarray = preprocessing.normalize(colarray.reshape(1, -1)).ravel()
        return dataframe.with_columns(
            pl.Series('normalized_' + parameter, normalizedarray)
        )

    return (normalizecolumn,)


@app.cell
def _(normalizecolumn, testdf):
    normalized_testdf = normalizecolumn(testdf, 'B')
    normalized_testdf  # view marimo's interactive dataframe explorer
    return (normalized_testdf,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Correcting spelling in a column
    """)
    return


@app.cell
def cleancategory(pl):
    def cleancategory(dataframe, parameter):
        if parameter == 'category':
            return dataframe.with_columns(
                (pl.lit('Category ') + pl.col(parameter).str.slice(-1, 1)).alias('clean_' + parameter)
            )
        return dataframe

    return (cleancategory,)


@app.cell
def _(cleancategory, normalized_testdf):
    category_cleaned_df = cleancategory(normalized_testdf, 'category')
    return (category_cleaned_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Reformatting date data
    """)
    return


@app.cell
def _(category_cleaned_df, pl):
    date_formatted_df = category_cleaned_df.with_columns(
        pl.col('Date').dt.strftime('%d-%b-%Y').alias('Date_new')
    )
    date_formatted_df  # view marimo's interactive dataframe explorer
    return (date_formatted_df,)


@app.cell
def _(date_formatted_df, pl):
    date_us_df = date_formatted_df.with_columns(
        pl.col('Date').dt.strftime('%m/%d/%Y').alias('Date_US')
    )
    date_us_df # view marimo's interactive dataframe explorer
    return (date_us_df,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Sampling data for each class to match the class with the smallest number of observations
    """)
    return


@app.function
# Use Polars to select a random sample by category
# dataframe = Polars dataframe to modify
# category = name of column in dataframe
# nsamples = number of rows

def subsamplecategory(olddataframe,category,nsamples):
    newdataframe = olddataframe.group_by(category).map_groups(
        lambda group: group.sample(n=nsamples)
    )
    return newdataframe


@app.cell
def _(date_us_df):
    newdf = subsamplecategory(date_us_df, 'category', 750)
    newdf  # view marimo's interactive dataframe explorer
    return


if __name__ == "__main__":
    app.run()
