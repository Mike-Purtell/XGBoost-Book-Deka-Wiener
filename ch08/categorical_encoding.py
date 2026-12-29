import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    import marimo as mo
    import polars as pl
    import plotly.express as px
    import plotly.io as pio
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder, OneHotEncoder

    pio.templates.default = 'simple_white'
    pio.defaults.default_width = 800
    pio.defaults.default_height = 300
    px.defaults.template = 'simple_white'
    px.defaults.width = 800
    px.defaults.height = 300

    def split_rows(frame):
        train_indices, test_indices = train_test_split(
            list(range(frame.height)), test_size=0.5, random_state=0
        )
        return frame[train_indices], frame[test_indices]

    return LabelEncoder, OneHotEncoder, mo, pl, px, split_rows


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Chapter 8
    ### Categorical Encoding Techniques
    This notebook is a companion to the book XGBoost for Regression Predictive Modeling and Time Series Analysis. This chapter is a hands-on guide to categorical encoding techniques.

    ### In this notebook we walk through the following encoding techniques for categorical data:

    - One Hot Encoding
    - One Hot encoding with Frequent Categories
    - Count or Frequency Encoding
    - Integer Encoding
    - Ordered Integer Encoding
    - Mean Encoding
    - Probability Ratio Encoding
    - Weight of Evidence Encoding
    - Engineering Rare Categories
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### One Hot Encoding

    One hot encoding transforms categorical variables into binary vectors. It creates boolean columns for each category, assigning a value of 1 if an observation matches the category and 0 otherwise. For instance, the variable "Gender" with categories 'female' and 'male' can be encoded into "female" and "male" columns. Similarly, a variable with values 'red', 'blue', and 'green' can be represented by three binary variables.

    To minimize redundancy, we often use k-1 binary variables for a categorical variable with k categories. This approach reduces the feature space while retaining the information. However, encoding into k variables is sometimes necessary for tree-based algorithms or feature selection processes.

    One hot encoding is simple and effective but can expand the feature space, which might introduce redundancy and complicate model training and interpretation.
    """)
    return


@app.cell
def _(OneHotEncoder, pl, split_rows):
    data = {
        'Gender': ['male', 'female', 'female', 'male'],
        'Color': ['red', 'blue', 'green', 'red'],
    }
    df = pl.DataFrame(data)
    X_train, X_test = split_rows(df)

    pl_encoded = X_train.to_dummies(drop_first=True)
    print("Polars One Hot Encoding:\n", pl_encoded)

    encoder = OneHotEncoder(drop='first', sparse_output=False)
    encoder.fit(X_train.to_numpy())
    sk_encoded = encoder.transform(X_train.to_numpy())
    sk_encoded_df = pl.DataFrame(
        sk_encoded, schema=encoder.get_feature_names_out().tolist()
    )
    print("Scikit-learn One Hot Encoding:\n") # , sk_encoded_df)
    sk_encoded_df
    return (X_train,)


@app.cell
def _(X_train):
    print(X_train)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In this example, we demonstrate one hot encoding using Polars and Scikit-learn. Each method effectively encodes categorical variables while highlighting the simplicity and potential redundancy issues of one hot encoding.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### One Hot Encoding of Frequent Categories
    High cardinality and rare labels in categorical variables can lead to overfitting or difficulties in scoring unseen categories. One hot encoding of the most frequent categories mitigates these issues by creating binary variables for only the top categories, effectively grouping less common categories into a single category.

    This approach avoids dramatically expanding the feature space and is straightforward to implement. It is particularly useful in situations where a few categories dominate.

    Below is an example of one hot encoding for the most frequent categories using Polars and Scikit-learn.
    """)
    return


@app.cell
def _(OneHotEncoder, pl, split_rows):
    data_1 = {
        'Neighborhood': ['OldTown', 'CollgCr', 'Somerst', 'NAmes', 'OldTown', 'CollgCr', 'Edwards', 'NAmes', 'Edwards', 'OldTown'],
        'SalePrice': [200000, 250000, 190000, 300000, 210000, 230000, 180000, 320000, 190000, 215000],
    }
    df_1 = pl.DataFrame(data_1)

    print(df_1.sort('SalePrice', descending=True))
    X_train_1, X_test_1 = split_rows(df_1.select('Neighborhood'))
    print(X_train_1)

    top_categories = (
        X_train_1.group_by('Neighborhood')
        .len()
        .sort(['len', 'Neighborhood'], descending=[True, False])
        .head(2)
        .get_column('Neighborhood')
        .to_list()
    )

    def one_hot_encode(train, test, variable, top_labels):
        expressions = [
            pl.col(variable).eq(label).cast(pl.UInt8).alias(f'{variable}_{label}')
            for label in top_labels
        ]
        train_encoded = train.with_columns(expressions)
        test_encoded = test.with_columns(expressions)
        return train_encoded, test_encoded

    X_train_encoded, X_test_encoded = one_hot_encode(
        X_train_1, X_test_1, 'Neighborhood', top_categories
    )
    print('Polars One Hot Encoding of Frequent Categories:\n', X_train_encoded)

    encoder_1 = OneHotEncoder(
        categories=[top_categories], sparse_output=False, handle_unknown='ignore'
    )
    encoder_1.fit(X_train_1.to_numpy())
    sk_encoded_1 = encoder_1.transform(X_train_1.to_numpy())
    sk_encoded_df_1 = pl.DataFrame(
        sk_encoded_1,
        schema=encoder_1.get_feature_names_out(['Neighborhood']).tolist(),
    )
    print('Scikit-learn One Hot Encoding of Frequent Categories:\n', sk_encoded_df_1)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Integer Encoding
    Integer encoding replaces categories with unique integers, from 0 to n-1 where n is the number of distinct categories. This method is straightforward and does not expand the feature space. While it does not capture inherent relationships between categories, it allows quick benchmarking and works well with tree-based models.

    Below is an example of integer encoding using Polars and Scikit-learn.
    """)
    return


@app.cell
def _(LabelEncoder, pl, split_rows):
    data_2 = {
        'Neighborhood': ['OldTown', 'CollgCr', 'Somerst', 'NAmes', 'OldTown', 'CollgCr', 'Edwards', 'NAmes', 'Edwards', 'OldTown'],
        'SalePrice': [200000, 250000, 190000, 300000, 210000, 230000, 180000, 320000, 190000, 215000],
    }
    df_2 = pl.DataFrame(data_2)
    X_train_2, X_test_2 = split_rows(df_2.select('Neighborhood'))

    label_encoder = LabelEncoder()
    train_labels = label_encoder.fit_transform(
        X_train_2.get_column('Neighborhood').to_numpy()
    )
    label_mapping = {
        label: index for index, label in enumerate(label_encoder.classes_)
    }
    X_train_2 = X_train_2.with_columns(
        pl.Series('Neighborhood_enc', train_labels)
    )
    X_test_2 = X_test_2.with_columns(
        pl.col('Neighborhood')
        .replace_strict(label_mapping, default=-1, return_dtype=pl.Int64)
        .alias('Neighborhood_enc')
    )
    print('Polars Integer Encoding:\n', X_train_2)
    print('Polars Integer Encoding Test Set:\n', X_test_2)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In this example, integer encoding replaces categories with unique integers, making it simple and effective for non-linear models. Unseen test categories are assigned -1.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Count or Frequency Encoding
    Count or frequency encoding replaces categories with their count or frequency in the training data. This technique captures the representation of each label without expanding the feature space.

    However, it can lose valuable information if different categories have the same count or frequency.

    Below is an example of count and frequency encoding using Polars.
    """)
    return


@app.cell
def _(pl, split_rows):
    data_3 = {
        'Neighborhood': ['OldTown', 'CollgCr', 'Somerst', 'NAmes', 'OldTown', 'CollgCr', 'Edwards', 'NAmes', 'Edwards', 'OldTown'],
        'Exterior1st': ['VinylSd', 'MetalSd', 'Wd Sdng', 'HdBoard', 'BrkFace', 'VinylSd', 'HdBoard', 'MetalSd', 'HdBoard', 'VinylSd'],
        'SalePrice': [200000, 250000, 190000, 300000, 210000, 230000, 180000, 320000, 190000, 215000],
    }
    df_3 = pl.DataFrame(data_3)
    X_train_3, X_test_3 = split_rows(df_3.select('Neighborhood', 'Exterior1st'))

    neighborhood_counts = X_train_3.group_by('Neighborhood').len()
    count_map = dict(
        zip(
            neighborhood_counts.get_column('Neighborhood').to_list(),
            neighborhood_counts.get_column('len').to_list(),
        )
    )
    X_train_3 = X_train_3.with_columns(
        pl.col('Neighborhood')
        .replace_strict(count_map, default=0, return_dtype=pl.Int64)
        .alias('Neighborhood_count')
    )
    X_test_3 = X_test_3.with_columns(
        pl.col('Neighborhood')
        .replace_strict(count_map, default=0, return_dtype=pl.Int64)
        .alias('Neighborhood_count')
    )
    print('Polars Count Encoding:\n', X_train_3)

    exterior_counts = X_train_3.group_by('Exterior1st').len().with_columns(
        (pl.col('len') / X_train_3.height).alias('frequency')
    )
    frequency_map = dict(
        zip(
            exterior_counts.get_column('Exterior1st').to_list(),
            exterior_counts.get_column('frequency').to_list(),
        )
    )
    X_train_3 = X_train_3.with_columns(
        pl.col('Exterior1st')
        .replace_strict(frequency_map, default=0.0, return_dtype=pl.Float64)
        .alias('Exterior1st_freq')
    )
    X_test_3 = X_test_3.with_columns(
        pl.col('Exterior1st')
        .replace_strict(frequency_map, default=0.0, return_dtype=pl.Float64)
        .alias('Exterior1st_freq')
    )
    print('Polars Frequency Encoding:\n', X_train_3)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In this example, count and frequency encoding use category counts or frequencies learned from the training set. Unseen test categories receive zero.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Ordered Integer Encoding
    Ordered integer encoding replaces categories with integers based on the order of the mean target value within each category. This method ensures a monotonic relationship between the encoded variable and the target, which can be beneficial for linear models.

    Below is an example of ordered integer encoding using Polars.
    """)
    return


@app.cell
def _(pl, px, split_rows):
    data_4 = {
        'Neighborhood': ['OldTown', 'CollgCr', 'Somerst', 'NAmes', 'OldTown', 'CollgCr', 'Edwards', 'NAmes', 'Edwards', 'OldTown'],
        'Exterior1st': ['VinylSd', 'MetalSd', 'Wd Sdng', 'HdBoard', 'BrkFace', 'VinylSd', 'HdBoard', 'MetalSd', 'HdBoard', 'VinylSd'],
        'SalePrice': [200000, 250000, 190000, 300000, 210000, 230000, 180000, 320000, 190000, 215000],
    }
    df_4 = pl.DataFrame(data_4)
    X_train_4, X_test_4 = split_rows(df_4)

    def find_category_mappings(frame, variable, target):
        ordered_labels = (
            frame.group_by(variable)
            .agg(pl.col(target).mean().alias('target_mean'))
            .sort('target_mean')
            .get_column(variable)
            .to_list()
        )
        return {label: index for index, label in enumerate(ordered_labels)}

    def integer_encode(train, test, variable, ordinal_mapping):
        train_encoded = train.with_columns(
            pl.col(variable)
            .replace_strict(ordinal_mapping, default=-1, return_dtype=pl.Int64)
            .alias(f'{variable}_enc')
        )
        test_encoded = test.with_columns(
            pl.col(variable)
            .replace_strict(ordinal_mapping, default=-1, return_dtype=pl.Int64)
            .alias(f'{variable}_enc')
        )
        return train_encoded, test_encoded

    for _variable in ['Neighborhood', 'Exterior1st']:
        mappings_4 = find_category_mappings(X_train_4, _variable, 'SalePrice')
        X_train_4, X_test_4 = integer_encode(
            X_train_4, X_test_4, _variable, mappings_4
        )

    print('Ordered Integer Encoding with Polars:\n', X_train_4.head())
    _ordered_plot_data = []
    for _encoded_variable in ['Neighborhood_enc', 'Exterior1st_enc']:
        _means = (
            X_train_4.group_by(_encoded_variable)
            .agg(pl.col('SalePrice').mean().alias('mean_sale_price'))
            .sort(_encoded_variable)
        )
        _ordered_plot_data.append(
            _means.rename({_encoded_variable: 'encoded_category'}).with_columns(
                pl.lit(_encoded_variable.removesuffix('_enc')).alias('feature')
            )
        )
    _ordered_plot_data = pl.concat(_ordered_plot_data)
    px.line(
        _ordered_plot_data,
        x='encoded_category',
        y='mean_sale_price',
        color='feature',
        markers=True,
        title='Monotonic relationship between encoded features and SalePrice',
        labels={
            'encoded_category': 'Encoded category',
            'mean_sale_price': 'Mean SalePrice',
            'feature': 'Feature',
        },
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In this example, ordered integer encoding maps categories to ranks based on the training-set mean target value. The resulting order makes the relationship with the target easy to visualize.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mean Encoding
    Mean encoding replaces categories with the mean of the target variable within each category. This method can capture a useful relationship between a category and the target.

    Below is an example of mean encoding using Polars.
    """)
    return


@app.cell
def _(pl, px, split_rows):
    data_5 = {
        'Neighborhood': ['OldTown', 'CollgCr', 'Somerst', 'NAmes', 'OldTown', 'CollgCr', 'Edwards', 'NAmes', 'Edwards', 'OldTown'],
        'Exterior1st': ['VinylSd', 'MetalSd', 'Wd Sdng', 'HdBoard', 'BrkFace', 'VinylSd', 'HdBoard', 'MetalSd', 'HdBoard', 'VinylSd'],
        'SalePrice': [200000, 250000, 190000, 300000, 210000, 230000, 180000, 320000, 190000, 215000],
    }
    df_5 = pl.DataFrame(data_5)
    X_train_5, X_test_5 = split_rows(df_5)

    def find_category_mappings_1(frame, variable, target):
        means = frame.group_by(variable).agg(
            pl.col(target).mean().alias('target_mean')
        )
        return dict(
            zip(
                means.get_column(variable).to_list(),
                means.get_column('target_mean').to_list(),
            )
        )

    def mean_encode(train, test, variable, mean_mapping):
        train_encoded = train.with_columns(
            pl.col(variable)
            .replace_strict(mean_mapping, default=None, return_dtype=pl.Float64)
            .alias(f'{variable}_mean_enc')
        )
        test_encoded = test.with_columns(
            pl.col(variable)
            .replace_strict(mean_mapping, default=None, return_dtype=pl.Float64)
            .alias(f'{variable}_mean_enc')
        )
        return train_encoded, test_encoded

    for _variable in ['Neighborhood', 'Exterior1st']:
        mappings_5 = find_category_mappings_1(X_train_5, _variable, 'SalePrice')
        X_train_5, X_test_5 = mean_encode(
            X_train_5, X_test_5, _variable, mappings_5
        )
    print('Mean Encoding with Polars:\n', X_train_5.head())

    _mean_plot_data = []
    for _encoded_variable in ['Neighborhood_mean_enc', 'Exterior1st_mean_enc']:
        _means = (
            X_train_5.group_by(_encoded_variable)
            .agg(pl.col('SalePrice').mean().alias('mean_sale_price'))
            .sort(_encoded_variable)
        )
        _mean_plot_data.append(
            _means.rename({_encoded_variable: 'encoded_category'}).with_columns(
                pl.lit(_encoded_variable.removesuffix('_mean_enc')).alias('feature')
            )
        )
    _mean_plot_data = pl.concat(_mean_plot_data)
    px.line(
        _mean_plot_data,
        x='encoded_category',
        y='mean_sale_price',
        color='feature',
        markers=True,
        title='Mean target by mean-encoded feature',
        labels={
            'encoded_category': 'Encoded category',
            'mean_sale_price': 'Mean SalePrice',
            'feature': 'Feature',
        },
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In this example, mean encoding replaces each category with its training-set mean target value. Categories absent from the training set remain null in the test set.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Probability Ratio Encoding

    Probability ratio encoding replaces categories with the ratio of the probability of the target being 1 to the probability of the target being 0 for each category. Smoothing prevents a zero denominator and makes the encoding more stable.

    Below is an example of probability ratio encoding using Polars.
    """)
    return


@app.cell
def _(pl, px, split_rows):
    data_6 = {
        'Neighborhood': ['OldTown', 'CollgCr', 'Somerst', 'NAmes', 'OldTown', 'CollgCr', 'Edwards', 'NAmes', 'Edwards', 'OldTown'],
        'Exterior1st': ['VinylSd', 'MetalSd', 'Wd Sdng', 'HdBoard', 'BrkFace', 'VinylSd', 'HdBoard', 'MetalSd', 'HdBoard', 'VinylSd'],
        'SalePrice': [200000, 250000, 190000, 300000, 210000, 230000, 180000, 320000, 190000, 215000],
    }
    df_6 = pl.DataFrame(data_6).with_columns(
        (pl.col('SalePrice') > 220000).cast(pl.Int8).alias('HighPrice')
    )
    X_train_6, X_test_6 = split_rows(df_6)

    def find_category_mappings_2(frame, variable, target, smoothing=1):
        rates = frame.group_by(variable).agg(
            pl.col(target).mean().alias('target_rate')
        )
        ratios = rates.with_columns(
            (1 - pl.col('target_rate')).alias('non_target_rate'),
            (
                (pl.col('target_rate') + smoothing)
                / (1 - pl.col('target_rate') + smoothing)
            ).alias('ratio'),
        )
        return dict(
            zip(
                ratios.get_column(variable).to_list(),
                ratios.get_column('ratio').to_list(),
            )
        )

    def ratio_encode(train, test, variable, ratio_mapping):
        train_encoded = train.with_columns(
            pl.col(variable)
            .replace_strict(ratio_mapping, default=None, return_dtype=pl.Float64)
            .alias(f'{variable}_ratio_enc')
        )
        test_encoded = test.with_columns(
            pl.col(variable)
            .replace_strict(ratio_mapping, default=None, return_dtype=pl.Float64)
            .alias(f'{variable}_ratio_enc')
        )
        return train_encoded, test_encoded

    for _variable in ['Neighborhood', 'Exterior1st']:
        mappings_6 = find_category_mappings_2(X_train_6, _variable, 'HighPrice')
        X_train_6, X_test_6 = ratio_encode(
            X_train_6, X_test_6, _variable, mappings_6
        )
    print('Probability Ratio Encoding with Polars:\n', X_train_6.head())


    _ratio_plot_data = []
    for _encoded_variable in ['Neighborhood_ratio_enc', 'Exterior1st_ratio_enc']:
        _means = (
            X_train_6.group_by(_encoded_variable)
            .agg(pl.col('HighPrice').mean().alias('mean_high_price'))
            .sort(_encoded_variable)
        )
        _ratio_plot_data.append(
            _means.rename({_encoded_variable: 'encoded_category'}).with_columns(
                pl.lit(_encoded_variable.removesuffix('_ratio_enc')).alias('feature')
            )
        )
    _ratio_plot_data = pl.concat(_ratio_plot_data)
    px.line(
        _ratio_plot_data,
        x='encoded_category',
        y='mean_high_price',
        color='feature',
        markers=True,
        title='Mean target rate by probability-ratio encoded feature',
        labels={
            'encoded_category': 'Encoded category',
            'mean_high_price': 'Mean HighPrice',
            'feature': 'Feature',
        },
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Smoothing avoids division by zero and provides meaningful ratios for categories with extreme target proportions. Encodings are learned from the training set and applied to both splits.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Weight of Evidence (WoE) Encoding
    Weight of Evidence (WoE) encoding was developed primarily for the credit and financial industries to help build predictive models for evaluating the risk of loan default. WoE measures the strength of a grouping technique to separate good and bad risk. It is well suited for logistic regression because it creates a monotonic relationship between the target and the independent variables.

    Below is an example of Weight of Evidence encoding using Polars.
    """)
    return


@app.cell
def _(pl, split_rows):
    data_7 = {
        'Neighborhood': ['OldTown', 'CollgCr', 'Somerst', 'NAmes', 'OldTown', 'CollgCr', 'Edwards', 'NAmes', 'Edwards', 'OldTown'],
        'Exterior1st': ['VinylSd', 'MetalSd', 'Wd Sdng', 'HdBoard', 'BrkFace', 'VinylSd', 'HdBoard', 'MetalSd', 'HdBoard', 'VinylSd'],
        'SalePrice': [200000, 250000, 190000, 300000, 210000, 230000, 180000, 320000, 190000, 215000],
    }
    df_7 = pl.DataFrame(data_7).with_columns(
        (pl.col('SalePrice') > 220000).cast(pl.Int8).alias('HighPrice')
    )
    X_train_7, X_test_7 = split_rows(df_7)

    def calculate_woe(frame, variable, target, smoothing=0.5):
        rates = frame.group_by(variable).agg(
            pl.col(target).mean().alias('target_rate')
        )
        woe_values = rates.with_columns(
            (
                (pl.col('target_rate') + smoothing)
                / (1 - pl.col('target_rate') + smoothing)
            )
            .log()
            .alias('woe')
        )
        return dict(
            zip(
                woe_values.get_column(variable).to_list(),
                woe_values.get_column('woe').to_list(),
            )
        )

    def woe_encode(train, test, variable, woe_mapping):
        train_encoded = train.with_columns(
            pl.col(variable)
            .replace_strict(woe_mapping, default=None, return_dtype=pl.Float64)
            .alias(f'{variable}_woe_enc')
        )
        test_encoded = test.with_columns(
            pl.col(variable)
            .replace_strict(woe_mapping, default=None, return_dtype=pl.Float64)
            .alias(f'{variable}_woe_enc')
        )
        return train_encoded, test_encoded

    for _variable in ['Neighborhood', 'Exterior1st']:
        woe_mappings = calculate_woe(X_train_7, _variable, 'HighPrice')
        X_train_7, X_test_7 = woe_encode(
            X_train_7, X_test_7, _variable, woe_mappings
        )
    print('Weight of Evidence Encoding with Polars:\n', X_train_7.head())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In this example, Weight of Evidence (WoE) values are learned from the training-set target proportions and mapped to both splits.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Engineering Rare Categories
    Rare categories within categorical variables can cause issues during model training and scoring. To mitigate this, infrequent categories can be grouped under a new category called 'Rare' or 'Other'.

    The example below learns the frequency threshold from the training set and applies the same category mapping to both splits.
    """)
    return


@app.cell
def _(pl, px, split_rows):
    data_8 = {
        'Neighborhood': ['OldTown', 'CollgCr', 'Somerst', 'NAmes', 'OldTown', 'CollgCr', 'Edwards', 'NAmes', 'Edwards', 'OldTown'],
        'Exterior1st': ['VinylSd', 'MetalSd', 'Wd Sdng', 'HdBoard', 'BrkFace', 'VinylSd', 'HdBoard', 'MetalSd', 'HdBoard', 'VinylSd'],
        'Exterior2nd': ['VinylSd', 'MetalSd', 'Wd Sdng', 'HdBoard', 'BrkFace', 'VinylSd', 'HdBoard', 'MetalSd', 'HdBoard', 'VinylSd'],
        'SalePrice': [200000, 250000, 190000, 300000, 210000, 230000, 180000, 320000, 190000, 215000],
    }
    df_8 = pl.DataFrame(data_8)
    X_train_8, X_test_8 = split_rows(df_8.drop('SalePrice'))
    print('Original dataset:\n', X_train_8)

    def rare_encoding(train, test, variables_list, tolerance):
        train_encoded = train
        test_encoded = test
        for variable in variables_list:
            frequencies = train_encoded.group_by(variable).len().with_columns(
                (pl.col('len') / train_encoded.height).alias('frequency')
            )
            rare_categories = (
                frequencies.filter(pl.col('frequency') < tolerance)
                .get_column(variable)
                .to_list()
            )
            replacement = pl.when(pl.col(variable).is_in(rare_categories)).then(
                pl.lit('Rare')
            ).otherwise(pl.col(variable)).alias(variable)
            train_encoded = train_encoded.with_columns(replacement)
            test_encoded = test_encoded.with_columns(replacement)
        return train_encoded, test_encoded

    variables = ['Neighborhood', 'Exterior1st', 'Exterior2nd']
    X_train_enc, X_test_enc = rare_encoding(X_train_8, X_test_8, variables, 0.3)
    print('Engineering Rare Categories with Polars:\n', X_train_enc.head())

    _rare_plot_data = []
    for column in variables:
        for stage, frame in [
            ('Before encoding', X_train_8),
            ('After encoding', X_train_enc),
        ]:
            _distribution = (
                frame.group_by(column)
                .len()
                .with_columns((pl.col('len') / frame.height).alias('frequency'))
                .rename({column: 'category'})
                .with_columns(
                    pl.lit(column).alias('feature'),
                    pl.lit(stage).alias('stage'),
                )
                .select('category', 'frequency', 'feature', 'stage')
                .sort('frequency')
            )
            _rare_plot_data.append(_distribution)
    _rare_plot_data = pl.concat(_rare_plot_data)
    _rare_figure = px.bar(
        _rare_plot_data,
        x='category',
        y='frequency',
        color='stage',
        facet_col='feature',
        barmode='group',
        title='Category frequencies before and after rare encoding',
        labels={
            'category': 'Category',
            'frequency': 'Frequency',
            'stage': 'Encoding stage',
            'feature': 'Feature',
        },
    )
    _rare_figure.add_hline(y=0.3, line_color='red')
    _rare_figure
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This example groups categories that occur in less than 30% of the training data and applies that same mapping to the test set.
    """)
    return


if __name__ == "__main__":
    app.run()
