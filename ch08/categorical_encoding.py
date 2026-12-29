import marimo

__generated_with = "0.26.0"
app = marimo.App()


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    # ----------------------------------------
    # filename categorical_encoding.ipynb
    # author Partha Deka
    # revision 1.0
    # revision history 1.0 - initial script
    # ----------------------------------------
    return


app._unparsable_cell(
    r"""
    ## Chapter 8
    ### Categorical Encoding Techiques
    This notebook is a companion to the book XGBoost for Regression Predictive Modeling and Time Series Analysis. This chapter is a hands on guide for various categorical encoding techniques designed to give you hands-on experience with various categorical encoding techniques

    ### In this notebook we walk through the following encoding techniques for categorical data:

    - One Hot Encoding
    - One Hot encoding with Frequent Categories
    - Count or Frequency Encoding
    - Integer Encoding
    - Ordered Integer Encoding
    - Mean Encoding
    - Probability Ration Encoding
    - Weight of Evidence Encoding
    - Engineering Rare Categories
    """,
    name="_",
)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### One Hot Encoding

    One hot encoding is a method used to transform categorical variables into binary vectors. This technique creates boolean columns for each category, assigning a value of 1 if the observation matches the category and 0 otherwise. For instance, the variable "Gender" with categories 'female' and 'male' can be encoded into "female" (1 if female, 0 otherwise) and "male" (1 if male, 0 otherwise). Similarly, for the variable "Color" with values 'red', 'blue', and 'green', we create three binary variables: "red", "blue", and "green".

    To minimize redundancy, we often use \(k-1\) binary variables for a categorical variable with \(k\) categories. For example, "Color" can be represented by "red" and "blue", with "green" implied when both are 0. This approach reduces the feature space while retaining all the information. However, encoding into \(k\) variables is sometimes necessary for tree-based algorithms or feature selection processes.

    One hot encoding is simple and effective but can expand the feature space, which might introduce redundancy and complicate model training and interpretation.
    """)


@app.cell
def _():
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder

    # Sample data
    data = {
        'Gender': ['male', 'female', 'female', 'male'],
        'Color': ['red', 'blue', 'green', 'red']
    }
    df = pd.DataFrame(data)

    # Split data
    X_train, X_test = train_test_split(df, test_size=0.5, random_state=0)

    # Pandas one hot encoding
    pd_encoded = pd.get_dummies(X_train, drop_first=True)
    print("Pandas One Hot Encoding:\n", pd_encoded)

    # Scikit-learn one hot encoding
    encoder = OneHotEncoder(drop='first', sparse_output=False)
    encoder.fit(X_train)
    sk_encoded = encoder.transform(X_train)
    sk_encoded_df = pd.DataFrame(sk_encoded, columns=encoder.get_feature_names_out())
    print("Scikit-learn One Hot Encoding:\n", sk_encoded_df)
    return OneHotEncoder, X_train, pd, train_test_split


@app.cell
def _(X_train):
    print(X_train)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In this example, we demonstrate one hot encoding using pandas and Scikit-learn. Each method effectively encodes categorical variables while highlighting the simplicity and potential redundancy issues of one hot encoding.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### One Hot Encoding of Frequent Categories
    High cardinality and rare labels in categorical variables can lead to overfitting or difficulties in scoring unseen categories. One hot encoding of the most frequent categories mitigates these issues by creating binary variables for only the top categories, effectively grouping less common categories into a single category.

    This approach avoids dramatically expanding the feature space and is straightforward to implement. It is particularly useful in situations where a few categories dominate. While it may not capture the full information of less common labels, it strikes a balance between simplicity and effectiveness.

    Below is an example of one hot encoding for the most frequent categories using pandas and Scikit-learn.
    """)


@app.cell
def _(OneHotEncoder, pd, train_test_split):
    data_1 = {'Neighborhood': ['OldTown', 'CollgCr', 'Somerst', 'NAmes', 'OldTown', 'CollgCr', 'Edwards', 'NAmes', 'Edwards', 'OldTown'], 'SalePrice': [200000, 250000, 190000, 300000, 210000, 230000, 180000, 320000, 190000, 215000]}
    df_1 = pd.DataFrame(data_1)
    print(df_1)
    X_train_1, X_test_1, y_train, y_test = train_test_split(df_1[['Neighborhood']], df_1['SalePrice'], test_size=0.5, random_state=0)
    # Sample data
    print(X_train_1)

    def calculate_top_categories(df, variable, how_many=2):
        return [x for x in df[variable].value_counts().sort_values(ascending=False).head(how_many).index]
    top_categories = calculate_top_categories(X_train_1, 'Neighborhood')

    def one_hot_encode(train, test, variable, top_x_labels):
    # Separate into training and testing sets
        for label in top_x_labels:
            train[variable + '_' + label] = (train[variable] == label).astype(int)
            test[variable + '_' + label] = (test[variable] == label).astype(int)
        return (train, test)
    # Calculate top categories
    X_train_encoded, X_test_encoded = one_hot_encode(X_train_1, X_test_1, 'Neighborhood', top_categories)
    print('Pandas One Hot Encoding of Frequent Categories:\n', X_train_encoded)
    encoder_1 = OneHotEncoder(categories=[top_categories], sparse_output=False, handle_unknown='ignore')
    encoder_1.fit(X_train_1[['Neighborhood']])
    sk_encoded_1 = encoder_1.transform(X_train_1[['Neighborhood']])
    # One hot encode top categories
    sk_encoded_df_1 = pd.DataFrame(sk_encoded_1, columns=encoder_1.get_feature_names_out(['Neighborhood']))
    # Scikit-learn one hot encoding of top categories
    print('Scikit-learn One Hot Encoding of Frequent Categories:\n', sk_encoded_df_1)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Integer Encoding
    Integer encoding replaces categories with unique integers, from 0 to 𝑛−1 where n is the number of distinct categories. This encoding method is straightforward and does not expand the feature space. While it does not capture any inherent relationships between categories, it allows for quick benchmarking of machine learning models and works well with tree-based models.

    Below is an example of integer encoding using pandas and Scikit-learn.
    """)


@app.cell
def _(pd, train_test_split):
    from sklearn.preprocessing import LabelEncoder
    data_2 = {'Neighborhood': ['OldTown', 'CollgCr', 'Somerst', 'NAmes', 'OldTown', 'CollgCr', 'Edwards', 'NAmes', 'Edwards', 'OldTown'], 'SalePrice': [200000, 250000, 190000, 300000, 210000, 230000, 180000, 320000, 190000, 215000]}
    df_2 = pd.DataFrame(data_2)
    X_train_2, X_test_2, y_train_1, y_test_1 = train_test_split(df_2[['Neighborhood']], df_2['SalePrice'], test_size=0.5, random_state=0)
    # Sample data
    le = LabelEncoder()
    X_train_2['Neighborhood_enc'] = le.fit_transform(X_train_2['Neighborhood'])
    X_test_2['Neighborhood_enc'] = X_test_2['Neighborhood'].apply(lambda x: le.transform([x])[0] if x in le.classes_ else -1)
    print('Pandas Integer Encoding:\n', X_train_2)
    print('Pandas Integer Encoding Test Set:\n', X_test_2)
    from collections import defaultdict
    # Separate into training and testing sets
    d = defaultdict(LabelEncoder)
    X_train_2['Neighborhood_enc'] = d['Neighborhood'].fit_transform(X_train_2['Neighborhood'])
    # Integer encoding with pandas
    X_test_2['Neighborhood_enc'] = X_test_2['Neighborhood'].apply(lambda x: d['Neighborhood'].transform([x])[0] if x in d['Neighborhood'].classes_ else -1)
    print('Scikit-learn Integer Encoding:\n', X_train_2)
    # Handle unseen labels in the test set by assigning -1
    # Integer encoding with Scikit-learn for multiple columns
    # Create a dictionary to hold label encoders for each column
    # Apply label encoder to each column
    print('Scikit-learn Integer Encoding Test Set:\n', X_test_2)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In this example, we demonstrate integer encoding using pandas and Scikit-learn. Integer encoding replaces categories with unique integers, making it simple and effective for non-linear models.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Count or Frequency Encoding
    Count or frequency encoding replaces categories with their count or frequency in the dataset. For example, if 10 out of 100 observations are 'blue', 'blue' is replaced with 10 in count encoding or 0.1 in frequency encoding. This technique captures the representation of each label, making it simple and effective without expanding the feature space.

    However, it can lose valuable information if different categories have the same count or frequency. For instance, if both 'blue' and 'red' appear 10 times, they will be encoded identically.

    Below is an example of count and frequency encoding using pandas.
    """)


@app.cell
def _(pd, train_test_split):
    data_3 = {'Neighborhood': ['OldTown', 'CollgCr', 'Somerst', 'NAmes', 'OldTown', 'CollgCr', 'Edwards', 'NAmes', 'Edwards', 'OldTown'], 'Exterior1st': ['VinylSd', 'MetalSd', 'Wd Sdng', 'HdBoard', 'BrkFace', 'VinylSd', 'HdBoard', 'MetalSd', 'HdBoard', 'VinylSd'], 'SalePrice': [200000, 250000, 190000, 300000, 210000, 230000, 180000, 320000, 190000, 215000]}
    df_3 = pd.DataFrame(data_3)
    X_train_3, X_test_3, y_train_2, y_test_2 = train_test_split(df_3[['Neighborhood', 'Exterior1st']], df_3['SalePrice'], test_size=0.5, random_state=0)
    # Sample data
    count_map = X_train_3['Neighborhood'].value_counts().to_dict()
    X_train_3['Neighborhood_count'] = X_train_3['Neighborhood'].map(count_map)
    X_test_3['Neighborhood_count'] = X_test_3['Neighborhood'].map(count_map).fillna(0)
    print('Pandas Count Encoding:\n', X_train_3)
    frequency_map = (X_train_3['Exterior1st'].value_counts() / len(X_train_3)).to_dict()
    X_train_3['Exterior1st_freq'] = X_train_3['Exterior1st'].map(frequency_map)
    X_test_3['Exterior1st_freq'] = X_test_3['Exterior1st'].map(frequency_map).fillna(0)
    # Separate into training and testing sets
    # Count encoding with pandas
    # Frequency encoding with pandas
    print('Pandas Frequency Encoding:\n', X_train_3)  # Handle unseen labels


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In this example, we demonstrate count and frequency encoding using pandas. These methods replace categories with their respective counts or frequencies, making them simple and effective for many applications.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Ordered Integer Encoding
    Ordered integer encoding replaces categories with integers based on the order of a target variable, often the mean of the target variable within each category. This method ensures a monotonic relationship between the encoded variable and the target, which can be beneficial for linear models.

    Below is an example of ordered integer encoding using pandas.
    """)


@app.cell
def _(pd, train_test_split):
    import matplotlib.pyplot as plt
    data_4 = {'Neighborhood': ['OldTown', 'CollgCr', 'Somerst', 'NAmes', 'OldTown', 'CollgCr', 'Edwards', 'NAmes', 'Edwards', 'OldTown'], 'Exterior1st': ['VinylSd', 'MetalSd', 'Wd Sdng', 'HdBoard', 'BrkFace', 'VinylSd', 'HdBoard', 'MetalSd', 'HdBoard', 'VinylSd'], 'SalePrice': [200000, 250000, 190000, 300000, 210000, 230000, 180000, 320000, 190000, 215000]}
    df_4 = pd.DataFrame(data_4)
    X_train_4, X_test_4 = train_test_split(df_4, test_size=0.5, random_state=0)
    # Sample data

    def find_category_mappings(df, variable, target):
        ordered_labels = df.groupby([variable])[target].mean().sort_values().index
        return {k: i for i, k in enumerate(ordered_labels, 0)}

    def integer_encode(train, test, variable, ordinal_mapping):
        train[variable + '_enc'] = train[variable].map(ordinal_mapping)
    # Separate into training and testing sets
        test[variable + '_enc'] = test[variable].map(ordinal_mapping)
        return (train, test)
    # Function to calculate mean target value for each category and create mapping
    mappings = find_category_mappings(X_train_4, 'Neighborhood', 'SalePrice')
    X_train_4, X_test_4 = integer_encode(X_train_4, X_test_4, 'Neighborhood', mappings)
    mappings = find_category_mappings(X_train_4, 'Exterior1st', 'SalePrice')
    X_train_4, X_test_4 = integer_encode(X_train_4, X_test_4, 'Exterior1st', mappings)
    # Function to apply the mapping
    print('Ordered Integer Encoding with Pandas:\n', X_train_4.head())
    for var in ['Neighborhood_enc', 'Exterior1st_enc']:
        fig = plt.figure()
        X_train_4.groupby([var])['SalePrice'].mean().plot()
        plt.title(f'Monotonic relationship between {var} and SalePrice')
    # Apply ordered integer encoding
        plt.ylabel('Mean SalePrice')
    # Let's visualize the monotonic relationship
        plt.show()
    return (plt,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In this example, we demonstrate ordered integer encoding using pandas. This method replaces categories with integers based on the order of the mean target value within each category, ensuring a monotonic relationship that is beneficial for linear models.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mean Encoding
    Mean encoding replaces categories with the mean of the target variable within each category. This method ensures a relationship between the encoded variable and the target, which can be beneficial for linear models.

    Below is an example of mean encoding using pandas.
    """)


@app.cell
def _(pd, plt, train_test_split):
    data_5 = {'Neighborhood': ['OldTown', 'CollgCr', 'Somerst', 'NAmes', 'OldTown', 'CollgCr', 'Edwards', 'NAmes', 'Edwards', 'OldTown'], 'Exterior1st': ['VinylSd', 'MetalSd', 'Wd Sdng', 'HdBoard', 'BrkFace', 'VinylSd', 'HdBoard', 'MetalSd', 'HdBoard', 'VinylSd'], 'SalePrice': [200000, 250000, 190000, 300000, 210000, 230000, 180000, 320000, 190000, 215000]}
    df_5 = pd.DataFrame(data_5)
    X_train_5, X_test_5, y_train_3, y_test_3 = train_test_split(df_5, df_5['SalePrice'], test_size=0.5, random_state=0)

    # Sample data
    def find_category_mappings_1(df, variable, target):
        return df.groupby([variable])[target].mean().to_dict()

    def mean_encode(train, test, variable, ordinal_mapping):
        train[variable + '_mean_enc'] = train[variable].map(ordinal_mapping)
        test[variable + '_mean_enc'] = test[variable].map(ordinal_mapping)
        return (train, test)
    # Separate into training and testing sets
    mappings_1 = find_category_mappings_1(X_train_5, 'Neighborhood', 'SalePrice')
    X_train_5, X_test_5 = mean_encode(X_train_5, X_test_5, 'Neighborhood', mappings_1)
    # Function to calculate mean target value for each category and create mapping
    mappings_1 = find_category_mappings_1(X_train_5, 'Exterior1st', 'SalePrice')
    X_train_5, X_test_5 = mean_encode(X_train_5, X_test_5, 'Exterior1st', mappings_1)
    print('Mean Encoding with Pandas:\n', X_train_5.head())
    # Function to apply the mapping
    for var_1 in ['Neighborhood_mean_enc', 'Exterior1st_mean_enc']:
        fig_1 = plt.figure()
        X_train_5.groupby([var_1])['SalePrice'].mean().plot()
        plt.title(f'Monotonic relationship between {var_1} and SalePrice')
        plt.ylabel('Mean SalePrice')
    # Apply mean encoding
    # Let's visualize the monotonic relationship
        plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In this example, we demonstrate mean encoding using pandas. This method replaces categories with the mean of the target value within each category, ensuring a relationship that can be beneficial for linear models.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Probability Ratio Encoding

    Probability ratio encoding replaces categories with the ratio of the probability of the target being 1 to the probability of the target being 0 for each category. This method captures information within the category and creates a monotonic relationship between the variable and the target, making it suitable for linear models.

    Below is an example of probability ratio encoding using pandas.
    """)


@app.cell
def _(pd, plt, train_test_split):
    data_6 = {'Neighborhood': ['OldTown', 'CollgCr', 'Somerst', 'NAmes', 'OldTown', 'CollgCr', 'Edwards', 'NAmes', 'Edwards', 'OldTown'], 'Exterior1st': ['VinylSd', 'MetalSd', 'Wd Sdng', 'HdBoard', 'BrkFace', 'VinylSd', 'HdBoard', 'MetalSd', 'HdBoard', 'VinylSd'], 'SalePrice': [200000, 250000, 190000, 300000, 210000, 230000, 180000, 320000, 190000, 215000]}
    df_6 = pd.DataFrame(data_6)
    df_6['HighPrice'] = (df_6['SalePrice'] > 220000).astype(int)
    X_train_6, X_test_6 = train_test_split(df_6, test_size=0.5, random_state=0)
    # Sample data

    def find_category_mappings_2(df, variable, target, smoothing=1):
        tmp = pd.DataFrame(df.groupby([variable])[target].mean())
        tmp['non-target'] = 1 - tmp[target]
        tmp['ratio'] = (tmp[target] + smoothing) / (tmp['non-target'] + smoothing)
        return tmp['ratio'].to_dict()

    # Binarize target for the purpose of this demonstration
    def ratio_encode(train, test, variable, ordinal_mapping):
        train[variable + '_ratio_enc'] = train[variable].map(ordinal_mapping)
    # Separate into training and testing sets
        test[variable + '_ratio_enc'] = test[variable].map(ordinal_mapping)
        return (train, test)
    # Function to calculate probability ratio for each category with smoothing
    mappings_2 = find_category_mappings_2(X_train_6, 'Neighborhood', 'HighPrice')
    X_train_6, X_test_6 = ratio_encode(X_train_6, X_test_6, 'Neighborhood', mappings_2)
    mappings_2 = find_category_mappings_2(X_train_6, 'Exterior1st', 'HighPrice')
    X_train_6, X_test_6 = ratio_encode(X_train_6, X_test_6, 'Exterior1st', mappings_2)
    print('Probability Ratio Encoding with Pandas:\n', X_train_6.head())
    for var_2 in ['Neighborhood_ratio_enc', 'Exterior1st_ratio_enc']:
    # Function to apply the mapping
        plt.figure()
        X_train_6.groupby([var_2])['HighPrice'].mean().plot()
        plt.title(f'Monotonic relationship between {var_2} and HighPrice')
        plt.ylabel('Mean HighPrice')
        plt.xlabel(var_2)
    # Apply probability ratio encoding
    # Let's visualize the monotonic relationship
        plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This updated example includes smoothing to avoid division by zero, ensuring that the probability ratio encoding works correctly and provides meaningful values for all categories. The visualization should now accurately reflect the monotonic relationship between the encoded variables and the target variable.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Weight of Evidence (WoE) Encoding
    Weight of Evidence (WoE) encoding was developed primarily for the credit and financial industries to help build predictive models for evaluating the risk of loan default. WoE measures the "strength” of a grouping technique to separate good and bad risk. WoE is well suited for Logistic Regression because it creates a monotonic relationship between the target and the independent variables and orders the categories on a "logistic" scale.

    Below is an example of Weight of Evidence encoding using pandas.
    """)


@app.cell
def _(pd, train_test_split):
    import numpy as np
    data_7 = {'Neighborhood': ['OldTown', 'CollgCr', 'Somerst', 'NAmes', 'OldTown', 'CollgCr', 'Edwards', 'NAmes', 'Edwards', 'OldTown'], 'Exterior1st': ['VinylSd', 'MetalSd', 'Wd Sdng', 'HdBoard', 'BrkFace', 'VinylSd', 'HdBoard', 'MetalSd', 'HdBoard', 'VinylSd'], 'SalePrice': [200000, 250000, 190000, 300000, 210000, 230000, 180000, 320000, 190000, 215000]}
    df_7 = pd.DataFrame(data_7)
    df_7['HighPrice'] = (df_7['SalePrice'] > 220000).astype(int)
    X_train_7, X_test_7 = train_test_split(df_7, test_size=0.5, random_state=0)
    # Sample data

    def calculate_woe(df, variable, target, smoothing=0.5):
        tmp = pd.DataFrame(df.groupby([variable])[target].mean())
        tmp['non-target'] = 1 - tmp[target]
        tmp['woe'] = np.log((tmp[target] + smoothing) / (tmp['non-target'] + smoothing))
        return tmp['woe'].to_dict()

    # Binarize target for the purpose of this demonstration
    def woe_encode(train, test, variable, woe_mapping):
        train[variable + '_woe_enc'] = train[variable].map(woe_mapping)
    # Separate into training and testing sets
        test[variable + '_woe_enc'] = test[variable].map(woe_mapping)
        return (train, test)
    # Function to calculate WoE for each category with smoothing
    woe_mappings = calculate_woe(X_train_7, 'Neighborhood', 'HighPrice')
    X_train_7, X_test_7 = woe_encode(X_train_7, X_test_7, 'Neighborhood', woe_mappings)
    # Function to apply WoE mapping
    # Apply WoE encoding
    woe_mappings


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In this example, we demonstrate Weight of Evidence (WoE) encoding using pandas. This method replaces categories with the log of the odds ratio of the target variable within each category, ensuring a monotonic relationship that is beneficial for logistic regression models.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Engineering Rare Categories
    Rare categories within categorical variables are those that appear infrequently in the dataset. These rare categories can cause issues during model training and scoring, as they may lead to overfitting or be unseen in the test set. To mitigate this, rare categories can be grouped under a new category called 'Rare' or 'Other'.

    Below is an example of engineering rare categories using pandas.
    """)


@app.cell
def _(pd, plt, train_test_split):
    data_8 = {'Neighborhood': ['OldTown', 'CollgCr', 'Somerst', 'NAmes', 'OldTown', 'CollgCr', 'Edwards', 'NAmes', 'Edwards', 'OldTown'], 'Exterior1st': ['VinylSd', 'MetalSd', 'Wd Sdng', 'HdBoard', 'BrkFace', 'VinylSd', 'HdBoard', 'MetalSd', 'HdBoard', 'VinylSd'], 'Exterior2nd': ['VinylSd', 'MetalSd', 'Wd Sdng', 'HdBoard', 'BrkFace', 'VinylSd', 'HdBoard', 'MetalSd', 'HdBoard', 'VinylSd'], 'SalePrice': [200000, 250000, 190000, 300000, 210000, 230000, 180000, 320000, 190000, 215000]}
    df_8 = pd.DataFrame(data_8)
    X_train_8, X_test_8, y_train_4, y_test_4 = train_test_split(df_8.drop(columns=['SalePrice']), df_8['SalePrice'], test_size=0.5, random_state=0)
    print('Original dataset:\n', X_train_8)
    # Sample data

    def rare_encoding(df, variables_list, tolerance):
        for variable in variables_list:
            freq = df[variable].value_counts(normalize=True)
            rare_categories = freq[freq < tolerance].index
            df[variable] = df[variable].apply(lambda x: 'Rare' if x in rare_categories else x)
        return df
    variables = ['Neighborhood', 'Exterior1st', 'Exterior2nd']
    # Separate into training and testing sets
    X_train_enc = rare_encoding(X_train_8.copy(), variables, 0.3)
    X_test_enc = rare_encoding(X_test_8.copy(), variables, 0.3)
    print('Engineering Rare Categories with Pandas:\n', X_train_enc.head())
    for col in ['Neighborhood', 'Exterior1st', 'Exterior2nd']:
    # Function to replace rare categories with 'Rare'
        fig_2, ax = plt.subplots(1, 2, figsize=(10, 5))
        X_train_8[col].value_counts(normalize=True).sort_values().plot.bar(ax=ax[0], title=f'{col} before encoding')
        X_train_enc[col].value_counts(normalize=True).sort_values().plot.bar(ax=ax[1], title=f'{col} after encoding')
        ax[0].axhline(y=0.3, color='red')
        ax[1].axhline(y=0.3, color='red')
    # Apply rare encoding to the dataset
    # Let's visualize the distribution of categories before and after rare encoding
        plt.show()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    This example ensures that rare categories are grouped correctly and visualizes the distribution of categories before and after the encoding. The threshold for considering a category as rare is set to 5% in this example
    """)


if __name__ == "__main__":
    app.run()
