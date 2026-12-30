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
    ## Using XGBoost's Feature Importance with the California Housing Dataset
    Note eli5 (explain like I'm 5) library is not working with my stack
    """)
    return


@app.cell
def _():
    import numpy as np
    import plotly.express as px
    import plotly.graph_objects as go
    import plotly.io as pio
    import polars as pl
    import xgboost as xgb
    from sklearn import datasets
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    pio.templates.default = 'simple_white'
    pio.defaults.default_width = 800
    pio.defaults.default_height = 350
    px.defaults.template = 'simple_white'
    px.defaults.width = 800
    px.defaults.height = 350

    housing_x, housing_y = datasets.fetch_california_housing(return_X_y=True)
    feature_names = datasets.fetch_california_housing().feature_names
    housing_data = pl.from_numpy(housing_x, schema=feature_names)

    X_train, X_test, y_train, y_test = train_test_split(
        housing_data,
        housing_y,
        test_size=0.2,
        random_state=42,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train.to_numpy())
    X_test_scaled = scaler.transform(X_test.to_numpy())

    model = xgb.XGBRegressor(objective='reg:squarederror')
    model.fit(X_train_scaled, y_train)

    importance_dict = model.get_booster().get_score(importance_type='gain')
    importance_df = pl.DataFrame(
        {
            'Feature': [
                feature_names[int(key.removeprefix('f'))]
                for key in importance_dict
            ],
            'Importance': list(importance_dict.values()),
        }
    ).sort('Importance', descending=True)

    top_importance_df = importance_df.head(20)
    fig = px.bar(
        top_importance_df,
        x='Importance',
        y='Feature',
        orientation='h',
        title='Top Most Important Features (Gain)',
        labels={'Importance': 'Importance Score (Gain)', 'Feature': 'Feature'},
    )
    fig.update_layout(yaxis={'categoryorder': 'total ascending'})
    fig
    return (
        X_test,
        X_test_scaled,
        X_train,
        X_train_scaled,
        datasets,
        feature_names,
        go,
        model,
        np,
        pl,
        scaler,
        train_test_split,
        y_test,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Using SHAP with the Housing Dataset
    """)
    return


@app.cell
def _(X_test_scaled, X_train_scaled, feature_names, go, model, np, pl):
    import shap

    explainer = shap.Explainer(model, X_train_scaled, feature_names=feature_names)
    shap_values = explainer(X_test_scaled)

    first_values = shap_values.values[0]
    first_features = X_test_scaled[0]
    waterfall_df = pl.DataFrame(
        {
            'Feature': feature_names,
            'SHAP Value': first_values,
            'Feature Value': first_features,
        }
    ).sort('SHAP Value', descending=True)

    waterfall_colors = [
        '#ef553b' if value < 0 else '#636efa'
        for value in waterfall_df['SHAP Value'].to_list()
    ]
    waterfall_fig = go.Figure(
        go.Bar(
            x=waterfall_df['Feature'].to_list(),
            y=waterfall_df['SHAP Value'].to_list(),
            marker={'color': waterfall_colors},
            customdata=waterfall_df['Feature Value'].to_list(),
            hovertemplate='Feature: %{x}<br>SHAP: %{y:.4f}<br>Feature value: %{customdata:.4f}<extra></extra>',
        )
    )
    waterfall_fig.update_layout(
        title='SHAP Values for the First Test Prediction',
        xaxis_title='Feature',
        yaxis_title='SHAP Value',
    )

    summary_traces = []
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    summary_order = np.argsort(mean_abs)[::-1][:20]
    _rng = np.random.default_rng(42)

    for _position, _index in enumerate(summary_order):
        _values = shap_values.values[:, _index]
        _feature_values = X_test_scaled[:, _index]
        _low, _high = np.percentile(_feature_values, [5, 95])
        _colors = (
            np.clip((_feature_values - _low) / (_high - _low), 0, 1)
            if _high > _low else np.full(len(_values), 0.5)
        )

        _bins = np.digitize(_values, np.histogram_bin_edges(_values, bins=60))
        _offsets = np.zeros(len(_values))
        for _bin in np.unique(_bins):
            _members = _rng.permutation(np.flatnonzero(_bins == _bin))
            _spacing = min(0.08, 0.7 / max(len(_members), 1))
            _offsets[_members] = (
                np.arange(len(_members)) - (len(_members) - 1) / 2
            ) * _spacing

        summary_traces.append(
            go.Scatter(
                x=_values,
                y=len(summary_order) - 1 - _position + _offsets,
                mode='markers',
                name=feature_names[_index],
                customdata=_feature_values,
                marker={
                    'size': 5,
                    'color': _colors,
                    'coloraxis': 'coloraxis',
                },
                hovertemplate=(
                    'Feature: %{fullData.name}<br>'
                    'SHAP: %{x:.4f}<br>'
                    'Feature value: %{customdata:.4f}<extra></extra>'
                ),
            )
        )

    summary_fig = go.Figure(summary_traces)
    summary_fig.add_vline(x=0, line_color='gray')
    summary_fig.update_layout(
        showlegend=False,
        title='SHAP Summary',
        xaxis_title='SHAP value (impact on model output)',
        yaxis={
            'tickmode': 'array',
            'tickvals': list(range(len(summary_order))),
            'ticktext': [feature_names[i] for i in summary_order[::-1]],
        },
        coloraxis={
            'colorscale': [[0, '#008bfb'], [1, '#ff0051']],
            'cmin': 0,
            'cmax': 1,
            'colorbar': {
                'title': 'Feature value',
                'tickvals': [0, 1],
                'ticktext': ['Low', 'High'],
            },
        },
    )
    summary_fig

    return


@app.cell
def _(X_test, X_train, go, model, scaler):
    import lime
    import lime.lime_tabular

    def predict_fn(values):
        scaled_values = scaler.transform(values)
        return model.predict(scaled_values).flatten()

    lime_explainer = lime.lime_tabular.LimeTabularExplainer(
        X_train.to_numpy(),
        feature_names=X_train.columns,
        mode='regression',
        discretize_continuous=False,
    )
    lime_explanation = lime_explainer.explain_instance(
        X_test.to_numpy()[0],    # value in [] is the test instance's index
        predict_fn,
        num_features=5,
    )

    lime_items = lime_explanation.as_map()[1]
    lime_labels = [X_test.columns[index] for index, _ in lime_items]
    lime_values = [value for _, value in lime_items]
    lime_feature_values = [
        f'{X_test.to_numpy()[0, index]:.2f}'
        for index, _ in lime_items
    ]
    lime_colors = ['#1f77b4' if value < 0 else '#ff7f0e' for value in lime_values]

    lime_fig = go.Figure()

    lime_fig.add_trace(go.Indicator(
        mode='number+gauge',
        value=lime_explanation.predicted_value,
        gauge={
            'shape': 'bullet',
            'axis': {'range': [lime_explanation.min_value, lime_explanation.max_value]},
            'bar': {'color': '#ff7f0e'},
        },
        domain={'x': [0, 0.25], 'y': [0.35, 0.65]},
    ))

    lime_fig.add_trace(go.Bar(
        x=lime_values,
        y=lime_labels,
        orientation='h',
        marker={'color': lime_colors},
        text=[f'{abs(value):.2f}' for value in lime_values],
        textposition='outside',
    ))

    lime_fig.add_trace(go.Table(
        domain={'x': [0.75, 1], 'y': [0, 1]},
        header={'values': ['Feature', 'Value']},
        cells={
            'values': [lime_labels, lime_feature_values],
            'fill_color': [lime_colors, lime_colors],
            'font': {'color': 'white'},
        },
    ))
    lime_fig.update_traces(
        domain={'x': [0.02, 0.23], 'y': [0.42, 0.65]},
        selector={'type': 'indicator'},
    )
    lime_fig.update_traces(
        domain={'x': [0.80, 1], 'y': [0.10, 0.90]},
        header_height=25,
        cells_height=23,
        selector={'type': 'table'},
    )

    _limit =1.5

    lime_fig.update_layout(
        width=800,
        height=230,
        margin={'l': 20, 'r': 20, 't': 35, 'b': 20},
        xaxis={
            'domain': [0.38, 0.68],
            'range': [-_limit, _limit],
            'showticklabels': True,
            'showgrid': False,
            'zeroline': True,
            'zerolinecolor': 'black',
        },
        yaxis={
            'domain': [0.12, 0.85],
            'autorange': 'reversed',
            'showgrid': False,
        },
        annotations=[
            {'x': 0.39, 'y': 1, 'xref': 'paper', 'yref': 'paper',
             'text': 'negative', 'showarrow': False, 'font': {'color': '#1f77b4'}},
            {'x': 0.67, 'y': 1, 'xref': 'paper', 'yref': 'paper',
             'text': 'positive', 'showarrow': False, 'font': {'color': '#ff7f0e'}},
            {'x': 0.0, 'y': 1, 'xref': 'paper', 'yref': 'paper',
            'text': 'Predicted Value [1: $100K]', 'showarrow': False,
            'xanchor': 'left'},
        ],
        bargap=0.35,
        showlegend=False,
    )
    lime_fig


    return


@app.cell
def _(X_test, X_test_scaled, go, model, permutation_importance, pl, y_test):
    # from sklearn.inspection import permutation_importance

    _permutation = permutation_importance(
        model, X_test_scaled, y_test, random_state=42
    )

    importance = pl.DataFrame({
        'Feature': X_test.columns,
        'Importance': _permutation.importances_mean,
        'Std': _permutation.importances_std,
    }).sort('Importance')

    _fig = go.Figure(go.Bar(
        x=importance['Importance'].to_list(),
        y=importance['Feature'].to_list(),
        error_x={'array': importance['Std'].to_list()},
        orientation='h',
    ))
    _fig.update_layout(title='Permutation Feature Importance')
    _fig
    return


@app.cell
def _(X_test, X_test_scaled, model, y_test):
    # eli5 is not working with my versions of scikit-learn, and python 3.15
    import eli5
    from eli5.sklearn import PermutationImportance

    # Fit the permutation importance model
    perm = PermutationImportance(model, random_state=42).fit(X_test_scaled, y_test)

    # Display feature importance using ELI5
    eli5.show_weights(perm, feature_names=X_test.columns.tolist())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Using Permutation Importance to Explain XGBoost Models
    """)
    return


@app.cell
def _(X_test, X_test_scaled, go, model, pl, y_test):
    from sklearn.inspection import permutation_importance

    permutation = permutation_importance(
        model,
        X_test_scaled,
        y_test,
        random_state=42,
    )
    permutation_df = pl.DataFrame(
        {
            'Feature': X_test.columns,
            'Importance': permutation.importances_mean,
        }
    ).sort('Importance', descending=True)

    permutation_fig = go.Figure(
        go.Bar(
            x=permutation_df['Importance'].to_list(),
            y=permutation_df['Feature'].to_list(),
            orientation='h',
            error_x={'array': permutation.importances_std.tolist()},
        )
    )
    permutation_fig.update_layout(
        title='Permutation Feature Importance',
        xaxis_title='Mean Importance',
        yaxis={'categoryorder': 'total ascending'},
    )
    return (permutation_importance,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Partial Dependence Plot implementation on the Housing Dataset
    """)
    return


@app.cell
def _(datasets, pl, train_test_split):
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.inspection import partial_dependence

    _housing_x, _housing_y = datasets.fetch_california_housing(return_X_y=True)
    _feature_names = datasets.fetch_california_housing().feature_names
    _housing_data = pl.from_numpy(_housing_x, schema=_feature_names)
    X_train_1, X_test_1, y_train_1, y_test_1 = train_test_split(
        _housing_data,
        _housing_y,
        test_size=0.2,
        random_state=42,
    )

    gbr = GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42,
    )
    gbr.fit(X_train_1.to_numpy(), y_train_1)

    feature_importances_df = pl.DataFrame(
        {
            'Feature': _feature_names,
            'Importance': gbr.feature_importances_,
        }
    )
    top_features = (
        feature_importances_df
        .sort('Importance', descending=True)
        .head(6)
    )

    top_feature_names = top_features['Feature'].to_list()
    top_features_indices = [
        _feature_names.index(feature)
        for feature in top_feature_names
    ]

    _pdp_results = [
        partial_dependence(
            gbr,
            X_train_1.to_numpy(),
            features=[_index],
            grid_resolution=50,
        )
        for _index in top_features_indices
    ]
    pdp_results = {
        'grid_values': [result['grid_values'][0] for result in _pdp_results],
        'average': [result['average'][0] for result in _pdp_results],
    }
    print(top_features)
    return pdp_results, top_feature_names


@app.cell
def _(go, pdp_results, top_feature_names):
    from plotly.subplots import make_subplots

    pdp_fig = make_subplots(
        rows=3,
        cols=2,
        shared_yaxes=True,
    )

    for position, feature_name in enumerate(top_feature_names):
        row = position // 2 + 1
        col = position % 2 + 1
        pdp_fig.add_trace(
            go.Scatter(
                x=pdp_results['grid_values'][position],
                y=pdp_results['average'][position],
                mode='lines',
                name=feature_name,
                line={'color': '#636efa'},
                showlegend=False,
            ),
            row=row,
            col=col,
        )
        if col == 1:
            pdp_fig.update_yaxes(title_text='Partial Dependence', row=row, col=col)
        pdp_fig.update_xaxes(title_text=feature_name, row=row, col=col)

    pdp_fig.update_layout(
        title='Top 6 Partial Dependence Plots',
        height=800,
        width=800,
    )
    return


if __name__ == "__main__":
    app.run()
