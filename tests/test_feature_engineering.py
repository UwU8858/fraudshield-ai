import numpy as np
import pandas as pd

from feature_engineering import (
    GRUPOS_V,
    agrupar_transform,
    encontrar_top_optimo_fit,
    fit_feature_engineering,
    limpiar_nombre_columna,
    transform_feature_engineering,
)


def _toy_df(n=40, seed=0):
    rng = np.random.default_rng(seed)
    cols = {c: rng.normal(size=n) for grp in GRUPOS_V.values() for c in grp}
    df = pd.DataFrame(cols)
    df.loc[:5, 'V1'] = np.nan   # first column of group 8 -> missing flag
    df['P_emaildomain'] = rng.choice(['a.com', 'b.com', 'c.com', None], n)
    df['R_emaildomain'] = rng.choice(['a.com', 'b.com', None], n)
    for c in ['DeviceInfo', 'id_30', 'id_31', 'id_33']:
        df[c] = rng.choice(['x', 'y', 'z', None], n)
    df['card1'] = rng.choice([1, 2, 3], n)
    df['TransactionAmt'] = rng.uniform(5, 500, n)
    return df


def test_limpiar_nombre_columna():
    assert limpiar_nombre_columna('id-30 (x)/y') == 'id_30__x__y'


def test_agrupar_transform():
    s = pd.Series(['a', 'b', None, 'zzz'])
    assert agrupar_transform(s, ['a', 'b']).tolist() == ['a', 'b', 'sin_dato', 'otros']


def test_top_optimo_returns_most_frequent_first():
    s = pd.Series(['a'] * 50 + ['b'] * 30 + ['c'] * 1)
    assert encontrar_top_optimo_fit(s)[0] == 'a'


def test_transform_uses_only_train_statistics():
    train, test = _toy_df(seed=1), _toy_df(seed=2)
    stats = fit_feature_engineering(train, GRUPOS_V)
    out = transform_feature_engineering(test, stats, GRUPOS_V)
    # imputation uses TRAIN medians, not test's
    assert out['V1'].isna().sum() == 0
    assert out.loc[0, 'V1'] == stats['medianas_v']['V1']
    # missing flag computed from the raw value
    assert out.loc[0, 'v_grp8_is_missing'] == 1
    assert 'amt_relative_to_card' in out.columns
    assert out['amt_relative_to_card'].notna().all()
    # input not mutated
    assert test['V1'].isna().sum() > 0


def test_unseen_card_falls_back_to_one():
    train = _toy_df(seed=1)
    stats = fit_feature_engineering(train, GRUPOS_V)
    test = _toy_df(seed=2)
    test['card1'] = 999
    out = transform_feature_engineering(test, stats, GRUPOS_V)
    assert (out['amt_relative_to_card'] == 1.0).all()


def _transform_referencia(df_raw, stats, grupos_v):
    """The original, column-by-column implementation; kept here as the reference."""
    df_out = df_raw.copy()
    for grp_name, cols in grupos_v.items():
        df_out[f'{grp_name}_is_missing'] = df_out[cols[0]].isnull().astype(int)
    df_out[stats['v_cols']] = df_out[stats['v_cols']].fillna(stats['medianas_v'])
    df_out['P_emaildomain_grouped'] = agrupar_transform(df_out['P_emaildomain'], stats['top_p_email'])
    df_out['R_emaildomain_grouped'] = agrupar_transform(df_out['R_emaildomain'], stats['top_r_email'])
    for col in ['DeviceInfo', 'id_30', 'id_31', 'id_33']:
        df_out[f'{col}_grouped'] = agrupar_transform(df_out[col], stats[f'top_{col}'])
    df_out['amt_relative_to_card'] = df_out['TransactionAmt'] / df_out['card1'].map(stats['mediana_por_tarjeta'])
    df_out['amt_relative_to_card'] = df_out['amt_relative_to_card'].fillna(1.0)
    return df_out


def test_vectorized_transform_equals_the_reference_implementation():
    import warnings
    train, test = _toy_df(seed=3), _toy_df(seed=4)
    rng = np.random.default_rng(5)
    v_cols = [c for c in test.columns if c.startswith('V')]
    test[v_cols] = test[v_cols].mask(rng.random((len(test), len(v_cols))) < 0.3)
    test.loc[3, 'card1'] = 777                      # unseen card
    stats = fit_feature_engineering(train, GRUPOS_V)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', pd.errors.PerformanceWarning)
        esperado = _transform_referencia(test, stats, GRUPOS_V)
    pd.testing.assert_frame_equal(transform_feature_engineering(test, stats, GRUPOS_V), esperado)


def test_top_optimo_of_an_all_null_column_is_empty():
    assert encontrar_top_optimo_fit(pd.Series([None], dtype=object)) == []
    assert encontrar_top_optimo_fit(pd.Series([], dtype=object)) == []
    assert agrupar_transform(pd.Series([None, 'a'], dtype=object), []).tolist() == ['sin_dato', 'otros']
