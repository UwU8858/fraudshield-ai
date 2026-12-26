"""The anti-leakage guarantees the README states: time order of the splits, train-only statistics."""
import numpy as np
import pandas as pd
import pytest
from sinteticos import transacciones_crudas

from evaluate import preparar_X, split_temporal_3
from feature_engineering import GRUPOS_V, fit_feature_engineering, hora_del_dia
from train import aplicar_fe_multiple, hacer_split_temporal


@pytest.fixture(scope="module")
def crudo():
    df = transacciones_crudas(400, semilla=11)          # rows come shuffled in time
    assert not df['TransactionDT'].is_monotonic_increasing
    df['hour_of_day'] = hora_del_dia(df['TransactionDT'])
    return df


def test_three_way_split_is_ordered_in_time(crudo):
    train, val, test = split_temporal_3(crudo)
    assert (len(train), len(val), len(test)) == (256, 64, 80)
    assert train['TransactionDT'].max() <= val['TransactionDT'].min()
    assert val['TransactionDT'].max() <= test['TransactionDT'].min()
    ids = pd.concat([train, val, test])['TransactionID']
    assert ids.is_unique and set(ids) == set(crudo['TransactionID'])    # a partition, nothing lost


def test_three_way_split_is_strict_when_times_are_unique():
    df = pd.DataFrame({'TransactionDT': np.random.default_rng(0).permutation(1000), 'x': 1})
    train, val, test = split_temporal_3(df)
    assert train['TransactionDT'].max() < val['TransactionDT'].min()
    assert val['TransactionDT'].max() < test['TransactionDT'].min()


def test_two_way_split_is_ordered_in_time(crudo):
    train, test = hacer_split_temporal(crudo)
    assert (len(train), len(test)) == (320, 80)
    assert train['TransactionDT'].max() <= test['TransactionDT'].min()
    assert set(train['TransactionID']).isdisjoint(test['TransactionID'])


def test_both_scripts_hold_out_the_same_last_20_percent(crudo):
    _, _, test3 = split_temporal_3(crudo)
    _, test2 = hacer_split_temporal(crudo)
    assert test3['TransactionID'].tolist() == test2['TransactionID'].tolist()


def test_statistics_come_from_train_only(crudo):
    """Changing validation/test rows must not change any fitted statistic."""
    train, val, test = split_temporal_3(crudo)
    stats = fit_feature_engineering(train, GRUPOS_V)
    otro = pd.concat([train, val.assign(V1=1e9, TransactionAmt=1e9, P_emaildomain='futuro.example'),
                      test.assign(V1=-1e9, DeviceInfo='dispositivo-futuro')])
    stats_otro = fit_feature_engineering(split_temporal_3(otro)[0], GRUPOS_V)
    pd.testing.assert_series_equal(stats['medianas_v'], stats_otro['medianas_v'])
    pd.testing.assert_series_equal(stats['mediana_por_tarjeta'], stats_otro['mediana_por_tarjeta'])
    for clave in ['top_p_email', 'top_r_email', 'top_DeviceInfo', 'top_id_30', 'top_id_31', 'top_id_33']:
        assert stats[clave] == stats_otro[clave]


def test_encoded_columns_are_defined_by_train(crudo):
    train, val, test = split_temporal_3(crudo)
    val = val.assign(card4='tarjeta-nueva')             # a category train never saw
    stats = fit_feature_engineering(train, GRUPOS_V)
    tr, va, te = aplicar_fe_multiple(train, [val, test], stats)
    assert list(va.columns) == list(tr.columns) == list(te.columns)
    assert 'card4_tarjeta-nueva' not in va.columns
    assert not va[[c for c in va.columns if c.startswith('card4_')]].to_numpy().any()
    for col in ['P_emaildomain', 'DeviceInfo', 'id_30']:
        assert col not in tr.columns                    # replaced by their grouped version
    X = preparar_X(tr)
    assert not {'isFraud', 'TransactionID', 'TransactionDT'} & set(X.columns)
    assert all(c.replace('_', '').isalnum() for c in X.columns)
