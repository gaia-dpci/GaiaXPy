import numpy as np
import pytest

from gaiaxpy.simulator.model import InstrumentModel
from gaiaxpy.simulator.util.xp_ccd_type import XpCcdType


def test_model_preserves_parameter_order_and_splits_extra_lsf_parameters(mocker):
    first = np.arange(12, dtype=float)
    second = first + 100
    record = {'xp': 'BP', 'numLsfLeftBasisFunctions': 2, 'numLsfRightBasisFunctions': 2,
              'numDfParameters': 2, 'numResponseParameters': 3, 'respAdditive': [0., 1.],
              'respWaveRange': {'min': 300., 'max': 700.},
              'parameters': [None, first.tolist(), first.tolist(), second.tolist(), first.tolist()]}
    mocker.patch('gaiaxpy.simulator.model._avro_to_list', return_value=[record])
    model = InstrumentModel('model.avro')
    assert model.band is XpCcdType.BP
    assert model.resp_wave_range == {'min': 300., 'max': 700.}
    np.testing.assert_array_equal(model.resp_additive, [0., 1.])
    for _ in range(2):
        parameters = list(model.iter_parameters())
        assert len(parameters) == 2
        for parts, expected in zip(parameters, (first, second)):
            # Four basis weights plus three extra LSF parameters precede the
            # two dispersion parameters and three response parameters.
            np.testing.assert_array_equal(parts[0], expected[:7])
            np.testing.assert_array_equal(parts[1], expected[7:9])
            np.testing.assert_array_equal(parts[2], expected[9:])
    assert record['parameters'][0] is None
    assert record['parameters'][1] == first.tolist()


@pytest.mark.parametrize('records', [[], [{}, {}]])
def test_model_rejects_files_without_exactly_one_record(mocker, records):
    mocker.patch('gaiaxpy.simulator.model._avro_to_list', return_value=records)
    with pytest.raises(ValueError, match='single entry'):
        InstrumentModel('model.avro')
