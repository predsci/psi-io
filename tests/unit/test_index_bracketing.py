import numpy as np
import pytest
from numpy.testing import assert_array_equal

from psi_io import (np_interpolate_slice_from_hdf,
                    read_hdf_by_index,
                    read_hdf_by_ivalue,
                    read_hdf_by_value,
                    write_hdf_data)
from psi_io.psi_io import _parse_ivalue_inputs
from tests.conftest import HDF_VERSION_MAPPINGS

NR, NT, NP = 10, 5, 4
R_SCALE = np.arange(1.0, NR + 1)
T_SCALE = np.linspace(0.0, 1.0, NT)
P_SCALE = np.linspace(0.0, 2.0, NP)
DATA = (2.0 * R_SCALE[None, None, :]
        + 3.0 * T_SCALE[None, :, None]
        + 0.5 * P_SCALE[:, None, None])


@pytest.fixture
def cube(hdf_version, tmp_path):
    path = tmp_path / f"cube{HDF_VERSION_MAPPINGS[hdf_version]['extension']}"
    write_hdf_data(path, DATA, R_SCALE, T_SCALE, P_SCALE)
    return path


def test_negative_index_returns_last_plane(cube):
    f, r, t, p = read_hdf_by_index(cube, -1, None, None)
    assert f.shape == (NP, NT, 1)
    assert_array_equal(f, DATA[:, :, -1:])
    assert_array_equal(r, R_SCALE[-1:])
    assert_array_equal(t, T_SCALE)
    assert_array_equal(p, P_SCALE)


def test_numpy_integer_index_matches_int(cube):
    f_np, r_np, *_ = read_hdf_by_index(cube, np.int64(3), None, None)
    f_int, r_int, *_ = read_hdf_by_index(cube, 3, None, None)
    assert_array_equal(f_np, f_int)
    assert_array_equal(r_np, r_int)
    assert_array_equal(f_np, DATA[:, :, 3:4])


@pytest.mark.parametrize("bad", [NR, NR + 5, -NR - 1])
def test_out_of_range_index_raises(cube, bad):
    with pytest.raises(IndexError):
        read_hdf_by_index(cube, bad, None, None)


@pytest.mark.parametrize("value, expected", [
    (2.7, [2, 3]),
    (2, [2, 3]),
    (9, [8, 9]),
    ((2, 3), [2, 3]),
    ((2, 4), [2, 3, 4]),
    ((1.3, 4.8), [1, 2, 3, 4, 5]),
    ((0, 9), list(range(10))),
    ((5, 2), [2, 3, 4, 5]),
    (12.5, [8, 9]),
    (np.float32(2.5), [2, 3]),
])
def test_parse_ivalue_inputs_table(value, expected):
    sl = _parse_ivalue_inputs(10, value)
    assert list(range(10))[sl] == expected


def test_read_by_ivalue_last_index(cube):
    f, r, t, p = read_hdf_by_ivalue(cube, 9, None, None)
    assert f.shape == (NP, NT, 2)
    assert_array_equal(r, [8, 9])
    assert_array_equal(f, DATA[:, :, 8:10])


def test_np_interpolate_by_index_last_index(cube):
    f, t, p = np_interpolate_slice_from_hdf(cube, NR - 1, None, None, by_index=True)
    assert_array_equal(f, DATA[:, :, -1])


@pytest.mark.parametrize("r0", [0.5, NR + 1.5])
def test_np_interpolate_out_of_range_raises(cube, r0):
    with pytest.raises(ValueError, match="1.0|10.0"):
        np_interpolate_slice_from_hdf(cube, r0, None, None)


@pytest.mark.parametrize("r0", [0.5, NR + 1.5])
def test_np_interpolate_bounds_error_false_extrapolates(cube, r0):
    f, t, p = np_interpolate_slice_from_hdf(cube, r0, None, None, bounds_error=False)
    expected = 2.0 * r0 + 3.0 * T_SCALE[None, :] + 0.5 * P_SCALE[:, None]
    np.testing.assert_allclose(f, expected)


@pytest.mark.parametrize("r0, index", [(R_SCALE[0], 0), (R_SCALE[-1], -1)])
def test_np_interpolate_at_scale_ends(cube, r0, index):
    f, t, p = np_interpolate_slice_from_hdf(cube, r0, None, None)
    np.testing.assert_allclose(f, DATA[:, :, index])


def test_read_by_value_ndarray_range_matches_tuple(cube):
    f_t, r_t, *_ = read_hdf_by_value(cube, (2.5, 5.5), None, None)
    f_a, r_a, *_ = read_hdf_by_value(cube, np.array([2.5, 5.5]), None, None)
    assert_array_equal(f_a, f_t)
    assert_array_equal(r_a, r_t)


def test_parse_ivalue_inputs_small_dimensions():
    assert _parse_ivalue_inputs(1, 0) == slice(0, 1)
    assert _parse_ivalue_inputs(2, 5.0) == slice(0, 2)
