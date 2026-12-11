"""Equivalence tests for the I/O hot-path optimizations in ``psi_io.psi_io``."""
import h5py as h5
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from psi_io import (np_interpolate_slice_from_hdf,
                    read_hdf_by_index,
                    read_hdf_by_value,
                    read_hdf_data,
                    sp_interpolate_slice_from_hdf,
                    write_hdf_data)
from psi_io.mhd_io import PsiData
from tests.conftest import HDF_VERSION_MAPPINGS

try:
    import scipy  # noqa: F401
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

NR, NT, NP = 10, 6, 5
R_SCALE = np.linspace(1.0, 10.0, NR)
T_SCALE = np.linspace(0.0, 3.0, NT)
P_SCALE = np.linspace(0.0, 6.0, NP)
SCALES = (R_SCALE, T_SCALE, P_SCALE)
DATA_3D = (2.0 * R_SCALE[None, None, :]
           + 3.0 * T_SCALE[None, :, None] ** 2
           + 0.5 * P_SCALE[:, None, None] ** 3)


def _path(tmp_path, hdf_version, name="cube"):
    return tmp_path / f"{name}{HDF_VERSION_MAPPINGS[hdf_version]['extension']}"


@pytest.fixture
def cube(hdf_version, tmp_path):
    path = _path(tmp_path, hdf_version)
    write_hdf_data(path, DATA_3D, *SCALES)
    return path


@pytest.mark.parametrize("dtype", ["float32", "float64", "int16", "int32"])
@pytest.mark.parametrize("ndim", [1, 2, 3])
def test_read_hdf_data_round_trip(hdf_version, tmp_path, dtype, ndim):
    shape = (NP, NT, NR)[-ndim:]
    data = np.arange(np.prod(shape)).reshape(shape).astype(dtype)
    path = _path(tmp_path, hdf_version)
    write_hdf_data(path, data, *SCALES[:ndim])
    out, *scales = read_hdf_data(path)
    assert out.dtype == data.dtype
    assert out.shape == data.shape
    assert_array_equal(out, data)
    assert len(scales) == ndim
    assert_allclose(scales[0], R_SCALE)


@pytest.mark.h5
def test_read_hdf_data_non_fast_path_datasets(tmp_path):
    path = tmp_path / "odd.h5"
    with h5.File(path, "w") as f:
        f.create_dataset("str", data=np.array([b"ab", b"cde"], dtype="S3"))
        f.create_dataset("vstr", data=["x", "yz"], dtype=h5.string_dtype())
        f.create_dataset("empty", shape=(0, 3), dtype="float32")
        f.create_dataset("be", data=np.arange(6, dtype=">f8").reshape(2, 3))
    assert_array_equal(read_hdf_data(path, dataset_id="str", return_scales=False),
                       np.array([b"ab", b"cde"], dtype="S3"))
    assert list(read_hdf_data(path, dataset_id="vstr", return_scales=False)) == [b"x", b"yz"]
    empty = read_hdf_data(path, dataset_id="empty", return_scales=False)
    assert empty.shape == (0, 3) and empty.dtype == np.float32
    be = read_hdf_data(path, dataset_id="be", return_scales=False)
    assert_array_equal(be, np.arange(6).reshape(2, 3))
    assert be.dtype == np.dtype(">f8")


@pytest.mark.h5
@pytest.mark.parametrize("dtype", ["float32", "float64", "int32"])
def test_read_hdf_data_native_dtype_matches_h5py(tmp_path, dtype):
    path = tmp_path / "native.h5"
    data = np.arange(12).reshape(3, 4).astype(dtype)
    with h5.File(path, "w") as f:
        f.create_dataset("Data", data=data)
        expected = f["Data"][:]
    out = read_hdf_data(path, return_scales=False)
    assert repr(out.dtype) == repr(expected.dtype)
    assert out.dtype.byteorder == expected.dtype.byteorder


@pytest.mark.h5
def test_read_hdf_data_big_endian_keeps_byte_order(tmp_path):
    path = tmp_path / "be.h5"
    with h5.File(path, "w") as f:
        f.create_dataset("Data", data=np.arange(6, dtype=">f8").reshape(2, 3))
        expected = f["Data"][:]
    out = read_hdf_data(path, return_scales=False)
    assert out.dtype == expected.dtype == np.dtype(">f8")
    assert out.dtype.byteorder == expected.dtype.byteorder


@pytest.mark.parametrize("values, indices", [
    ((None, None, None), (None, None, None)),
    ((4.5, None, None), (slice(3, 5), None, None)),
    ((None, 1.1, None), (None, slice(1, 3), None)),
    ((None, None, 2.5), (None, None, slice(1, 3))),
    ((4.5, 1.1, 2.5), (slice(3, 5), slice(1, 3), slice(1, 3))),
    ((None, (0.7, 2.2), (1.0, 4.0)), (None, slice(1, 5), slice(0, 4))),
])
def test_read_by_value_matches_read_by_index(cube, values, indices):
    expected = read_hdf_by_index(cube, *indices)
    actual = read_hdf_by_value(cube, *values)
    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert a.dtype == e.dtype
        assert_array_equal(a, e)


@pytest.mark.parametrize("xi", [
    (4.3, None, None),
    (None, 1.1, None),
    (None, None, 2.5),
    (4.3, 1.1, None),
    (4.3, None, 2.5),
    (None, 1.1, 2.5),
    (4.3, 1.1, 2.5),
])
def test_sp_slice_matches_np_slice(cube, xi):
    sp_out = sp_interpolate_slice_from_hdf(cube, *xi)
    np_out = np_interpolate_slice_from_hdf(cube, *xi)
    assert np.asarray(sp_out[0]).dtype == np.float64
    assert_allclose(sp_out[0], np_out[0])
    assert len(sp_out) == len(np_out)
    for s, n in zip(sp_out[1:], np_out[1:]):
        assert_array_equal(s, n)


def test_sp_slice_float32_returns_float64(hdf_version, tmp_path):
    path = _path(tmp_path, hdf_version, "f32")
    write_hdf_data(path, DATA_3D.astype(np.float32), *SCALES)
    out = sp_interpolate_slice_from_hdf(path, 4.3, None, None)
    assert out[0].dtype == np.float64


@pytest.mark.skipif(not _HAS_SCIPY, reason="scipy is required for interpolation")
def test_sp_slice_range_argument_still_works(cube):
    out = sp_interpolate_slice_from_hdf(cube, 4.3, (0.7, 2.2), None)
    assert out[0].ndim == 1
    assert np.all(np.isfinite(out[0]))


def test_sp_slice_out_of_range_raises(cube):
    with pytest.raises(ValueError):
        sp_interpolate_slice_from_hdf(cube, 99.0, None, None)


@pytest.fixture
def mas_file(tmp_path):
    path = tmp_path / "br001001.h5"
    write_hdf_data(path, DATA_3D.astype("float32"), *SCALES)
    return path


def test_lazy_cache_read_does_not_alias(mas_file):
    reader = PsiData(mas_file, model='mas', cache='lazy')
    first = reader.read(scales=False)
    expected = first.value.copy()
    first.value[...] = -1.0
    assert_array_equal(reader.read(scales=False).value, expected)
    reader.read(slice(None), 0, scales=False).value[...] = -2.0
    assert_array_equal(reader.read(scales=False).value, expected)


def test_uncached_read_matches_read_hdf_data(mas_file):
    data, *_ = read_hdf_data(mas_file)
    reader = PsiData(mas_file, model='mas', cache=None)
    out = reader.read(scales=False)
    assert_array_equal(out.value, data)
    assert out.unit == reader.unit


@pytest.mark.skipif(not _HAS_SCIPY, reason="scipy is required for interpolation")
def test_interp_ndarray_equals_column_list(mas_file):
    pts = np.column_stack([np.linspace(2.0, 8.0, 7),
                           np.linspace(0.5, 2.5, 7),
                           np.linspace(1.0, 5.0, 7)])
    reader = PsiData(mas_file, model='mas', cache='eager')
    from_array = reader.interp(pts)
    from_columns = reader.interp([pts[:, 0], pts[:, 1], pts[:, 2]])
    assert_allclose(from_array.value, from_columns.value)
    assert from_array.unit == from_columns.unit
