import os
import warnings

import h5py
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from psi_io import convert, read_hdf_data, read_hdf_meta, write_hdf_data
from tests.conftest import HDF4_AVAILABLE, HDF_VERSION_MAPPINGS, requires_pyhdf

NR, NT, NP = 6, 5, 4
R_SCALE = np.arange(1.0, NR + 1)
T_SCALE = np.linspace(0.0, 1.0, NT)
P_SCALE = np.linspace(0.0, 2.0, NP)
DATA = np.arange(NP * NT * NR, dtype=np.float64).reshape(NP, NT, NR)


def _ext(version):
    return HDF_VERSION_MAPPINGS[version]['extension']


def _open_fd_count():
    for fd_dir in ("/proc/self/fd", "/dev/fd"):
        if os.path.isdir(fd_dir):
            return len(os.listdir(fd_dir))
    pytest.skip("cannot count open file descriptors on this platform")


@requires_pyhdf
def test_convert_preserves_all_datasets(tmp_path):
    names = ("alpha", "beta", "gamma")
    arrays = {n: DATA * (i + 1) for i, n in enumerate(names)}
    src = tmp_path / "multi.h5"
    with h5py.File(src, "w") as f:
        for n, a in arrays.items():
            f.create_dataset(n, data=a)

    hdf4 = convert(src, tmp_path / "multi.hdf")
    assert {m.name for m in read_hdf_meta(hdf4)} == set(names)
    back = convert(hdf4, tmp_path / "back.h5")
    assert {m.name for m in read_hdf_meta(back)} == set(names)
    for n in names:
        assert_array_equal(read_hdf_data(hdf4, dataset_id=n, return_scales=False), arrays[n])
        assert_array_equal(read_hdf_data(back, dataset_id=n, return_scales=False), arrays[n])


def test_convert_single_dataset_with_scales_round_trips(hdf_version, tmp_path):
    other = "h5" if hdf_version == "h4" else "h4"
    if other == "h4" and not HDF4_AVAILABLE:
        pytest.skip("pyhdf is not installed")
    src = tmp_path / f"src{_ext(hdf_version)}"
    write_hdf_data(src, DATA, R_SCALE, T_SCALE, P_SCALE)
    out = convert(src, tmp_path / f"out{_ext(other)}")
    f, r, t, p = read_hdf_data(out, dataset_id=read_hdf_meta(src)[0].name)
    assert_array_equal(f, DATA)
    assert_array_equal(r, R_SCALE)
    assert_array_equal(t, T_SCALE)
    assert_array_equal(p, P_SCALE)


def test_wrong_length_scale_raises_and_leaves_no_file(hdf_version, tmp_path):
    path = tmp_path / f"bad{_ext(hdf_version)}"
    with pytest.raises(ValueError):
        write_hdf_data(path, DATA, R_SCALE[:-1], T_SCALE, P_SCALE)
    assert not path.exists()


def test_more_scales_than_dimensions_raises(hdf_version, tmp_path):
    path = tmp_path / f"many{_ext(hdf_version)}"
    with pytest.raises(ValueError):
        write_hdf_data(path, DATA, R_SCALE, T_SCALE, P_SCALE, R_SCALE)
    assert not path.exists()


@requires_pyhdf
def test_failed_hdf4_writes_do_not_leak_descriptors(tmp_path):
    path = tmp_path / "leak.hdf"
    bad = np.ones((3, 4), dtype=np.float16)
    before = _open_fd_count()
    errors = []
    for _ in range(20):
        with pytest.raises(KeyError) as excinfo:
            write_hdf_data(path, bad)
        errors.append(excinfo)
    assert _open_fd_count() == before


def test_nested_list_input_returns_path(hdf_version, tmp_path):
    path = tmp_path / f"list{_ext(hdf_version)}"
    out = write_hdf_data(path, [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert out == path
    assert type(out).__name__.endswith("Path")
    assert_array_equal(read_hdf_data(path, return_scales=False),
                       np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))


def test_read_hdf_meta_skips_groups(tmp_path):
    path = tmp_path / "grp.h5"
    with h5py.File(path, "w") as f:
        f.create_dataset("Data", data=DATA)
        f.create_group("extra").create_dataset("inner", data=np.ones(3))
    assert [m.name for m in read_hdf_meta(path)] == ["Data"]


def test_strict_false_warns_and_does_not_print(hdf_version, tmp_path, capsys):
    path = tmp_path / f"attr{_ext(hdf_version)}"
    with pytest.warns(UserWarning):
        write_hdf_data(path, DATA, strict=False, bad_attr={"a": 1}, good_attr=3)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert path.exists()
