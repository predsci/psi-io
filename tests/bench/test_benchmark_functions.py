import shutil

import numpy as np
import pytest

from psi_io.mhd_io import PsiData

from psi_io.psi_io import (read_hdf_meta, read_hdf_by_index, read_hdf_by_value, read_hdf_by_ivalue,
                           read_hdf_data, write_hdf_data, np_interpolate_slice_from_hdf,
                           sp_interpolate_slice_from_hdf)

@pytest.mark.parametrize(
    "slice_indices",
    [(None, None, None),
    (0, None, None),
    (None, 0, None),
    (None, None, 0),
    (0, 0, None),
    (0, None, 0),
    (None, 0, 0),
    (0, 0, 0),],
    ids=["no_dims", "dim1", "dim2", "dim3", "dim1_dim2", "dim1_dim3", "dim2_dim3", "dim1_dim2_dim3"]
)
@pytest.mark.read_hdf_by_index
def test_read_hdf_by_index(benchmark, hdf_version, generated_files, slice_indices):
    benchmark.pedantic(
        read_hdf_by_index,
        args=(generated_files['float64'][3][True], *slice_indices),
        iterations=50,   # per round
        rounds=10,       # number of rounds
        warmup_rounds=2,
    )
    
    
@pytest.mark.parametrize(
    "slice_values",
    [(None, None, None),
    (5.5, None, None),
    (None, 5.5, None),
    (None, None, 5.5),
    (5.5, 5.5, None),
    (5.5, None, 5.5),
    (None, 5.5, 5.5),
    (5.5, 5.5, 5.5),],
    ids=["no_dims", "dim1", "dim2", "dim3", "dim1_dim2", "dim1_dim3", "dim2_dim3", "dim1_dim2_dim3"]
)
@pytest.mark.read_hdf_by_value
def test_read_hdf_by_value(benchmark, hdf_version, generated_files, slice_values):
    benchmark.pedantic(
        read_hdf_by_value,
        args=(generated_files['float64'][3][True], *slice_values),
        iterations=50,   # per round
        rounds=10,       # number of rounds
        warmup_rounds=2,
    )


@pytest.mark.parametrize(
    "slice_values",
    [(None, None, None),
    (5.5, None, None),
    (None, 5.5, None),
    (None, None, 5.5),
    (5.5, 5.5, None),
    (5.5, None, 5.5),
    (None, 5.5, 5.5),
    (5.5, 5.5, 5.5),],
    ids=["no_dims", "dim1", "dim2", "dim3", "dim1_dim2", "dim1_dim3", "dim2_dim3", "dim1_dim2_dim3"]
)
@pytest.mark.read_hdf_by_ivalue
def test_read_hdf_by_ivalue(benchmark, hdf_version, generated_files, slice_values):
    benchmark.pedantic(
        read_hdf_by_ivalue,
        args=(generated_files['float64'][3][True], *slice_values),
        iterations=50,   # per round
        rounds=10,       # number of rounds
        warmup_rounds=2,
    )


@pytest.mark.read_hdf_data
def test_read_hdf_data(benchmark, hdf_version, expensive_file):
    benchmark.pedantic(
        read_hdf_data,
        args=(expensive_file,),
        iterations=50,   # per round
        rounds=10,       # number of rounds
        warmup_rounds=2,
    )


@pytest.mark.write_hdf_data
def test_write_hdf_data(benchmark, hdf_version, expensive_file, tmp_path):
    data, *scales = read_hdf_data(expensive_file)
    benchmark.pedantic(
        lambda: write_hdf_data(tmp_path / f"out{expensive_file.suffix}", data, *scales),
        iterations=1,
        rounds=10,
        warmup_rounds=1,
    )


@pytest.mark.parametrize(
    "slice_values",
    [(15.0, None, None), (None, 1.5, None), (None, None, 3.0), (15.0, 1.5, None)],
    ids=["fixed_r", "fixed_t", "fixed_p", "fixed_r_t"]
)
@pytest.mark.np_interpolate_slice_from_hdf
def test_np_interpolate_slice_from_hdf(benchmark, hdf_version, large_cube_file, slice_values):
    benchmark.pedantic(
        np_interpolate_slice_from_hdf,
        args=(large_cube_file, *slice_values),
        iterations=5,    # per round
        rounds=10,       # number of rounds
        warmup_rounds=1,
    )


@pytest.mark.parametrize(
    "slice_values",
    [(15.0, None, None), (None, 1.5, None), (None, None, 3.0), (15.0, 1.5, None)],
    ids=["fixed_r", "fixed_t", "fixed_p", "fixed_r_t"]
)
@pytest.mark.sp_interpolate_slice_from_hdf
def test_sp_interpolate_slice_from_hdf(benchmark, hdf_version, large_cube_file, slice_values):
    benchmark.pedantic(
        sp_interpolate_slice_from_hdf,
        args=(large_cube_file, *slice_values),
        iterations=5,    # per round
        rounds=10,       # number of rounds
        warmup_rounds=1,
    )


@pytest.fixture
def mas_cube_file(large_cube_file, tmp_path):
    """A copy of ``large_cube_file`` named so ``model='mas'`` infers its metadata."""
    path = tmp_path / f"br002001{large_cube_file.suffix}"
    shutil.copy(large_cube_file, path)
    return path


@pytest.mark.parametrize("cache", [None, "lazy"], ids=["uncached", "lazy"])
@pytest.mark.psidata_read
def test_psidata_read(benchmark, hdf_version, mas_cube_file, cache):
    def run():
        return PsiData(mas_cube_file, model='mas', cache=cache).read(scales=False)

    benchmark.pedantic(
        run,
        iterations=5,    # per round
        rounds=10,       # number of rounds
        warmup_rounds=1,
    )


@pytest.mark.psidata_interp
def test_psidata_interp(benchmark, hdf_version, mas_cube_file):
    pytest.importorskip("scipy")
    rng = np.random.default_rng(0)
    points = np.column_stack([rng.uniform(2.0, 25.0, 1000),
                              rng.uniform(0.2, 2.9, 1000),
                              rng.uniform(0.2, 6.0, 1000)])
    reader = PsiData(mas_cube_file, model='mas', cache='eager')
    reader.interp(points)
    benchmark.pedantic(
        reader.interp,
        args=(points,),
        iterations=20,   # per round
        rounds=10,       # number of rounds
        warmup_rounds=1,
    )
