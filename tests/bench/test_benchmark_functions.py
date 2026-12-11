import pytest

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
