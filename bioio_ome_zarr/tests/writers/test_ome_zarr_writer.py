import json
import multiprocessing as mp
import pathlib
import zipfile
from typing import Any, Dict, List, Literal, Optional, Tuple, cast

import dask.array as da
import fsspec
import numpy as np
import ome_zarr_models
import pytest
import zarr
from ngff_zarr.validate import validate as ngff_validate

from bioio_ome_zarr import Reader
from bioio_ome_zarr.writers import AttributesSpec, Channel, OMEZarrWriter

from ..conftest import LOCAL_RESOURCES_DIR


def assert_valid_ome_zarr(
    store: str,
    *,
    zarr_format: int = 3,
) -> None:
    """
    Function that uses ngff_zarr and ome_zarr_models to
    assess the validity of produced zarr files.
    """
    zgrp = zarr.open(store, mode="r")
    attrs: Dict[str, Any] = zgrp.attrs.asdict()

    # ---- ome-zarr-models validation ----
    if zarr_format == 2:
        # NGFF v0.4
        ome_zarr_models.v04.Image.from_zarr(zgrp)
    else:
        # NGFF v0.5
        ome_zarr_models.v05.Image.from_zarr(zgrp)

    # ---- ngff-zarr validation ----
    if zarr_format == 2:
        ngff_validate(attrs, version="0.4", model="image", strict=False)
        assert "multiscales" in attrs and "omero" in attrs
    else:
        ngff_validate(attrs, version="0.5", model="image", strict=False)
        assert "ome" in attrs and "multiscales" in attrs["ome"]


@pytest.mark.parametrize("zarr_format", [2, 3], ids=["v2", "v3"])
@pytest.mark.parametrize(
    "attributes, expected",
    [
        ({"bioio": {"version": "1.2.3"}}, {"bioio": {"version": "1.2.3"}}),
        (
            [{"a": 1, "shared": "first"}, {"b": 2, "shared": "second"}],
            {"a": 1, "b": 2, "shared": "second"},
        ),
    ],
    ids=["dict", "list"],
)
def test_preview_metadata_merges_attributes(
    tmp_path: pathlib.Path,
    zarr_format: int,
    attributes: AttributesSpec,
    expected: dict,
) -> None:
    writer = OMEZarrWriter(
        store=str(tmp_path / "attrs.zarr"),
        level_shapes=[(1, 1, 1, 4, 4)],
        dtype=np.uint8,
        zarr_format=cast(Literal[2, 3], zarr_format),
        attributes=attributes,
    )
    md = writer.preview_metadata()
    assert {key: md[key] for key in expected} == expected
    assert ("multiscales" if zarr_format == 2 else "ome") in md


def test_writes_ozx_archive_with_compliant_metadata(tmp_path: pathlib.Path) -> None:
    archive_path = tmp_path / "sample.ozx"
    data = np.arange(16, dtype=np.uint8).reshape(4, 4)

    with OMEZarrWriter(
        store=str(archive_path),
        level_shapes=[(4, 4)],
        dtype=data.dtype,
        zarr_format=3,
        image_name="ozx-test",
    ) as writer:
        writer.write_full_volume(data)

    with zipfile.ZipFile(archive_path) as zf:
        names = zf.namelist()
        assert names[0] == "zarr.json"
        assert "0/zarr.json" in names
        assert any(name.endswith("0/0") or name.endswith("0.0") for name in names)

        # The archive must actually be readable: entries aren't just listed in
        # the central directory, their bytes must round-trip too.
        assert zf.testzip() is None
        root_attrs = json.loads(zf.read("zarr.json"))["attributes"]
        assert root_attrs["ome"]["version"] == "0.5"

        comment = json.loads(zf.comment.decode("utf-8"))
        assert comment["ome"]["version"] == "0.5"
        assert comment["ome"]["zipFile"]["centralDirectory"]["jsonFirst"] is True


def test_ozx_requires_zarr_v3(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError, match="zarr_format=3"):
        OMEZarrWriter(
            store=str(tmp_path / "sample.ozx"),
            level_shapes=[(4, 4)],
            dtype=np.uint8,
            zarr_format=2,
        )


def test_ozx_write_region_raises(tmp_path: pathlib.Path) -> None:
    with OMEZarrWriter(
        store=str(tmp_path / "regions.ozx"),
        level_shapes=[(4, 8)],
        dtype=np.uint8,
        zarr_format=3,
    ) as writer:
        with pytest.raises(ValueError, match="write_region"):
            writer.write_region(
                np.full((4, 8), 1, dtype=np.uint8), (slice(0, 4), slice(0, 8))
            )


def test_ozx_open_raises(tmp_path: pathlib.Path) -> None:
    archive_path = tmp_path / "sample.ozx"
    with OMEZarrWriter(
        store=str(archive_path),
        level_shapes=[(4, 4)],
        dtype=np.uint8,
        zarr_format=3,
    ) as writer:
        writer.write_full_volume(np.zeros((4, 4), dtype=np.uint8))

    with pytest.raises(ValueError, match="multi-process"):
        OMEZarrWriter.open(str(archive_path))


@pytest.mark.parametrize(
    "zarr_format, level_shapes, axes_names, literal_level1",
    [
        # 5D TCZYX, two extra levels (downsample Y/X)
        (
            2,
            [(4, 2, 2, 64, 32), (4, 2, 2, 32, 16), (4, 2, 2, 16, 8)],
            ["t", "c", "z", "y", "x"],
            None,
        ),
        (
            3,
            [(4, 2, 2, 64, 32), (4, 2, 2, 32, 16), (4, 2, 2, 16, 8)],
            ["t", "c", "z", "y", "x"],
            None,
        ),
        # 5D TCZYX, single level (no multiscale)
        (2, [(4, 2, 2, 8, 6)], ["t", "c", "z", "y", "x"], None),
        (3, [(4, 2, 2, 8, 6)], ["t", "c", "z", "y", "x"], None),
        # 5D TCZYX, two levels
        (
            2,
            [(1, 1, 1, 13, 23), (1, 1, 1, 6, 11)],
            ["t", "c", "z", "y", "x"],
            None,
        ),
        (
            3,
            [(1, 1, 1, 13, 23), (1, 1, 1, 6, 11)],
            ["t", "c", "z", "y", "x"],
            None,
        ),
        # 5D TCZYX literal check
        (
            2,
            [(1, 1, 1, 4, 4), (1, 1, 1, 2, 2)],
            ["t", "c", "z", "y", "x"],
            np.array([[5, 7], [13, 15]], dtype=np.uint16),
        ),
        (
            3,
            [(1, 1, 1, 4, 4), (1, 1, 1, 2, 2)],
            ["t", "c", "z", "y", "x"],
            np.array([[5, 7], [13, 15]], dtype=np.uint16),
        ),
        # 2D YX, three levels with literal check
        (
            2,
            [(4, 4), (2, 2), (1, 1)],
            None,
            np.array([[5, 7], [13, 15]], dtype=np.uint8),
        ),
        (
            3,
            [(4, 4), (2, 2), (1, 1)],
            None,
            np.array([[5, 7], [13, 15]], dtype=np.uint8),
        ),
        # 3D default (ZYX), 4 levels (downsample Y/X only)
        (
            2,
            [(4, 8, 8), (4, 4, 4), (4, 2, 2), (4, 1, 1)],
            None,
            None,
        ),
        (
            3,
            [(4, 8, 8), (4, 4, 4), (4, 2, 2), (4, 1, 1)],
            None,
            None,
        ),
        # 4D CZYX, 2 levels
        (
            2,
            [(2, 4, 8, 8), (2, 2, 4, 4)],
            ["c", "z", "y", "x"],
            None,
        ),
        (
            3,
            [(2, 4, 8, 8), (2, 2, 4, 4)],
            ["c", "z", "y", "x"],
            None,
        ),
        # 4D TZYX, 3 levels
        (
            2,
            [(3, 4, 8, 8), (3, 2, 4, 4), (3, 1, 2, 2)],
            ["t", "z", "y", "x"],
            None,
        ),
        (
            3,
            [(3, 4, 8, 8), (3, 2, 4, 4), (3, 1, 2, 2)],
            ["t", "z", "y", "x"],
            None,
        ),
        # Mixed factors on T and spatial axes
        (
            2,
            [(4, 1, 3, 8, 8), (2, 1, 1, 4, 4)],
            ["t", "c", "z", "y", "x"],
            None,
        ),
        (
            3,
            [(4, 1, 3, 8, 8), (2, 1, 1, 4, 4)],
            ["t", "c", "z", "y", "x"],
            None,
        ),
    ],
)
def test_write_pyramid(
    tmp_path: pathlib.Path,
    zarr_format: int,
    level_shapes: List[Tuple[int, ...]],
    axes_names: Optional[List[str]],
    literal_level1: Optional[np.ndarray],
) -> None:
    # Arrange
    save_uri = tmp_path / "e.zarr"
    shape0 = level_shapes[0]
    tiny_threshold = (1 * 1 * 1 * 4 * 4) if len(shape0) == 5 else (4 * 4)
    dtype = np.uint16 if int(np.prod(shape0)) <= tiny_threshold else np.uint8
    data = np.arange(np.prod(shape0), dtype=dtype).reshape(shape0)

    kwargs = dict(
        store=str(save_uri),
        level_shapes=level_shapes,
        dtype=data.dtype,
        zarr_format=zarr_format,
        image_name="TEST",
    )
    if axes_names:
        kwargs["axes_names"] = axes_names

    writer = OMEZarrWriter(**kwargs)

    # Act
    writer.write_full_volume(data)

    # Assert
    grp = zarr.open(str(save_uri), mode="r")
    for level, exp in enumerate(level_shapes):
        assert grp[str(level)].shape == exp

    if literal_level1 is not None and len(level_shapes) >= 2:
        np.testing.assert_array_equal(np.squeeze(grp["1"][:]), literal_level1)

    attrs = grp.attrs.asdict()
    if zarr_format == 2:
        assert len(attrs["multiscales"][0]["datasets"]) == len(level_shapes)
    else:
        assert len(attrs["ome"]["multiscales"][0]["datasets"]) == len(level_shapes)

    # validate bioio_ome_zarr reader
    reader = Reader(str(save_uri))
    assert reader is not None
    assert len(reader.shape) >= len(level_shapes[0])
    assert reader.shape == level_shapes[0]

    assert_valid_ome_zarr(str(save_uri), zarr_format=zarr_format)


@pytest.mark.parametrize(
    "writer_zarr_format, writer_axes, writer_level_shapes, src_axes, src_shape, "
    "expect_level1_literal, expect_error",
    [
        # 2D TCYX, 2 levels, literal check
        (
            2,
            ["t", "c", "y", "x"],
            [(1, 1, 4, 4), (1, 1, 2, 2)],
            ["t", "c", "y", "x"],
            (1, 1, 4, 4),
            np.array([[[[5, 7], [13, 15]]]], dtype=np.uint16),
            None,
        ),
        (
            3,
            ["t", "c", "y", "x"],
            [(1, 1, 4, 4), (1, 1, 2, 2)],
            ["t", "c", "y", "x"],
            (1, 1, 4, 4),
            np.array([[[[5, 7], [13, 15]]]], dtype=np.uint16),
            None,
        ),
        # Mismatch (source lacks C)
        (
            2,
            ["t", "c", "y", "x"],
            [(2, 1, 8, 8), (2, 1, 4, 4)],
            ["t", "y", "x"],
            (2, 8, 8),
            None,
            ValueError,
        ),
        (
            3,
            ["t", "c", "y", "x"],
            [(2, 1, 8, 8), (2, 1, 4, 4)],
            ["t", "y", "x"],
            (2, 8, 8),
            None,
            ValueError,
        ),
    ],
)
def test_write_timepoints_array(
    tmp_path: Any,
    writer_zarr_format: int,
    writer_axes: List[str],
    writer_level_shapes: List[Tuple[int, ...]],
    src_axes: List[str],
    src_shape: Tuple[int, ...],
    expect_level1_literal: Optional[np.ndarray],
    expect_error: Optional[type],
) -> None:
    # Arrange
    src = np.arange(np.prod(src_shape), dtype=np.uint16).reshape(src_shape)
    out_store = tmp_path / "out_array.zarr"
    writer = OMEZarrWriter(
        store=str(out_store),
        level_shapes=writer_level_shapes,
        dtype=src.dtype,
        zarr_format=cast(Literal[2, 3], writer_zarr_format),
        axes_names=writer_axes,
        image_name="TEST",
    )
    arr = da.from_array(src, chunks=tuple(max(1, s // 2) for s in src.shape))

    # Act & Assert
    def run() -> None:
        writer.write_timepoints(arr)

    if expect_error:
        with pytest.raises(expect_error):
            run()
        return

    run()
    root = zarr.open_group(str(out_store), mode="r")
    np.testing.assert_array_equal(root["0"][:], src)
    if expect_level1_literal is not None:
        np.testing.assert_array_equal(root["1"][:], expect_level1_literal)

    assert_valid_ome_zarr(
        out_store,
        zarr_format=writer_zarr_format,
    )


@pytest.mark.parametrize(
    "level0_shape, chunk_size, shard_per_level",
    [
        # 2D YX — chunk (4,4) tiles 16x16 with shard (4,4)
        ((16, 16), (4, 4), [(4, 4)]),
        # 3D TYX — chunk (1,4,4); shards tile: (2,4,4) for (2,16,16)
        ((2, 16, 16), (1, 4, 4), [(2, 4, 4)]),
        # 4D CZYX — chunk (1,1,4,4); shards (2,2,4,4) for (2,2,16,16)
        ((2, 2, 16, 16), (1, 1, 4, 4), [(2, 2, 4, 4)]),
        # 4D TZYX — chunk (1,1,4,4); shards (3,2,4,4) for (3,2,16,16)
        ((3, 2, 16, 16), (1, 1, 4, 4), [(3, 2, 4, 4)]),
        # 5D TCZYX — chunk (1,1,1,4,4); shards (2,2,2,4,4) for (2,2,2,16,16)
        ((2, 2, 2, 16, 16), (1, 1, 1, 4, 4), [(2, 2, 2, 4, 4)]),
    ],
)
def test_v3_sharding_and_chunking(
    tmp_path: Any,
    level0_shape: Tuple[int, ...],
    chunk_size: Tuple[int, ...],
    shard_per_level: List[Tuple[int, ...]],
) -> None:
    # Arrange
    level_shapes = [tuple(level0_shape)]
    data = np.zeros(level0_shape, dtype=np.uint8)
    store = str(tmp_path / "test_highdim_v3.zarr")
    writer = OMEZarrWriter(
        store=store,
        level_shapes=level_shapes,
        dtype=data.dtype,
        zarr_format=3,
        chunk_shape=chunk_size,
        shard_shape=shard_per_level,
    )

    # Act
    writer.write_full_volume(data)

    # Assert
    grp = zarr.open(store, mode="r")
    arr = grp["0"]
    assert arr.shape == level0_shape
    assert arr.chunks == chunk_size
    assert arr.shards == shard_per_level[0]

    assert_valid_ome_zarr(store)


@pytest.mark.parametrize(
    "level_shapes, axes_names, axes_types, axes_units, physical_pixel_size, "
    "channel_kwargs, base_chunk_size, shard_shapes, filename",
    [
        # 5D TCZYX metadata reference
        (
            [(1, 1, 1, 4, 4), (1, 1, 1, 2, 2), (1, 1, 1, 1, 1)],
            ["t", "c", "z", "y", "x"],
            ["time", "channel", "space", "space", "space"],
            [None, None, None, "micrometer", "micrometer"],
            [2.0, 1.0, 1.0, 0.5, 0.5],
            {
                "label": "Ch0",
                "color": "FF0000",
                "active": True,
                "coefficient": 1.0,
                "family": "linear",
                "inverted": False,
                "window": {"min": 0, "max": 255, "start": 0, "end": 255},
            },
            (1, 1, 1, 1, 1),
            [(1, 1, 1, 4, 4), (1, 1, 1, 2, 2), (1, 1, 1, 1, 1)],
            "reference_zarr.json",
        ),
        # 3D TYX metadata reference
        (
            [(2, 4, 4), (2, 2, 2), (2, 1, 1)],
            ["t", "y", "x"],
            ["time", "space", "space"],
            [None, "micrometer", "micrometer"],
            [1.0, 0.5, 0.5],
            {"label": "Ch0", "color": "FF0000"},
            (1, 1, 1),
            [(2, 4, 4), (2, 2, 2), (2, 1, 1)],
            "reference_zarr_tyx.json",
        ),
    ],
)
def test_v3_metadata_against_reference(
    tmp_path: Any,
    level_shapes: Any,
    axes_names: Any,
    axes_types: Any,
    axes_units: Any,
    physical_pixel_size: Any,
    channel_kwargs: Any,
    base_chunk_size: Any,
    shard_shapes: Any,
    filename: Any,
) -> None:
    # Arrange
    shape0 = tuple(level_shapes[0])
    data = np.arange(np.prod(shape0), dtype=np.uint8).reshape(shape0)
    ch0 = Channel(**channel_kwargs)
    store_dir = str(tmp_path / "ref_test_v3.zarr")
    chunk_shape = [tuple(base_chunk_size) for _ in range(len(level_shapes))]

    writer = OMEZarrWriter(
        store=store_dir,
        level_shapes=level_shapes,
        dtype="uint8",
        zarr_format=3,
        axes_names=axes_names,
        axes_types=axes_types,
        axes_units=axes_units,
        physical_pixel_size=physical_pixel_size,
        chunk_shape=chunk_shape,
        shard_shape=shard_shapes,
        channels=[ch0],
        creator_info={"name": "pytest", "version": "0.1"},
    )

    # Act
    writer.write_full_volume(data)

    # Assert
    grp = zarr.open(store_dir, mode="r")
    generated = grp.attrs.asdict()
    uri = LOCAL_RESOURCES_DIR / filename
    with open(uri, "r") as f:
        reference = json.load(f)
    assert generated["ome"] == reference["attributes"]["ome"]

    assert_valid_ome_zarr(store_dir)


@pytest.mark.parametrize(
    "zarr_format, level_shapes, axes_names, axes_types, chunk_size, shard_shape",
    [
        # 3D TYX small
        (
            2,
            [(2, 4, 4), (2, 2, 2), (2, 1, 1)],
            ["t", "y", "x"],
            ["time", "space", "space"],
            (1, 1, 1),
            None,
        ),
        (
            3,
            [(2, 4, 4), (2, 2, 2), (2, 1, 1)],
            ["t", "y", "x"],
            ["time", "space", "space"],
            (1, 1, 1),
            [(2, 4, 4), (2, 2, 2), (2, 1, 1)],
        ),
        # 3D TYX
        (
            2,
            [(3, 6, 6), (3, 2, 2), (3, 1, 1)],
            ["t", "y", "x"],
            ["time", "space", "space"],
            (1, 1, 1),
            None,
        ),
        (
            3,
            [(3, 6, 6), (3, 2, 2), (3, 1, 1)],
            ["t", "y", "x"],
            ["time", "space", "space"],
            (1, 1, 1),
            [(3, 6, 6), (3, 2, 2), (3, 1, 1)],
        ),
        # 3D TYX large spatial
        (
            2,
            [(2, 128, 128), (2, 32, 32), (2, 8, 8), (2, 2, 2), (2, 1, 1)],
            ["t", "y", "x"],
            ["time", "space", "space"],
            (1, 32, 32),
            None,
        ),
        (
            3,
            [(2, 128, 128), (2, 32, 32), (2, 8, 8), (2, 2, 2), (2, 1, 1)],
            ["t", "y", "x"],
            ["time", "space", "space"],
            (1, 32, 32),
            [
                (2, 64, 64),
                (2, 64, 64),
                (2, 64, 64),
                (2, 64, 64),
                (2, 64, 64),
            ],
        ),
        # 5D TCZYX explicit levels
        (
            2,
            [
                (2, 2, 4, 128, 128),
                (2, 2, 2, 32, 32),
                (2, 2, 1, 8, 8),
                (2, 2, 1, 2, 2),
                (2, 2, 1, 1, 1),
            ],
            ["t", "c", "z", "y", "x"],
            ["time", "channel", "space", "space", "space"],
            (1, 1, 2, 32, 32),
            None,
        ),
        (
            3,
            [
                (1, 1, 2, 128, 128),
                (1, 1, 2, 64, 64),
                (1, 1, 2, 32, 32),
                (1, 1, 2, 16, 16),
                (1, 1, 2, 8, 8),
            ],
            ["t", "c", "z", "y", "x"],
            ["time", "channel", "space", "space", "space"],
            (1, 1, 2, 32, 32),
            [
                (1, 1, 2, 64, 64),
                (1, 1, 2, 64, 64),
                (1, 1, 2, 64, 64),
                (1, 1, 2, 64, 64),
                (1, 1, 2, 64, 64),
            ],
        ),
    ],
)
def test_full_vs_timepoints_equivalence(
    tmp_path: Any,
    zarr_format: int,
    level_shapes: List[Tuple[int, ...]],
    axes_names: List[str],
    axes_types: List[str],
    chunk_size: Tuple[int, ...],
    shard_shape: Optional[List[Tuple[int, ...]]],
) -> None:
    # Arrange
    shape0 = level_shapes[0]
    data = np.arange(np.prod(shape0), dtype=np.uint8).reshape(shape0)
    full_store = str(tmp_path / "full.zarr")
    tp_store = str(tmp_path / "tp.zarr")
    chunk_shape = [tuple(chunk_size) for _ in range(len(level_shapes))]

    w_full = OMEZarrWriter(
        store=full_store,
        level_shapes=level_shapes,
        dtype=data.dtype,
        zarr_format=cast(Literal[2, 3], zarr_format),
        axes_names=axes_names,
        axes_types=axes_types,
        chunk_shape=chunk_shape,
        shard_shape=shard_shape,
    )
    w_tp = OMEZarrWriter(
        store=tp_store,
        level_shapes=level_shapes,
        dtype=data.dtype,
        zarr_format=cast(Literal[2, 3], zarr_format),
        axes_names=axes_names,
        axes_types=axes_types,
        chunk_shape=chunk_shape,
        shard_shape=shard_shape,
    )

    # Act
    w_full.write_full_volume(data)
    dask_data = da.from_array(data, chunks=chunk_size)
    w_tp.write_timepoints(dask_data)

    # Assert
    grp_full = zarr.open(full_store, mode="r")
    grp_tp = zarr.open(tp_store, mode="r")
    for lvl, _ in enumerate(w_full.level_shapes):
        arr_full = grp_full[str(lvl)]
        arr_tp = grp_tp[str(lvl)]
        np.testing.assert_array_equal(arr_full[...], arr_tp[...])  # data
        assert arr_full.chunks == chunk_shape[lvl]
        assert arr_tp.chunks == chunk_shape[lvl]
        if zarr_format == 3:  # shards (v3)
            assert shard_shape is not None
            expected_shard = shard_shape[lvl]
            assert arr_full.shards == expected_shard
            assert arr_tp.shards == expected_shard


def _open_and_write_region(
    store_path: str,
    region: Tuple[slice, ...],
    block: np.ndarray,
) -> None:
    """Worker entry point: attach to an existing store via ``open()`` in a fresh
    process and write one shard-aligned region. Module-level so it is picklable
    for ``multiprocessing`` with the ``spawn`` start method.
    """
    OMEZarrWriter.open(store_path).write_region(block, region)


def test_two_processes_attach_and_write_match_source(tmp_path: pathlib.Path) -> None:
    """
    End-to-end check of the parallel ingestion path for write_region
    """
    level_shapes = [(4, 1, 2, 32, 32), (4, 1, 2, 16, 16)]
    chunk_shapes = [(1, 1, 1, 16, 16), (1, 1, 1, 8, 8)]
    shard_shapes = [(2, 1, 2, 32, 32), (2, 1, 2, 16, 16)]  # T split into 2 shards
    axes_names = ["t", "c", "z", "y", "x"]

    source = np.arange(np.prod(level_shapes[0]), dtype=np.uint16).reshape(
        level_shapes[0]
    )

    def make_writer(store: str) -> OMEZarrWriter:
        return OMEZarrWriter(
            store=store,
            level_shapes=level_shapes,
            dtype=source.dtype,
            zarr_format=3,
            axes_names=axes_names,
            chunk_shape=chunk_shapes,
            shard_shape=shard_shapes,
        )

    # The correct single-process pyramid rendering of the source (oracle).
    ref_store = str(tmp_path / "ref.zarr")
    make_writer(ref_store).write_full_volume(source)

    # Parent initializes the store; two worker processes attach and write halves.
    out_store = str(tmp_path / "out.zarr")
    make_writer(out_store).initialize()

    shape0 = level_shapes[0]

    def t_region(t0: int, t1: int) -> Tuple[slice, ...]:
        # Full extent on every axis except T, which is sliced to one shard.
        return tuple(
            slice(t0, t1) if ax == 0 else slice(0, shape0[ax])
            for ax in range(len(shape0))
        )

    regions = [t_region(0, 2), t_region(2, 4)]  # the two T-shards

    ctx = mp.get_context("spawn")
    procs = [
        ctx.Process(target=_open_and_write_region, args=(out_store, r, source[r]))
        for r in regions
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    assert [p.exitcode for p in procs] == [0, 0]

    out_grp = zarr.open_group(out_store, mode="r")
    ref_grp = zarr.open_group(ref_store, mode="r")

    # Level 0 reproduces the source exactly.
    np.testing.assert_array_equal(out_grp["0"][...], source)
    # Every level matches the correct rendering of the source.
    for lvl in range(len(level_shapes)):
        np.testing.assert_array_equal(
            out_grp[str(lvl)][...],
            ref_grp[str(lvl)][...],
            err_msg=f"Level {lvl} mismatch vs single-process rendering of source",
        )

    assert_valid_ome_zarr(out_store)


@pytest.mark.parametrize(
    "level_shapes",
    [
        # odd sizes, floored at each level
        [(1, 101, 75), (1, 50, 37), (1, 25, 18)],
        # factor of 3
        [(1, 99, 72), (1, 33, 24), (1, 11, 8)],
    ],
)
def test_write_region_tiles_cover_every_level(
    tmp_path: pathlib.Path, level_shapes: List[Tuple[int, ...]]
) -> None:
    # Arrange
    source = np.full(level_shapes[0], 7, dtype=np.uint8)
    writer = OMEZarrWriter(
        store=str(tmp_path / "out.zarr"),
        level_shapes=level_shapes,
        dtype=source.dtype,
    )

    # Act
    _, size_y, size_x = source.shape
    for y in range(0, size_y, 16):
        for x in range(0, size_x, 16):
            region = (
                slice(0, 1),
                slice(y, min(y + 16, size_y)),
                slice(x, min(x + 16, size_x)),
            )
            writer.write_region(source[region], region)

    # Assert
    for level in writer.datasets:
        np.testing.assert_array_equal(level[...], 7)


@pytest.mark.parametrize("write_path", ["full_volume", "timepoints", "open_region"])
@pytest.mark.parametrize("downsample_filter", [None, "linear"])
def test_downsample_filter(
    tmp_path: pathlib.Path,
    downsample_filter: Optional[Literal["linear"]],
    write_path: str,
) -> None:
    # Arrange
    level_shapes = [(2, 2, 1, 32, 32), (2, 2, 1, 16, 16), (2, 2, 1, 8, 8)]
    source = (
        np.arange(np.prod(level_shapes[0]), dtype=np.uint16).reshape(level_shapes[0])
        * 7
        + 1000
    )
    filter_kwargs: Dict[str, Any] = (
        {} if downsample_filter is None else {"downsample_filter": downsample_filter}
    )
    store = str(tmp_path / "out.zarr")

    # Act
    writer = OMEZarrWriter(
        store=store,
        level_shapes=level_shapes,
        dtype=source.dtype,
        chunk_shape=[(1, 1, 1, 16, 16), (1, 1, 1, 8, 8), (1, 1, 1, 4, 4)],
        **filter_kwargs,
    )

    if write_path == "full_volume":
        writer.write_full_volume(source)
    elif write_path == "timepoints":
        writer.write_timepoints(source)
    else:
        writer.initialize()
        region = tuple(slice(0, size) for size in source.shape)
        OMEZarrWriter.open(store, **filter_kwargs).write_region(source, region)

    # Assert
    root = zarr.open_group(store, mode="r")
    expected = source
    np.testing.assert_array_equal(root["0"][...], expected)
    for level in range(1, len(level_shapes)):
        if downsample_filter == "linear":
            # Halving Y/X linearly is the mean of each 2x2 block.
            mean = (
                expected[..., 0::2, 0::2].astype(float)
                + expected[..., 0::2, 1::2]
                + expected[..., 1::2, 0::2]
                + expected[..., 1::2, 1::2]
            ) / 4
            expected = np.rint(mean).astype(source.dtype)
        else:
            expected = expected[..., 1::2, 1::2]
        np.testing.assert_array_equal(root[str(level)][...], expected)


def test_invalid_downsample_filter_raises(tmp_path: pathlib.Path) -> None:
    # Arrange
    store = str(tmp_path / "out.zarr")

    # Act / Assert
    with pytest.raises(ValueError, match="downsample_filter"):
        OMEZarrWriter(
            store=store,
            level_shapes=[(1, 1, 1, 8, 8)],
            dtype=np.uint8,
            downsample_filter=cast(Any, "bilinear"),
        )
    with pytest.raises(ValueError, match="downsample_filter"):
        OMEZarrWriter.open(store, downsample_filter=cast(Any, "bilinear"))


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_write_to_remote_store(zarr_format: int) -> None:
    """
    Test that the OME-Zarr writer can write to remote stores, using in-memory memory://
    file system as a stand-in.
    """
    # Arrange
    level_shapes = [
        (2, 3, 4, 256, 256),  # L0 full res
        (2, 3, 4, 128, 128),  # L1 downsampled Y/X by 2
    ]

    data = np.random.randint(0, 255, size=level_shapes[0], dtype=np.uint8)
    channels = [Channel(label=f"c{i}", color="FF0000") for i in range(data.shape[1])]

    output_store = f"memory://unit_tests/output_{zarr_format}.zarr"

    kwargs = dict(
        store=output_store,
        level_shapes=level_shapes,
        dtype=data.dtype,
        zarr_format=zarr_format,
        channels=channels,
        axes_names=["t", "c", "z", "y", "x"],
        axes_types=["time", "channel", "space", "space", "space"],
        axes_units=[None, None, "micrometer", "micrometer", "micrometer"],
    )
    writer = OMEZarrWriter(**kwargs)

    # Act
    writer.write_full_volume(data)

    # Assert
    fs = fsspec.filesystem("memory")
    assert fs.exists(output_store)
    assert fs.isdir(output_store)

    assert_valid_ome_zarr(output_store, zarr_format=zarr_format)
