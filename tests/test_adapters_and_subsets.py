from pathlib import Path

import numpy as np
import pynapple as nap
import pytest
import tensorflow as tf

from neuroencoders.importData.adapters import (
    MobsLegacyAdapter,
    NeuroscopeAdapter,
    auto_detect_adapter,
)
from neuroencoders.importData.epochs_management import (
    array_to_intervalset,
    intervalset_to_array,
    resolve_epochs,
)
from neuroencoders.importData.rawdata_parser import build_tfrec_from_adapter


def _write_dummy_xml(
    path: Path, n_channels: int, groups: list[list[int]], sr: int = 20000
):
    grp_xml = ""
    for g in groups:
        ch_xml = "".join(f"<channel skip='0'>{c}</channel>" for c in g)
        grp_xml += f"<group>{ch_xml}</group>"
    xml_content = f"""<?xml version="1.0" encoding="UTF-8"?>
<parameters>
  <acquisitionSystem>
    <nChannels>{n_channels}</nChannels>
    <samplingRate>{sr}</samplingRate>
  </acquisitionSystem>
  <anatomicalDescription>
    <channelGroups>{grp_xml}</channelGroups>
  </anatomicalDescription>
</parameters>"""
    path.write_text(xml_content)


def _create_synthetic_session(
    folder: Path,
    name: str,
    n_channels: int = 7,
    groups: list[list[int]] = None,
    duration_s: float = 2.0,
    sr: int = 20000,
    whl_sr: float = 40.0,
    with_whl: bool = True,
):
    folder.mkdir(parents=True, exist_ok=True)
    groups = groups or [[0, 1, 2], [3, 4, 5, 6]]  # uneven shanks (3 & 4)
    n_samples = int(duration_s * sr)
    rng = np.random.default_rng(42)
    data = rng.normal(0, 10, size=(n_samples, n_channels)).astype(np.int16)
    # Inject clear negative spikes every 0.2s on channel 0 and channel 3
    for t_s in np.arange(0.2, duration_s - 0.1, 0.2):
        idx = int(t_s * sr)
        data[idx, 0] = -250
        data[idx, 3] = -250

    (folder / f"{name}.dat").write_bytes(data.tobytes())
    _write_dummy_xml(
        folder / f"{name}.xml", n_channels=n_channels, groups=groups, sr=sr
    )

    if with_whl:
        n_whl = int(duration_s * whl_sr)
        x = np.linspace(0, 100, n_whl)
        y = np.linspace(50, 150, n_whl)
        whl = np.column_stack([x, y, x + 1, y + 1])
        whl[0, :] = -1  # occluded frame
        np.savetxt(folder / f"{name}.whl", whl, fmt="%.3f")


def test_mobs_legacy_retrocompatibility(tmp_path):
    """Classical MOBS folder with nnBehavior.mat must auto-detect as MobsLegacyAdapter."""
    _create_synthetic_session(tmp_path, "MOBS_session", with_whl=False)
    (tmp_path / "nnBehavior.mat").write_bytes(b"")  # marker file

    adapter = auto_detect_adapter(tmp_path)
    assert isinstance(adapter, MobsLegacyAdapter)

    geom = adapter.get_geometry()
    assert geom.n_groups == 2
    assert geom.n_channels_per_group == [3, 4]
    assert geom.max_channels_per_group == 4


def test_hc2_multi_session_concatenation_and_cross_session_split(tmp_path):
    """Multi-.dat animal folder concatenates sessions and supports Day 1 -> Day 2 split."""
    _create_synthetic_session(tmp_path / "ec013_day1", "ec013_day1", duration_s=2.0)
    _create_synthetic_session(tmp_path / "ec013_day2", "ec013_day2", duration_s=3.0)

    adapter = auto_detect_adapter(
        tmp_path, session_mode="multi", whl_sampling_rate=40.0
    )
    assert isinstance(adapter, NeuroscopeAdapter)

    rec = adapter.load_recording()
    assert pytest.approx(rec.get_total_duration(), abs=1e-3) == 5.0

    sessions = adapter.get_session_intervals()
    assert set(sessions.keys()) == {"ec013_day1", "ec013_day2"}
    assert pytest.approx(sessions["ec013_day2"].start[0], abs=1e-3) == 2.0

    # Cross-session split: train on Day 1, decode on Day 2
    epochs = resolve_epochs(
        adapter,
        mode="cross_session",
        train_sessions=["ec013_day1"],
        test_sessions=["ec013_day2"],
    )
    assert epochs["train"].end[-1] <= 2.01
    assert epochs["test"].start[0] >= 1.99


def test_manual_interactive_epoch_selection_callback(tmp_path):
    """Verify 'by hand' selection hook integrates cleanly with resolve_epochs."""
    _create_synthetic_session(tmp_path, "ec013_s1", duration_s=2.0)
    adapter = NeuroscopeAdapter(tmp_path, session_mode="single", whl_sampling_rate=40.0)

    def mock_hand_selector(behavior, session_intervals=None):
        return nap.IntervalSet(start=[0.5], end=[1.2])

    epochs = resolve_epochs(adapter, mode="manual", custom_selector=mock_hand_selector)
    assert pytest.approx(epochs["train"].start[0], abs=1e-3) == 0.5
    assert pytest.approx(epochs["train"].end[0], abs=1e-3) == 1.2
    # Legacy array round-trip check
    arr = intervalset_to_array(epochs["train"])
    assert arr.shape == (1, 2)
    assert len(array_to_intervalset(arr)) == 1


def test_epoch_scoped_tfrec_generation(tmp_path):
    """TFRecord builder should only extract spikes inside the requested train subset."""
    _create_synthetic_session(tmp_path, "ec013_s1", duration_s=2.0)
    adapter = NeuroscopeAdapter(tmp_path, session_mode="single", whl_sampling_rate=40.0)
    train_epochs = nap.IntervalSet(start=[0.0], end=[1.0])

    tfrec_path = build_tfrec_from_adapter(
        adapter,
        output_dir=tmp_path / "tfrecs",
        epochs=train_epochs,
        subset_name="train",
    )
    assert tfrec_path.exists()
    assert tfrec_path.name == "dataset_train.tfrec"

    # Verify all serialized spikes fall strictly inside [0.0, 1.0] and are padded to 4 channels
    count = 0
    for raw_record in tf.data.TFRecordDataset(str(tfrec_path)):
        ex = tf.train.Example()
        ex.ParseFromString(raw_record.numpy())
        t_spike = ex.features.feature["time"].float_list.value[0]
        wf = ex.features.feature["waveform"].float_list.value
        target_dim = ex.features.feature["target_dim"].int64_list.value[0]
        assert 0.0 <= t_spike <= 1.0
        assert len(wf) == 32 * 4  # padded to max_channels_per_group=4
        assert target_dim == 2
        count += 1
    assert count > 0
