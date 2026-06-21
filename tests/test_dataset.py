from flyworld.dataset import SequenceDataset


def test_sequence_dataset_never_crosses_episode_boundary(tmp_path):
    path = tmp_path / "transitions.npz"
    SequenceDataset.write_test_fixture(path, episode_lengths=[4, 4])
    dataset = SequenceDataset(path, sequence_length=4, death_horizon=10)
    assert len(dataset) == 2
    assert all(item["episode_id"].unique().numel() == 1 for item in dataset)


def test_death_horizon_marks_steps_before_terminal(tmp_path):
    path = tmp_path / "transitions.npz"
    SequenceDataset.write_test_fixture(path, episode_lengths=[4], terminal_last=True)
    item = SequenceDataset(path, sequence_length=4, death_horizon=2)[0]
    assert item["death_within_horizon"].tolist() == [False, False, True, True]
