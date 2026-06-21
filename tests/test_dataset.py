import numpy as np

from flyworld.dataset import SequenceDataset, split_by_episode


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


def test_split_by_episode_never_leaks_episode_between_splits(tmp_path):
    source = tmp_path / "all.npz"
    SequenceDataset.write_test_fixture(source, episode_lengths=[2] * 10)
    paths = split_by_episode(source, tmp_path)
    episode_sets = [
        set(np.load(paths[name])["episode_id"].tolist())
        for name in ["train", "validation", "test"]
    ]
    assert [len(values) for values in episode_sets] == [8, 1, 1]
    assert episode_sets[0].isdisjoint(episode_sets[1])
    assert episode_sets[0].isdisjoint(episode_sets[2])
    assert episode_sets[1].isdisjoint(episode_sets[2])
