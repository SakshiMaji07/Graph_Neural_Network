import pytest
import torch

from src.losses.info_nce import InfoNCELoss, _contrastive_masks


def test_identical_views_have_low_loss_and_perfect_instance_top1() -> None:
    projections = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    scene_idx = torch.tensor([0, 1], dtype=torch.long)

    loss, stats = InfoNCELoss(temperature=0.2)(
        projections,
        projections.clone(),
        scene_idx,
    )

    assert torch.isfinite(loss)
    assert loss.item() < 0.02
    assert stats["instance_top1_acc"] == 1.0
    assert stats["pos_sim_mean"] == pytest.approx(1.0)


def test_exclude_policy_mask_removes_same_scene_non_positive_pairs() -> None:
    scene_idx = torch.tensor([0, 0, 1], dtype=torch.long)

    positive_mask, negative_mask = _contrastive_masks(scene_idx, torch.device("cpu"))

    assert positive_mask.shape == negative_mask.shape == (6, 6)
    assert torch.equal(positive_mask.nonzero(), torch.tensor([[0, 3], [1, 4], [2, 5], [3, 0], [4, 1], [5, 2]]))
    assert not negative_mask.diagonal().any()
    assert not negative_mask[0, 1] and not negative_mask[0, 4]
    assert not negative_mask[1, 0] and not negative_mask[4, 3]
    assert negative_mask[0, 2] and negative_mask[0, 5]
    assert negative_mask.sum().item() == 16


def test_symmetric_nt_xent_returns_loss_and_detached_stats() -> None:
    p1 = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    p2 = torch.tensor([[0.9, 0.1], [0.1, 0.9]], requires_grad=True)
    scene_idx = torch.tensor([0, 1], dtype=torch.long)

    loss, stats = InfoNCELoss(temperature=0.2)(p1, p2, scene_idx)

    assert loss.ndim == 0
    assert torch.isfinite(loss)
    assert set(stats) == {
        "pos_sim_mean",
        "neg_sim_mean",
        "instance_top1_acc",
        "num_valid_negatives",
    }
    assert all(isinstance(value, float) for value in stats.values())
    assert stats["pos_sim_mean"] > stats["neg_sim_mean"]
    assert stats["instance_top1_acc"] == 1.0
    # Each of four anchors has two negatives from the other instance.
    assert stats["num_valid_negatives"] == 8.0

    loss.backward()
    assert p1.grad is not None and torch.isfinite(p1.grad).all()
    assert p2.grad is not None and torch.isfinite(p2.grad).all()


def test_same_scene_exclude_removes_other_hypotheses_as_negatives() -> None:
    p1 = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
    p2 = torch.tensor([[0.9, 0.1], [0.1, 0.9], [-0.9, 0.1]])
    scene_idx = torch.tensor([0, 0, 1], dtype=torch.long)

    _, stats = InfoNCELoss(same_scene_policy="exclude")(p1, p2, scene_idx)

    # Four anchors from scene 0 each have two scene-1 negatives;
    # two anchors from scene 1 each have four scene-0 negatives.
    assert stats["num_valid_negatives"] == 16.0


def test_same_scene_negative_policy_treats_other_instances_as_negatives() -> None:
    p1 = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    p2 = torch.tensor([[0.9, 0.1], [0.1, 0.9]])
    scene_idx = torch.tensor([4, 4], dtype=torch.long)

    _, stats = InfoNCELoss(same_scene_policy="negative")(p1, p2, scene_idx)

    assert stats["num_valid_negatives"] == 8.0


def test_raises_when_every_anchor_has_no_valid_negatives() -> None:
    p1 = torch.randn(2, 4)
    p2 = torch.randn(2, 4)
    same_scene_idx = torch.tensor([3, 3], dtype=torch.long)

    with pytest.raises(ValueError, match="every anchor has zero valid negatives"):
        InfoNCELoss(same_scene_policy="exclude")(p1, p2, same_scene_idx)

    with pytest.raises(ValueError, match="every anchor has zero valid negatives"):
        InfoNCELoss(same_scene_policy="negative")(
            p1[:1], p2[:1], same_scene_idx[:1]
        )


@pytest.mark.parametrize(
    ("temperature", "policy", "message"),
    [
        (0.0, "exclude", "temperature must be finite and positive"),
        (-0.1, "exclude", "temperature must be finite and positive"),
        (float("inf"), "exclude", "temperature must be finite and positive"),
        (0.2, "invalid", "same_scene_policy must be either"),
    ],
)
def test_rejects_invalid_configuration(
    temperature: float,
    policy: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        InfoNCELoss(temperature=temperature, same_scene_policy=policy)


def test_rejects_mismatched_inputs_and_non_long_scene_indices() -> None:
    criterion = InfoNCELoss()
    p1 = torch.randn(2, 4)
    p2 = torch.randn(2, 4)

    with pytest.raises(ValueError, match="same shape"):
        criterion(p1, p2[:1], torch.tensor([0, 1], dtype=torch.long))
    with pytest.raises(ValueError, match="LongTensor"):
        criterion(p1, p2, torch.tensor([0.0, 1.0]))