import pytest
import torch
import torch.nn.functional as F
from sgl_kernel import verify_tree_greedy


def test_verify_tree_greedy():
    candidates = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5],
            [7, 8, 9, 10, 11, 12],
        ],
        dtype=torch.int64,
        device="cuda",
    )
    retrive_index = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5],
            [6, 7, 8, 9, 10, 11],
        ],
        dtype=torch.int64,
        device="cuda",
    )
    retrive_next_token = torch.tensor(
        [
            [1, 2, -1, 4, 5, -1],
            [4, 2, 3, -1, 5, -1],
        ],
        dtype=torch.int64,
        device="cuda",
    )
    retrive_next_sibling = torch.tensor(
        [
            [-1, 3, -1, -1, -1, -1],
            [-1, -1, -1, -1, 1, -1],
        ],
        dtype=torch.int64,
        device="cuda",
    )

    target_logits = torch.full((2, 6, 20), 1, dtype=torch.float32, device="cuda")
    target_logits[0, 0, 3] = 10
    target_logits[0, 3, 4] = 10
    target_logits[0, 4, 5] = 10
    target_logits[1, 0, 11] = 10
    target_logits[1, 4, 12] = 10
    for i in range(target_logits.shape[0]):
        for j in range(target_logits.shape[1]):
            if torch.max(target_logits[i][j]) < 10:
                target_logits[i][j][18] = 10

    target_predict = torch.argmax(target_logits, dim=-1)
    predict_shape = (12,)

    bs = candidates.shape[0]
    num_spec_step = 4

    predicts = torch.full(
        predict_shape, -1, dtype=torch.int32, device="cuda"
    )  # mutable
    accept_index = torch.full(
        (bs, num_spec_step), -1, dtype=torch.int32, device="cuda"
    )  # mutable
    accept_token_num = torch.full((bs,), 0, dtype=torch.int32, device="cuda")  # mutable

    verify_tree_greedy(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_token_num,
        candidates=candidates,
        retrive_index=retrive_index,
        retrive_next_token=retrive_next_token,
        retrive_next_sibling=retrive_next_sibling,
        target_predict=target_predict,
    )

    # Check the expected output.
    assert predicts.tolist() == [3, -1, -1, 4, 5, 18, 11, -1, -1, -1, 12, 18]
    assert accept_index.tolist() == [
        [0, 3, 4, 5],
        [6, 10, 11, -1],
    ]
    assert accept_token_num.tolist() == [3, 2]


def test_verify_tree_greedy_with_fixed_spec_tokens():
    # Chain mode: bs=2, num_draft_tokens=5, num_spec_step=5.
    # Request 0: K=3 (force-accept first 3 drafts; the 4th draft is rejected).
    # Request 1: K=-1 (no override; normal verification with 2 natural accepts).
    bs = 2
    num_draft_tokens = 5
    num_spec_step = 5

    candidates = torch.tensor(
        [
            [100, 200, 300, 400, 500],  # request 0 (will force-accept indices 1..3)
            [1000, 1001, 1002, 1003, 1004],  # request 1
        ],
        dtype=torch.int64,
        device="cuda",
    )
    # Chain: retrive_index[i, j] = i * num_draft_tokens + j
    retrive_index = torch.tensor(
        [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]],
        dtype=torch.int64,
        device="cuda",
    )
    # Chain: next_token always points to j+1; final position has no child.
    retrive_next_token = torch.tensor(
        [[1, 2, 3, 4, -1], [1, 2, 3, 4, -1]],
        dtype=torch.int64,
        device="cuda",
    )
    # Chain: no siblings.
    retrive_next_sibling = torch.full(
        (bs, num_draft_tokens), -1, dtype=torch.int64, device="cuda"
    )

    # target_predict is the target model's argmax at each draft position.
    # Request 1 (no override): positions 0 and 1 match draft (natural accepts),
    # position 2 mismatches (stops the chain), position 7 holds the bonus.
    target_predict = torch.tensor(
        [
            [9991, 9992, 9993, 7777, 9995],  # request 0; predict[3] (=7777) is bonus
            [1001, 1002, 9999, 9994, 9995],  # request 1; predict[7] (=9999) is bonus
        ],
        dtype=torch.int64,
        device="cuda",
    )

    predicts = torch.full(
        (bs * num_draft_tokens,), -1, dtype=torch.int32, device="cuda"
    )
    accept_index = torch.full(
        (bs, num_spec_step), -1, dtype=torch.int32, device="cuda"
    )
    accept_token_num = torch.zeros((bs,), dtype=torch.int32, device="cuda")

    fixed_spec_tokens = torch.tensor([3, -1], dtype=torch.int32, device="cuda")

    verify_tree_greedy(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_token_num,
        candidates=candidates,
        retrive_index=retrive_index,
        retrive_next_token=retrive_next_token,
        retrive_next_sibling=retrive_next_sibling,
        target_predict=target_predict,
        fixed_spec_tokens=fixed_spec_tokens,
    )

    # Request 0 (K=3): predicts[0..2] = draft tokens at positions 1..3,
    # predicts[3] = target bonus. accept_index = [0, 1, 2, 3, -1].
    # Request 1 (no override): predicts[5..6] = matched drafts at positions 1..2,
    # predicts[7] = bonus. accept_index = [5, 6, 7, -1, -1].
    expected_predicts = [200, 300, 400, 7777, -1, 1001, 1002, 9999, -1, -1]
    assert predicts.tolist() == expected_predicts, predicts.tolist()
    assert accept_index.tolist() == [
        [0, 1, 2, 3, -1],
        [5, 6, 7, -1, -1],
    ], accept_index.tolist()
    assert accept_token_num.tolist() == [3, 2], accept_token_num.tolist()


def test_verify_tree_greedy_backward_compat_when_all_no_override():
    # Passing fixed_spec_tokens filled with -1 must reproduce the no-override
    # result bit-for-bit (regression guard for the K = -1 sentinel path).
    bs = 2
    num_draft_tokens = 5
    num_spec_step = 5

    candidates = torch.tensor(
        [[100, 1, 2, 3, 4], [1000, 11, 12, 13, 14]],
        dtype=torch.int64,
        device="cuda",
    )
    retrive_index = torch.tensor(
        [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]],
        dtype=torch.int64,
        device="cuda",
    )
    retrive_next_token = torch.tensor(
        [[1, 2, 3, 4, -1], [1, 2, 3, 4, -1]],
        dtype=torch.int64,
        device="cuda",
    )
    retrive_next_sibling = torch.full(
        (bs, num_draft_tokens), -1, dtype=torch.int64, device="cuda"
    )
    target_predict = torch.tensor(
        [[1, 2, 9999, 9, 9], [11, 12, 13, 9999, 9]],
        dtype=torch.int64,
        device="cuda",
    )

    def run(fixed):
        predicts = torch.full(
            (bs * num_draft_tokens,), -1, dtype=torch.int32, device="cuda"
        )
        accept_index = torch.full(
            (bs, num_spec_step), -1, dtype=torch.int32, device="cuda"
        )
        accept_token_num = torch.zeros((bs,), dtype=torch.int32, device="cuda")
        verify_tree_greedy(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_token_num,
            candidates=candidates,
            retrive_index=retrive_index,
            retrive_next_token=retrive_next_token,
            retrive_next_sibling=retrive_next_sibling,
            target_predict=target_predict,
            fixed_spec_tokens=fixed,
        )
        return predicts.tolist(), accept_index.tolist(), accept_token_num.tolist()

    baseline = run(None)
    with_neg_one = run(torch.full((bs,), -1, dtype=torch.int32, device="cuda"))
    assert baseline == with_neg_one


if __name__ == "__main__":
    pytest.main([__file__])
