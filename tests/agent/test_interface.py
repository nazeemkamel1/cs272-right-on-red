import numpy as np
import torch

from agent.world_model.interface import (
    ACTION_FASTER, ACTION_IDLE, ACTION_SLOWER, GAMMA, N_ACTIONS,
    default_device, encode_message, no_message,
)
from env.intent import Intent
from env.messages import Region, Reply, RequestKind, Status
from env.observation import (
    MSG_DIM, MSG_INTENT, MSG_INTENT_STATUS, MSG_VIEW, MSG_VIEW_STATUS,
    REGION_MSG_DIM, VIEW_DIM,
)


def test_constants():
    assert GAMMA == 0.99 and N_ACTIONS == 3
    assert (ACTION_SLOWER, ACTION_IDLE, ACTION_FASTER) == (0, 1, 2)
    assert isinstance(default_device(), torch.device)


def test_no_message_shape_and_content():
    m = no_message(3)
    assert m.shape == (3, MSG_DIM) and m.dtype == torch.float32
    assert no_message().shape == (1, MSG_DIM)
    for r in range(2):
        blk = m[:, r * REGION_MSG_DIM:(r + 1) * REGION_MSG_DIM]
        assert torch.equal(blk[:, MSG_INTENT_STATUS], torch.tensor([[1.0, 0, 0]] * 3))
        assert torch.equal(blk[:, MSG_VIEW_STATUS], torch.tensor([[1.0, 0, 0]] * 3))
        assert blk[:, MSG_INTENT].abs().sum() == 0 and blk[:, MSG_VIEW].abs().sum() == 0


def test_encode_message_blocks_differ_and_slices():
    view = np.arange(1, VIEW_DIM + 1, dtype=np.float32)
    k = (Region.NEAR, RequestKind.INTENT)
    kv = (Region.FAR, RequestKind.VIEW)
    none = encode_message({})
    empty = encode_message({k: Reply(status=Status.EMPTY)})
    content = encode_message({k: Reply(status=Status.CONTENT, intent=Intent.RIGHT)})
    assert none.shape == (MSG_DIM,) and none.dtype == np.float32
    assert not np.array_equal(none, empty)
    assert not np.array_equal(none, content)
    assert not np.array_equal(empty, content)
    assert np.array_equal(none, no_message()[0].numpy())
    n = none[:REGION_MSG_DIM]
    e = empty[:REGION_MSG_DIM]
    c = content[:REGION_MSG_DIM]
    assert list(e[MSG_INTENT_STATUS]) == [0, 1, 0] and e[MSG_INTENT].sum() == 0
    assert list(c[MSG_INTENT_STATUS]) == [0, 0, 1] and list(c[MSG_INTENT]) == [1, 0, 0]
    assert list(n[MSG_VIEW_STATUS]) == [1, 0, 0]
    v = encode_message({kv: Reply(status=Status.CONTENT, view=view),
                        (Region.FAR, RequestKind.INTENT): Reply(status=Status.CONTENT, intent=Intent.LEFT)})
    far = v[REGION_MSG_DIM:]
    assert list(far[MSG_VIEW_STATUS]) == [0, 0, 1]
    assert np.array_equal(far[MSG_VIEW], view)
    assert list(far[MSG_INTENT]) == [0, 0, 1]
    assert list(v[:REGION_MSG_DIM][MSG_INTENT_STATUS]) == [1, 0, 0]
