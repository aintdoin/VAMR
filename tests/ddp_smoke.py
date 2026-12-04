from __future__ import annotations

import torch
from accelerate import Accelerator

from vamr.qhpo.modeling import ppo_loss
from vamr.qhpo.train import _gather_objects, _select_rank_rows


def main() -> None:
    accelerator = Accelerator()
    model = torch.nn.Linear(2, 1, bias=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    model, optimizer = accelerator.prepare(model, optimizer)

    local_rows = _select_rank_rows(
        list(range(8)),
        rank=accelerator.process_index,
        world_size=accelerator.num_processes,
    )
    gathered = sorted(_gather_objects(accelerator, local_rows))
    if gathered != list(range(8)):
        raise AssertionError(f"bad gathered rollout rows: {gathered}")

    optimizer.zero_grad(set_to_none=True)
    x = torch.tensor([[float(accelerator.process_index), 1.0]], device=accelerator.device)
    prediction = model(x).squeeze()
    new = torch.stack([prediction, prediction * 0.5])
    old = new.detach() - 0.01
    reference = new.detach() - 0.02
    loss, _metrics = ppo_loss(
        new, old, reference, advantage=0.5,
        clip_ratio=0.2, kl_coefficient=0.02,
    )
    accelerator.backward(loss)
    accelerator.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    parameters = accelerator.unwrap_model(model).weight.detach()
    gathered_parameters = accelerator.gather(parameters.reshape(1, -1))
    if accelerator.is_main_process:
        first = gathered_parameters[0]
        if not torch.allclose(gathered_parameters, first.expand_as(gathered_parameters)):
            raise AssertionError("DDP parameters diverged after optimizer step")
    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
