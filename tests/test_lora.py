import torch
from torch import nn

from pid.lora import LoRALinear, count_parameters, inject_lora, merge_lora


def test_lora_starts_as_identity_of_base():
    torch.manual_seed(0)
    base = nn.Linear(16, 8)
    x = torch.randn(4, 16)
    expected = base(x)
    lora = LoRALinear(base, r=4, alpha=8, dropout=0.0)
    assert torch.allclose(lora(x), expected)


def test_only_lora_params_are_trainable():
    model = nn.Sequential()
    model.add_module("q_lin", nn.Linear(16, 16))
    model.add_module("other", nn.Linear(16, 16))
    for p in model.parameters():
        p.requires_grad = False
    assert inject_lora(model, ("q_lin",), r=2) == 1
    trainable, _ = count_parameters(model)
    assert trainable == 2 * 16 + 16 * 2


def test_merge_gives_same_output():
    torch.manual_seed(0)
    lora = LoRALinear(nn.Linear(16, 8), r=4, alpha=8, dropout=0.0)
    with torch.no_grad():
        lora.lora_B.normal_()
    x = torch.randn(3, 16)
    before = lora(x)
    model = nn.Sequential(lora)
    merge_lora(model)
    assert torch.allclose(model(x), before, atol=1e-5)


def test_gradients_flow_only_to_adapters():
    torch.manual_seed(0)
    lora = LoRALinear(nn.Linear(8, 8), r=2, dropout=0.0)
    lora(torch.randn(2, 8)).sum().backward()
    assert lora.base.weight.grad is None
    assert lora.lora_A.grad is not None and lora.lora_B.grad is not None
