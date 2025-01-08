# Copyright [2025] [Hangyu Zhou]

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from collections import OrderedDict


def state_dict_sub(a: OrderedDict, b: OrderedDict, inplace: bool = True) -> OrderedDict:
    """
    Returns the difference between two state dicts `a-b`.

    Args:
        a (OrderedDict): The first state dict.
        b (OrderedDict): The second state dict.
        inplace (bool): Whether to modify the state dicts in place.
    Returns:
        OrderedDict: The difference between the two state dicts.
    """
    if inplace:
        diff = a
    else:
        diff = OrderedDict()
    for k in a:
        if k in b:
            diff[k] = a[k] - b[k]
        else:
            raise KeyError(f"Key {k} found in 'a' but not in 'b'")
    return diff


def state_dict_sum(state_dicts: list[OrderedDict], inplace: bool = True) -> OrderedDict:
    """
    Returns the sum of a list of state dicts.

    Args:
        state_dicts (list[OrderedDict]): A list of state dicts.
        inplace (bool): Whether to modify the state dicts in place.
    Returns:
        OrderedDict: The sum of the state dicts.
    """
    if inplace:
        sum_sd = state_dicts[0]
    else:
        sum_sd = OrderedDict()
    for key in state_dicts[0]:
        sum_sd[key] = sum([state_dict[key] for state_dict in state_dicts])
    return sum_sd


def state_dict_mul(state_dict: OrderedDict, scalar: float, inplace: bool = True) -> OrderedDict:
    """
    Returns the product of a state dict with a scalar.

    Args:
        state_dict (OrderedDict): The state dict.
        scalar (float): The scalar.
        inplace (bool): Whether to modify the state dict in place.
    Returns:
        OrderedDict: The product of the state dict with the scalar.
    """
    if inplace:
        for key in state_dict:
            state_dict[key] *= scalar
        return state_dict
    else:
        return OrderedDict({key: scalar * value for key, value in state_dict.items()})


def state_dict_to_device(state_dict: OrderedDict, device: str) -> OrderedDict:
    """
    Moves the state dict to the specified device.
    """
    return OrderedDict({key: value.to(device) for key, value in state_dict.items()})


#TODO: reorganize the code
import torch
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, pipeline
from accelerate import infer_auto_device_map, init_empty_weights


def get_model(model_name, device, memory_map=None, cache_dir: str = '/scratch/hz477/hf_models'):
    # multi-gpu
    if device == "auto" or isinstance(device, list):
        
        # if gpus are specified, distributes according to the memory map
        if isinstance(device, list):
            assert memory_map is not None, "memory_map must be specified when using multiple gpus"
            config = AutoConfig.from_pretrained(model_name, cache_dir=cache_dir)
            with init_empty_weights():
                model = AutoModelForCausalLM.from_config(config)

            device_map = infer_auto_device_map(model, memory_map, no_split_module_classes=["LlamaDecoderLayer"])

        else:
            # use all available gpus
            device_map = "auto"

        return transformers.AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
            cache_dir=cache_dir,
        )
    else: # single-gpu or cpu
        return transformers.AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            cache_dir=cache_dir,
        ).to(device)


def get_tokenizer(tokenizer_name, cache_dir: str = '/scratch/hz477/hf_models'):
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        tokenizer_name, use_fast=False, trust_remote_code=True, cache_dir=cache_dir
    )

    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        else:
            tokenizer.pad_token_id = 0

    return tokenizer