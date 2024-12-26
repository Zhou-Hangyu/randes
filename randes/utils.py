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


def state_dict_sub(a: OrderedDict, b: OrderedDict) -> OrderedDict:
    """
    Returns the difference between two state dicts `a-b`.

    Args:
        a (OrderedDict): The first state dict.
        b (OrderedDict): The second state dict.

    Returns:
        OrderedDict: The difference between the two state dicts.
    """
    diff = OrderedDict()
    for k in a:
        if k in b:
            diff[k] = a[k] - b[k]
        else:
            raise KeyError(f"Key {k} found in 'a' but not in 'b'")
    return diff


def state_dict_sum(state_dicts: list[OrderedDict]) -> OrderedDict:
    """
    Returns the sum of a list of state dicts.

    Args:
        state_dicts (list[OrderedDict]): A list of state dicts.

    Returns:
        OrderedDict: The sum of the state dicts.
    """
    sum_sd = OrderedDict()
    for key in state_dicts[0]:
        sum_sd[key] = sum([state_dict[key] for state_dict in state_dicts])
    return sum_sd


def state_dict_mul(state_dict: OrderedDict, scalar: float) -> OrderedDict:
    """
    Returns the product of a state dict with a scalar.

    Args:
        state_dict (OrderedDict): The state dict.
        scalar (float): The scalar.

    Returns:
        OrderedDict: The product of the state dict with the scalar.
    """
    return OrderedDict({key: scalar * value for key, value in state_dict.items()})
