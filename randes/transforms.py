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

import torch
import random
import numpy as np
from abc import ABC, abstractmethod
from collections import OrderedDict


class RandTransforms(ABC):
    """
    Base class for random transformations on a state_dict.
    """

    @abstractmethod
    def transform(self, delta: OrderedDict, target_layers: list, seed: int):
        """Applies the random transformation to the state_dict."""
        pass

    @abstractmethod
    def reverse(self, delta_superposition: OrderedDict, target_layers: list, seed: int):
        """Reverses the random transformation."""
        pass


class LayerShuffle(RandTransforms):
    """
    Shuffles the order of target layers in the state_dict within groups.
    """

    def _get_layer_groups(self, target_layers):
        """Groups target layers based on their base names (names without the layer number)."""
        # Find the index of the layer number (assuming the first number in the layer name).
        layer_number_idx = None
        for layer in target_layers:
            layer_parts = layer.split(".")
            for i, part in enumerate(layer_parts):
                if part.isdigit():
                    layer_number_idx = i
                    break
            if layer_number_idx is not None:
                print(f"Layer number index: {layer_number_idx}")
                print(
                    f"Example layer name: {layer}, identified layer number: {layer_parts[layer_number_idx]}"
                )
                break

        target_layer_groups = {}
        for layer in target_layers:
            layer_parts = layer.split(".")
            if (
                layer_number_idx is None
                or layer_number_idx >= len(layer_parts)
                or not layer_parts[layer_number_idx].isdigit()
            ):
                continue  # Skip layers without a number at the expected index
            base_name = ".".join(
                layer_parts[:layer_number_idx] + layer_parts[layer_number_idx + 1 :]
            )
            layer_number = int(layer_parts[layer_number_idx])
            if base_name not in target_layer_groups:
                target_layer_groups[base_name] = []
            target_layer_groups[base_name].append((layer_number, layer))

        return target_layer_groups, layer_number_idx

    def _get_shuffle_mapping(self, target_layers, seed):
        """Generates the shuffle mapping for each group based on the seed."""
        target_layer_groups, layer_number_idx = self._get_layer_groups(target_layers)

        shuffle_mapping = {}
        random.seed(seed)
        for base_name, layer_group in target_layer_groups.items():
            layer_numbers = [ln for ln, _ in layer_group]
            shuffled_numbers = layer_numbers.copy()
            random.shuffle(shuffled_numbers)
            shuffle_mapping[base_name] = {
                original: shuffled
                for original, shuffled in zip(layer_numbers, shuffled_numbers)
            }

        return shuffle_mapping, layer_number_idx

    def transform(self, delta: OrderedDict, target_layers: list, seed: int):
        """Shuffles the layers within their groups based on the provided seed."""
        shuffle_mapping, layer_number_idx = self._get_shuffle_mapping(
            target_layers, seed
        )

        shuffled_state_dict = OrderedDict()
        for layer in delta:
            layer_parts = layer.split(".")
            if (
                layer_number_idx is None
                or layer_number_idx >= len(layer_parts)
                or not layer_parts[layer_number_idx].isdigit()
                or layer not in target_layers
            ):
                shuffled_state_dict[layer] = delta[layer]  # Keep as is
                continue

            base_name = ".".join(
                layer_parts[:layer_number_idx] + layer_parts[layer_number_idx + 1 :]
            )
            layer_number = int(layer_parts[layer_number_idx])

            new_layer_number = shuffle_mapping[base_name][layer_number]
            new_layer_name = ".".join(
                layer_parts[:layer_number_idx]
                + [str(new_layer_number)]
                + layer_parts[layer_number_idx + 1 :]
            )

            shuffled_state_dict[new_layer_name] = delta[layer]

        return shuffled_state_dict

    def reverse(self, delta_superposition: OrderedDict, target_layers: list, seed: int):
        """Restores the original layer order within each group."""
        shuffle_mapping, layer_number_idx = self._get_shuffle_mapping(
            target_layers, seed
        )
        reverse_mapping = {}
        for base_name, layer_map in shuffle_mapping.items():
            reverse_mapping[base_name] = {v: k for k, v in layer_map.items()}

        reversed_state_dict = OrderedDict()
        for layer in delta_superposition:
            layer_parts = layer.split(".")
            if (
                layer_number_idx is None
                or layer_number_idx >= len(layer_parts)
                or not layer_parts[layer_number_idx].isdigit()
                or layer not in target_layers
            ):
                reversed_state_dict[layer] = delta_superposition[layer]  # Keep as is
                continue

            base_name = ".".join(
                layer_parts[:layer_number_idx] + layer_parts[layer_number_idx + 1 :]
            )
            layer_number = int(layer_parts[layer_number_idx])

            original_layer_number = reverse_mapping[base_name][layer_number]
            original_layer_name = ".".join(
                layer_parts[:layer_number_idx]
                + [str(original_layer_number)]
                + layer_parts[layer_number_idx + 1 :]
            )

            reversed_state_dict[original_layer_name] = delta_superposition[layer]

        return reversed_state_dict


class RandomColumnSignFlip(RandTransforms):
    """
    Randomly flips the sign of columns in target layers' weight matrices.
    """

    def transform(self, delta: OrderedDict, target_layers: list, seed: int):
        """Flips the signs of the columns based on the seed."""
        for layer_name in target_layers:
            np.random.seed(int(seed))
            shape = delta[layer_name].shape
            if len(shape) == 1:
                sign_mask = np.random.binomial(n=1, p=0.5, size=shape[-1]) * 2 - 1
            else:
                sign_mask = np.random.binomial(n=1, p=0.5, size=(1, shape[-1])) * 2 - 1
            sign_mask = torch.from_numpy(sign_mask.astype(np.float32)).to(delta[layer_name].device)
            delta[layer_name].mul_(sign_mask)
        return delta

    def reverse(self, delta_superposition: OrderedDict, target_layers: list, seed: int):
        """Reverses the sign flips (identical to transform in this case)."""
        return self.transform(delta_superposition, target_layers, seed)
