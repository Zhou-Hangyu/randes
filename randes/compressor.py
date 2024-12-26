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
from copy import deepcopy
from .utils import state_dict_sub, state_dict_sum, state_dict_mul
from .transforms import LayerShuffle, RandomColumnSignFlip


class Compressor:
    def __init__(self, base: OrderedDict, models: dict[str, OrderedDict], config: dict):
        self.base = base
        self.deltas = {
            model: state_dict_sub(models[model], self.base) for model in models
        }  # temporary, will be removed after compression
        self.delta_superposition = None
        self.config = config
        self.target_layers = self._get_target_layers()
        self.model_seeds = {
            model: self.config.seed + i for i, model in enumerate(models)
        }

    def _get_target_layers(self) -> list:
        """Returns the target layers to apply the transforms to."""
        target_layers = []
        for layer in self.base:
            mlp_flag = "mlp" in layer or "Dense" in layer
            attn_flag = "attn" in layer or "Attention" in layer
            for target_layer_type in self.config.target_layer_types:
                if target_layer_type == "mlp" and mlp_flag:
                    target_layers.append(layer)
                elif target_layer_type == "attn" and attn_flag:
                    target_layers.append(layer)
                elif target_layer_type == "all":
                    target_layers.append(layer)
        if self.config.skip_rate > 1:
            target_layers = [
                layer
                for i, layer in enumerate(target_layers)
                if (i + 1) % self.config.skip_rate != 0
            ]
        return target_layers

    def compress(self):
        transformed_deltas = []
        for i, delta in enumerate(self.deltas):
            for transform in self.config.transforms:
                if transform == "layer_shuffle":
                    delta = LayerShuffle().transform(
                        delta, self.target_layers, self.model_seeds[delta]
                    )
                elif transform == "random_column_sign_flip":
                    delta = RandomColumnSignFlip().transform(
                        delta, self.target_layers, self.model_seeds[delta]
                    )
                else:
                    raise ValueError(f"Unknown transform: {transform}")
            transformed_deltas.append(delta)
        self.delta_superposition = state_dict_sum(transformed_deltas)
        del self.deltas

    def retrieve(self, model_name: str, coef: float) -> OrderedDict:
        delta = deepcopy(self.delta_superposition)
        for transform in reversed(self.config.transforms):
            if transform == "layer_shuffle":
                delta = LayerShuffle().reverse(
                    delta, self.target_layers, self.model_seeds[model_name]
                )
            elif transform == "random_column_sign_flip":
                delta = RandomColumnSignFlip().reverse(
                    delta, self.target_layers, self.model_seeds[model_name]
                )
            else:
                raise ValueError(f"Unknown transform: {transform}")
        return state_dict_sum([self.base, state_dict_mul(delta, coef)])
