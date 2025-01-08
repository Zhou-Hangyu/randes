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
import gc
import torch
from .utils import state_dict_sub, state_dict_sum, state_dict_mul, state_dict_to_device, get_model, get_tokenizer
from .transforms import LayerShuffle, RandomColumnSignFlip


class Compressor:
    def __init__(self, base_model: torch.nn.Module, config: dict):
        """
        Args:
            base_model: The base model to compress (a torch.nn.Module)
            config: The configuration for the compressor
        """
        self.config = config
        self.device = config.device
        self.base = base_model.to(self.device)
        self.delta_superposition = None
        self.target_layers = self._get_target_layers()
        self.model_seeds = {}
        self.model_id = 0 # used to generate unique seeds for each model
        self.current_model = { # used to restore the delta superposition after retrieval
            "model_name": None,
            "coef": None
        }

    def _get_target_layers(self) -> list:
        """Returns the target layers to apply the transforms to."""
        target_layers = []
        for layer in self.base.state_dict():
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
    
    def _apply_transforms(self, delta: OrderedDict, model_name: str, reverse: bool = False) -> OrderedDict:
        """Helper method to apply or reverse transforms on a delta.
        
        Args:
            delta: The delta state dict to transform
            model_name: Name of the model for seed lookup
            reverse: If True, applies transforms in reverse order
        """
        transforms = reversed(self.config.transforms) if reverse else self.config.transforms
        
        for transform in transforms:
            transform_class = {
                "layer_shuffle": LayerShuffle(),
                "random_column_sign_flip": RandomColumnSignFlip()
            }.get(transform)
            
            if transform_class is None:
                raise ValueError(f"Unknown transform: {transform}")
                
            method = transform_class.reverse if reverse else transform_class.transform
            delta = method(delta, self.target_layers, self.model_seeds[model_name])

        return delta
    
    def compress(self, model_name: str, state_dict: OrderedDict):
        delta = state_dict_sub(state_dict_to_device(state_dict, self.device), self.base.state_dict())
        self.model_seeds[model_name] = self.config.seed + self.model_id
        self.model_id += 1

        delta = self._apply_transforms(delta, model_name)
        if self.delta_superposition is None:
            self.delta_superposition = delta
        else:
            self.delta_superposition = state_dict_sum([self.delta_superposition, delta], inplace=True)
        del delta
        gc.collect()
        torch.cuda.empty_cache()

    def retrieve(self, model_name: str, coef: float) -> OrderedDict:
        if model_name not in self.model_seeds:
            raise ValueError(f"Model '{model_name}' not found. The model must be compressed first.")
        if self.current_model['model_name'] is not None:
            # restore the base model
            self.base.state_dict() = state_dict_sub(
                self.base.state_dict(),
                state_dict_mul(
                    self.delta_superposition,
                    self.current_model['coef'],
                    inplace=True),
                inplace=True
            )
            # restore the delta superposition
            self.delta_superposition = self._apply_transforms(
                self.delta_superposition,
                self.current_model['model_name'],
            )
        
        self.current_model = {
            "model_name": model_name,
            "coef": coef
        }

        self.delta_superposition = self._apply_transforms(self.delta_superposition, model_name, reverse=True)
        return state_dict_sum([self.base.state_dict(), state_dict_mul(self.delta_superposition, coef, inplace=True)], inplace=True)
        # # delta = deepcopy(self.delta_superposition)
        # delta = self.delta_superposition
        # delta = self._apply_transforms(delta, model_name, reverse=True)
        # return state_dict_sum([self.base, state_dict_mul(delta, coef, inplace=True)], inplace=True)
    
    def remove(self, model_name: str, state_dict: OrderedDict):
        """Removes the model from the delta superposition."""
        if model_name not in self.model_seeds:
            raise ValueError(f"Model '{model_name}' not found. Cannot remove a model that wasn't compressed.")
        
        delta = state_dict_sub(state_dict, self.base)
        delta = self._apply_transforms(delta, model_name)
        self.delta_superposition = state_dict_sub(self.delta_superposition, delta)
        del self.model_seeds[model_name]