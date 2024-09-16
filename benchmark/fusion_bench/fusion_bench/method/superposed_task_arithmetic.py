import logging
from copy import deepcopy
from typing import List, Mapping, TypeVar, Union

import torch
from torch import Tensor, nn
import numpy as np

from fusion_bench.method.base_algorithm import ModelFusionAlgorithm
from fusion_bench.mixins.simple_profiler import SimpleProfilerMixin
from fusion_bench.modelpool import ModelPool, to_modelpool
from fusion_bench.utils.type import StateDictType
from fusion_bench.utils.state_dict_arithmetic import (
    state_dict_add,
    state_dict_mul,
    state_dict_sub,
)

Module = TypeVar("Module")

log = logging.getLogger(__name__)





class SuperposedTaskArithmeticAlgorithm(
    ModelFusionAlgorithm,
    SimpleProfilerMixin,
):    
    @torch.no_grad()
    def run(self, modelpool: ModelPool):
        modelpool = to_modelpool(modelpool)
        log.info("Compressing models using superposed task arithmetic.")
        task_vector = None
        with self.profile("load model"):
            pretrained_model = modelpool.load_model("_pretrained_")

        # Calculate the task vector superposition
        task_vectors = {}
        models = {}
        for model_name in modelpool.model_names:
            with self.profile("load model"):
                model = modelpool.load_model(model_name)
            task_vector = state_dict_sub(
                model.state_dict(keep_vars=True),
                pretrained_model.state_dict(keep_vars=True),
            )
            task_vectors[model_name] = task_vector
        
        with self.profile("superpose weights"):
            retrieved_task_vectors = self._compress_and_retrieve(task_vectors)
        with self.profile("retrieve models"):
            for model_name in modelpool.model_names:
                retrieved_task_vector = state_dict_mul(retrieved_task_vectors[model_name], self.config.scaling_factor)
                state_dict = state_dict_add(pretrained_model.state_dict(keep_vars=True), retrieved_task_vector)
                retrieved_model = deepcopy(pretrained_model)
                retrieved_model.load_state_dict(state_dict)
                models[model_name] = retrieved_model
        
        self.print_profile_summary()
        return models
    
    def _target_layer_flag(self, layer: str):
        target_layers = self.config.target_layer # e.g. ["mlp_w", "attn_w"]
        mlp_flag = 'mlp' in layer or 'Dense' in layer
        attn_flag = 'attn' in layer or 'Attention' in layer
        weight_flag = 'weight' in layer
        bias_flag = 'bias' in layer
        target_flags = []
        for target_layer in target_layers:
            if target_layer == "mlp_w":
                target_flags.append(mlp_flag and not bias_flag)
            elif target_layer == "attn_w":
                target_flags.append(attn_flag and not bias_flag)
            else:
                raise ValueError(f"Unsupported target layer: {target_layer}")
        target_flag = any(target_flags)
        return target_flag
    
    @staticmethod
    def svd_decomposition(A, r):
        U, S, V = torch.svd(A)
        return U[:, :r] @ torch.diag(S[:r]), V.t()[:r, :]

    def _compress_and_retrieve(self, state_dicts: dict):
        """Assume the state_dicts have the same layers."""
        layers = state_dicts[list(state_dicts.keys())[0]].keys()
        models = list(state_dicts.keys())
        compressed_layers = {}
        retrieval_context = {model: {} for model in models}
        retrieval_context_svd = {}
        retrieval_models = deepcopy(state_dicts)
        target_layer_flags = [self._target_layer_flag(layer) for layer in layers]

        # Shift the layers
        if self.config.shift_layers != 0:
            max_layer_number = max([int(part) for i, layer in enumerate(layers) if target_layer_flags[i] for part in layer.split('.') if part.isdigit()])
            temp_state_dicts = deepcopy(state_dicts)
            # Wrap around and shift each model by a different amount
            for model_idx, model in enumerate(models):
                for layer_idx, layer in enumerate(layers):
                    target_flag = target_layer_flags[layer_idx]
                    if not target_flag:
                        continue
                    # Extract the numeric part of the layer using split and isdigit
                    layer_parts = layer.split('.')
                    layer_number = next((int(part) for part in layer_parts if part.isdigit()), None)
                    if layer_number is None:
                        continue
                    new_layer_number = (layer_number + model_idx * self.config.shift_layers) % (max_layer_number + 1)
                    new_layer_parts = [str(new_layer_number) if part.isdigit() and int(part) == layer_number else part for part in layer_parts]
                    new_layer = '.'.join(new_layer_parts)
                    temp_state_dicts[model][new_layer] = state_dicts[model][layer]
            state_dicts = temp_state_dicts

        # compress
        for layer_idx, layer in enumerate(layers):
            shape = state_dicts[models[0]][layer].shape
            compressed_layer = None
            target_flag = target_layer_flags[layer_idx]
            log.info(f"{layer} | {shape} | {target_flag}")
            if target_flag == False:
                for model in models:
                    if compressed_layer is None:
                        compressed_layer = state_dicts[model][layer]
                    else:
                        compressed_layer += state_dicts[model][layer]
            elif target_flag == True:
                if self.config.mode == "random_binary_diagonal_matrix":
                    for model_idx, model in enumerate(models):

                        if self.config.different_across_layers:
                            seed = self.config.random_seed + model_idx + hash(layer) % 1e6
                        else:
                            seed = self.config.random_seed + model_idx
                        numpy_state = np.random.get_state()
                        np.random.seed(int(seed))
                        context = np.random.binomial(p=.5, n=1, size=(1, shape[-1])).astype(np.float32) * 2 - 1
                        context = torch.from_numpy(context)
                        np.random.set_state(numpy_state)
                        
                        retrieval_context[model][layer] = context
                        if compressed_layer is None:
                            compressed_layer = state_dicts[model][layer] * context
                        else:
                            compressed_layer += state_dicts[model][layer] * context
                elif self.config.mode == "columnwise_svd":
                    matrices = torch.stack([state_dicts[model][layer] for model in models])
                    matrices = torch.swapaxes(matrices, 0, 2)
                    As = []
                    Bs = []
                    for i in range(shape[-1]):
                        A, B = self.svd_decomposition(matrices[i], self.config.rank)
                        As.append(A)
                        Bs.append(B)
                    compressed_layer = torch.stack(As)
                    retrieval_context_svd[layer] = torch.stack(Bs)
                elif self.config.mode == "full_matrix_svd":
                    matrices = torch.cat([state_dicts[model][layer].flatten().unsqueeze(1) for model in models], dim=1)
                    A, B = self.svd_decomposition(matrices, self.config.rank)
                    compressed_layer = A
                    retrieval_context_svd[layer] = B
                
            compressed_layers[layer] = compressed_layer
            
        # retrieve
        for layer in layers:
            if self.config.mode == "random_binary_diagonal_matrix":
                for model in models:
                    if layer in retrieval_context[model]:
                        retrieval_models[model][layer] = compressed_layers[layer] * retrieval_context[model][layer]
                    else:
                        retrieval_models[model][layer] = compressed_layers[layer]
            elif self.config.mode == "columnwise_svd":
                if layer in retrieval_context_svd:
                    retrieved_layer = compressed_layers[layer] @ retrieval_context_svd[layer]
                    retrieved_layer = torch.swapaxes(retrieved_layer, 0, 2) # wxhxn to nxhxw
                    for i, model in enumerate(models):
                        retrieval_models[model][layer] = retrieved_layer[i]
                else:
                    for model in models:
                        retrieval_models[model][layer] = compressed_layers[layer]
            elif self.config.mode == "full_matrix_svd":
                if layer in retrieval_context_svd:
                    retrieved_layer = compressed_layers[layer] @ retrieval_context_svd[layer]
                    for i, model in enumerate(models):
                        retrieval_models[model][layer] = retrieved_layer[:, i].reshape(state_dicts[model][layer].shape)
                else:
                    for model in models:
                        retrieval_models[model][layer] = compressed_layers[layer]

        # shift the layers back
        if self.config.shift_layers != 0:
            temp_retrieval_models = deepcopy(retrieval_models)
            for model_idx, model in enumerate(models):
                for layer_idx, layer in enumerate(layers):
                    target_flag = target_layer_flags[layer_idx]
                    if not target_flag:
                        continue
                    # Extract the numeric part of the layer using split and isdigit
                    layer_parts = layer.split('.')
                    layer_number = next((int(part) for part in layer_parts if part.isdigit()), None)
                    if layer_number is None:
                        continue
                    new_layer_number = (layer_number - model_idx * self.config.shift_layers) % (max_layer_number + 1)
                    new_layer_parts = [str(new_layer_number) if part.isdigit() and int(part) == layer_number else part for part in layer_parts]
                    new_layer = '.'.join(new_layer_parts)
                    temp_retrieval_models[model][new_layer] = retrieval_models[model][layer]
            retrieval_models = temp_retrieval_models

        return retrieval_models
    


class SuperposedModelSoupAlgorithm(
    SuperposedTaskArithmeticAlgorithm
):
    @torch.no_grad()
    def run(self, modelpool: ModelPool):
        modelpool = to_modelpool(modelpool)
        log.info(
            f"Compressing models using superposed model soup."
            f"models: {modelpool.model_names}")
        task_vector = None
        # with self.profile("load model"):
        #     pretrained_model = modelpool.load_model("_pretrained_")

        # Calculate the model superposition
        models = {}

        for model_name in modelpool.model_names:
            with self.profile("load model"):
                model = modelpool.load_model(model_name)
            task_vector = state_dict_sub(
                model.state_dict(keep_vars=True),
                pretrained_model.state_dict(keep_vars=True),
            )
            task_vectors[model_name] = task_vector
        
        with self.profile("superpose weights"):
            retrieved_task_vectors = self._compress_and_retrieve(task_vectors)
        with self.profile("retrieve models"):
            for model_name in modelpool.model_names:
                retrieved_task_vector = state_dict_mul(retrieved_task_vectors[model_name], self.config.scaling_factor)
                state_dict = state_dict_add(pretrained_model.state_dict(keep_vars=True), retrieved_task_vector)
                retrieved_model = deepcopy(pretrained_model)
                retrieved_model.load_state_dict(state_dict)
                models[model_name] = retrieved_model
        
        self.print_profile_summary()
        return models
    




class SimpleAverageAlgorithm(
    ModelFusionAlgorithm,
    SimpleProfilerMixin,
):
    @torch.no_grad()
    def run(self, modelpool: ModelPool):
        """
        Fuse the models in the given model pool using simple averaging.

        This method iterates over the names of the models in the model pool, loads each model, and appends it to a list.
        It then returns the simple average of the models in the list.

        Args:
            modelpool: The pool of models to fuse.

        Returns:
            The fused model obtained by simple averaging.
        """
        modelpool = to_modelpool(modelpool)
        log.info(
            f"Fusing models using simple average on {len(modelpool.model_names)} models."
            f"models: {modelpool.model_names}"
        )
        sd: Optional[StateDictType] = None
        forward_model = None

        for model_name in modelpool.model_names:
            with self.profile("load model"):
                model = modelpool.load_model(model_name)
            with self.profile("merge weights"):
                if sd is None:
                    sd = model.state_dict(keep_vars=True)
                    forward_model = model
                else:
                    sd = state_dict_add(sd, model.state_dict(keep_vars=True))
        with self.profile("merge weights"):
            sd = state_dict_mul(sd, 1 / len(modelpool.model_names))

        self.print_profile_summary()
        forward_model.load_state_dict(sd)
        return forward_model