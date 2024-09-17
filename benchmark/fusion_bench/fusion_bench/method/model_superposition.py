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
    state_dict_avg,
)
from fusion_bench.utils.parameters import count_parameters

Module = TypeVar("Module")

log = logging.getLogger(__name__)


def cosine_similarity_matrix(matrix1, matrix2):
    if matrix1.shape != matrix2.shape:
        raise ValueError("Matrices must have the same shape")
    vec1 = matrix1.flatten()
    vec2 = matrix2.flatten()
    dot_product = torch.sum(vec1 * vec2)
    norm1 = torch.sqrt(torch.sum(vec1 ** 2))
    norm2 = torch.sqrt(torch.sum(vec2 ** 2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot_product / (norm1 * norm2)

def matrix_difference_norm(A, B, norm_type='frobenius'):
    """
    Compute the norm of the difference between two matrices.

    Parameters:
    A (numpy.ndarray): First input matrix
    B (numpy.ndarray): Second input matrix
    norm_type (str): Type of norm to compute. Options are:
                     'frobenius' (default), '1', '2', 'inf', 'nuclear'

    Returns:
    float: The computed norm of (A - B)

    Raises:
    ValueError: If matrices are not the same shape or if an invalid norm type is specified
    """
    if A.shape != B.shape:
        raise ValueError("Matrices must have the same shape")

    difference = A - B

    if norm_type == 'frobenius':
        return np.linalg.norm(difference, 'fro')
    elif norm_type in ['1', '2', 'inf']:
        return np.linalg.norm(difference, ord=norm_type)
    elif norm_type == 'nuclear':
        return np.linalg.norm(difference, 'nuc')
    else:
        raise ValueError("Invalid norm type. Choose 'frobenius', '1', '2', 'inf', or 'nuclear'")
    
def mat_diff(A, B):
    cosine_sim = cosine_similarity_matrix(A, B)
    frobenius_norm = matrix_difference_norm(A, B)
    print(f"Cosine similarity: {cosine_sim}")
    print(f"Frobenius norm: {frobenius_norm}")

def cosine_similarity_model(model1, model2):
    dot_product = 0
    norm1 = 0
    norm2 = 0
    
    for key in model1.state_dict():
        if key in model2.state_dict():
            dot_product += torch.sum(model1.state_dict()[key] * model2.state_dict()[key])
            norm1 += torch.sum(model1.state_dict()[key] ** 2)
            norm2 += torch.sum(model2.state_dict()[key] ** 2)
    
    if norm1 == 0 or norm2 == 0:
        return 0  # Avoid division by zero
    
    return dot_product / (torch.sqrt(norm1) * torch.sqrt(norm2))


def sample_haar_orthogonal_matrix(n, device=None, seed=None):
    """
    Samples a random orthogonal matrix from the Haar distribution
    over the orthogonal group O(n) using QR decomposition.

    Parameters:
    - n: dimensionality of the orthogonal matrix (n x n)
    - device: PyTorch device (CPU or CUDA) to perform computations on (optional)
    - seed: Optional seed for controlling randomness locally within the function (optional)

    Returns:
    - A random orthogonal matrix of size (n x n) sampled from the Haar distribution
    """    
    if seed is not None:
        rng_state = torch.get_rng_state()
        torch.manual_seed(seed)
    if device is None:
        device = torch.device("cpu")
    random_matrix = torch.randn((n, n), device=device)
    q, r = torch.linalg.qr(random_matrix)
    d = torch.diag(r)
    ph = torch.sign(d)
    q = q * ph
    if seed is not None:
        torch.set_rng_state(rng_state)
    return q.cpu()

class SuperposedAlgorithmBase(
    ModelFusionAlgorithm,
    SimpleProfilerMixin,
):
    def _load_state_dicts(self, modelpool: ModelPool):
        state_dicts = {}
        for model_name in modelpool.model_names:
            with self.profile("load model"):
                model = modelpool.load_model(model_name)
            state_dicts[model_name] = model.state_dict(keep_vars=True)
        return state_dicts

    def _compute_absorber(self, state_dicts: dict, pretrained_model=None):
        if self.config.absorber == 'average':
            return state_dict_avg(list(state_dicts.values()))
        elif self.config.absorber == 'pretrained':
            return pretrained_model.state_dict(keep_vars=True)
        elif self.config.absorber == 'None':
            return None
        else:
            raise ValueError(f"Unsupported absorber type: {self.config.absorber}")

    @staticmethod
    def svd_decomposition(A, r):
        if torch.cuda.is_available():
            A = A.cuda()
        U, S, V = torch.svd(A)
        return (U[:, :r] @ torch.diag(S[:r])).cpu(), V.t()[:r, :].cpu()
    
    @staticmethod
    def _get_rank(A, rank):
        if isinstance(rank, int):
            return rank
        elif isinstance(rank, float):
            return int(rank * min(A.shape))

    def _target_layer_flag(self, layer: str):
        target_layers = self.config.target_layer # e.g. ["mlp_w", "attn_w"]
        # TODO: figure out what wo is in flan-t5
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

    def _compress_and_retrieve(self, state_dicts: dict):
        # Assume the state_dicts have the same layers.
        layers = state_dicts[list(state_dicts.keys())[0]].keys()
        models = list(state_dicts.keys())
        compressed_layers = {}
        retrieval_context = {model: {} for model in models}
        retrieval_context_svd = {}
        retrieval_models = deepcopy(state_dicts)
        target_layer_flags = [self._target_layer_flag(layer) for layer in layers]

        metadata = {}

        if 'absorber' in models:
            models.remove('absorber')
            absorber = state_dicts['absorber']
        else:
            absorber = None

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
            if not target_flag:
                if absorber is not None:
                    compressed_layer = absorber[layer]
                else:
                    for model in models:
                        if compressed_layer is None:
                            compressed_layer = state_dicts[model][layer]
                        else:
                            compressed_layer += state_dicts[model][layer]
            else:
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
                elif self.config.mode == "random_rotation_matrix":
                    for model_idx, model in enumerate(models):
                        if self.config.different_across_layers:
                            seed = self.config.random_seed + model_idx + hash(layer) % 1e6
                        else:
                            seed = self.config.random_seed + model_idx
                        context = sample_haar_orthogonal_matrix(shape[-1], device='cuda:0', seed=seed)
                        retrieval_context[model][layer] = context.t()
                        if compressed_layer is None:
                            compressed_layer = state_dicts[model][layer] @ context
                        else:
                            compressed_layer += state_dicts[model][layer] @ context
                elif self.config.mode == "columnwise_svd":
                    matrices = torch.stack([state_dicts[model][layer] for model in models])
                    matrices = torch.swapaxes(matrices, 0, 2)
                    As = []
                    Bs = []
                    rank = self._get_rank(matrices[0], self.config.rank)
                    for i in range(shape[-1]):
                        A, B = self.svd_decomposition(matrices[i], rank)
                        As.append(A)
                        Bs.append(B)
                    compressed_layer = torch.stack(As)
                    retrieval_context_svd[layer] = torch.stack(Bs)
                elif self.config.mode == "full_matrix_svd":
                    operation, stack = self.config.joint_matrix_mode.split('_')
                    if operation == "flatten":
                        matrices = [state_dicts[model][layer].flatten() for model in models]
                    elif operation == "nop":
                        matrices = [state_dicts[model][layer] for model in models]
                    else:
                        raise ValueError(f"Unsupported operation: {operation}")
                    if stack == "hstack":
                        joint_matrix = torch.hstack(matrices)
                    elif stack == "vstack":
                        joint_matrix = torch.vstack(matrices)
                    else:
                        raise ValueError(f"Unsupported stack: {stack}")
                    rank = self._get_rank(joint_matrix, self.config.rank)
                    A, B = self.svd_decomposition(joint_matrix, rank)
                    compressed_layer = A
                    retrieval_context_svd[layer] = B
                elif self.config.mode == "manual_absorption": # very similar to task arithmetic
                    # compressed_layer = absorber[layer]
                    # context = torch.ones((1, shape[-1])) * (2 - len(models))
                    context = torch.ones((1, shape[-1])) * (-1.4)
                    compressed_layer = absorber[layer] * context
                    for model_idx, model in enumerate(models):
                        context = torch.ones((1, shape[-1]))
                        retrieval_context[model][layer] = context
                        # compressed_layer += state_dicts[model][layer] * context
                        compressed_layer += state_dicts[model][layer] * (0.3*context)
                    # analysis
                    # mat_diff(compressed_layer, absorber[layer])
                    # mat_diff(compressed_layer, state_dicts[models[0]][layer])
                elif self.config.mode == "optimal_absorption":
                    def _construct_block_matrix_torch(matrices):
                        n = len(matrices)
                        shape = matrices[0].shape
                        block_matrix = torch.zeros((n * shape[0], n * shape[1]), device=matrices[0].device)
                        for i in range(n):
                            for j in range(n):
                                if i != j:
                                    block_matrix[i*shape[0]:(i+1)*shape[0], j*shape[1]:(j+1)*shape[1]] = matrices[j]
                        return block_matrix
                    def _solve_equation_torch(matrices, m0):
                        n = len(matrices)
                        shape = matrices[0].shape
                        block_matrix = _construct_block_matrix_torch(matrices)
                        rhs = -m0.repeat(n, 1)
                        solution = torch.linalg.lstsq(block_matrix, rhs).solution
                        solutions = [solution[i*shape[-1]:(i+1)*shape[-1]] for i in range(n)]
                        return solutions
                    A = torch.eye(shape[-1], device='cuda')
                    matrices = [state_dicts[model][layer].to('cuda') for model in models]
                    m0 = absorber[layer].to('cuda') @ A
                    solutions = _solve_equation_torch(matrices, m0)
                    compressed_layer = sum([matrices[i] @ solutions[i] for i in range(len(models))]) + m0
                    mat_diff(compressed_layer.cpu(), state_dicts[models[0]][layer].cpu())
                    for i, model in enumerate(models):
                        retrieval_context[model][layer] = torch.linalg.inv(solutions[i])
                else:
                    raise ValueError(f"Unsupported mode: {self.config.mode}")
            
            compressed_layers[layer] = compressed_layer

        # retrieve: for purpose of benchmarking, retrieve all models at once. In practice, retrieval should be done per model.
        nonzero_param_count = 0
        for layer_idx, layer in enumerate(layers):
            shape = state_dicts[models[0]][layer].shape
            target_flag = target_layer_flags[layer_idx]
            nonzero_param_count += torch.count_nonzero(compressed_layers[layer])
            if not target_flag:
                for model in models:
                    retrieval_models[model][layer] = compressed_layers[layer]
            else:
                if self.config.mode in ["random_binary_diagonal_matrix", "random_rotation_matrix", "manual_absorption", "optimal_absorption"]:
                    for model in models:
                        nonzero_param_count += torch.count_nonzero(retrieval_context[model][layer])
                        if retrieval_context[model][layer].shape[0] == 1:
                            retrieval_models[model][layer] = compressed_layers[layer] * retrieval_context[model][layer]
                        else:
                            retrieval_models[model][layer] = compressed_layers[layer] @ retrieval_context[model][layer]
                        # # analysis
                        # print(layer, model)
                        # # mat_diff(retrieval_models[model][layer].cpu(), state_dicts[model][layer])
                        # print(torch.norm(retrieval_models[model][layer].cpu() - state_dicts[model][layer].cpu()))
                elif self.config.mode == "columnwise_svd":
                    nonzero_param_count += torch.count_nonzero(retrieval_context_svd[layer])
                    retrieved_layer = compressed_layers[layer] @ retrieval_context_svd[layer]
                    retrieved_layer = torch.swapaxes(retrieved_layer, 0, 2) # wxhxn to nxhxw
                    for model_idx, model in enumerate(models):
                        retrieval_models[model][layer] = retrieved_layer[model_idx]
                        # analysis
                        print(layer, model)
                        # mat_diff(retrieval_models[model][layer].cpu(), state_dicts[model][layer])
                        print(torch.norm(retrieval_models[model][layer].cpu() - state_dicts[model][layer].cpu()))
                elif self.config.mode == "full_matrix_svd":
                    nonzero_param_count += torch.count_nonzero(retrieval_context_svd[layer])
                    retrieved_layer = compressed_layers[layer] @ retrieval_context_svd[layer]
                    operation, stack = self.config.joint_matrix_mode.split('_')
                    if stack == "hstack":
                        retrieved_layer = torch.split(retrieved_layer, shape[-1], dim=1)
                    elif stack == "vstack":
                        retrieved_layer = torch.split(retrieved_layer, shape[-2], dim=0)
                    else:
                        raise ValueError(f"Unsupported stack: {stack}")
                    if operation == "flatten":
                        retrieved_layer = [retrieved_layer[i].reshape(shape) for i in range(len(models))]
                    elif operation == "nop":
                        retrieved_layer = [retrieved_layer[i] for i in range(len(models))]
                    else:
                        raise ValueError(f"Unsupported operation: {operation}")
                    for model_idx, model in enumerate(models):
                        retrieval_models[model][layer] = retrieved_layer[model_idx]
                else:
                    raise ValueError(f"Unsupported mode: {self.config.mode}")
            
        # shift the layers back
        if self.config.shift_layers != 0:
            temp_retrieval_models = deepcopy(retrieval_models)
            for model_idx, model in enumerate(models):
                for layer_idx, layer in enumerate(layers):
                    target_flag = target_layer_flags[layer_idx]
                    if not target_flag:
                        continue
                    layer_parts = layer.split('.')
                    layer_number = next((int(part) for part in layer_parts if part.isdigit()), None)
                    if layer_number is None:
                        continue
                    new_layer_number = (layer_number - model_idx * self.config.shift_layers) % (max_layer_number + 1)
                    new_layer_parts = [str(new_layer_number) if part.isdigit() and int(part) == layer_number else part for part in layer_parts]
                    new_layer = '.'.join(new_layer_parts)
                    temp_retrieval_models[model][new_layer] = retrieval_models[model][layer]
            retrieval_models = temp_retrieval_models


        # metadata
        metadata['nonzero_param_count'] = nonzero_param_count


        return retrieval_models, metadata


class SuperposedTaskArithmeticAlgorithm(
    SuperposedAlgorithmBase,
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

        with self.profile("compress and retrieve"):
            retrieved_task_vectors, metadata = self._compress_and_retrieve(task_vectors)
        with self.profile("retrieve models"):
            for model_name in modelpool.model_names:
                retrieved_task_vector = state_dict_mul(retrieved_task_vectors[model_name], self.config.scaling_factor)
                state_dict = state_dict_add(pretrained_model.state_dict(keep_vars=True), retrieved_task_vector)
                retrieved_model = deepcopy(pretrained_model)
                retrieved_model.load_state_dict(state_dict)
                models[model_name] = retrieved_model

                # analysis of the task vectors
                # layers = task_vectors[list(task_vectors.keys())[0]].keys()
                # target_layer_flags = [self._target_layer_flag(layer) for layer in layers]
                # for layer_idx, layer in enumerate(layers):
                #     target_flag = target_layer_flags[layer_idx]
                #     if not target_flag:
                #         continue
                #     print(layer, model_name)
                #     mat_diff(retrieved_task_vectors[model_name][layer].cpu(), task_vectors[model_name][layer].cpu())

                # analysis of the full model
                # model = modelpool.load_model(model_name)
                # layers = task_vectors[list(task_vectors.keys())[0]].keys()
                # target_layer_flags = [self._target_layer_flag(layer) for layer in layers]
                # for layer_idx, layer in enumerate(layers):
                #     target_flag = target_layer_flags[layer_idx]
                #     if not target_flag:
                #         continue
                #     print(layer, model_name)
                #     mat_diff(retrieved_model.state_dict(keep_vars=True)[layer].cpu(), model.state_dict(keep_vars=True)[layer].cpu())
                
                model = modelpool.load_model(model_name)
                print(f"Cosine similarity: {cosine_similarity_model(retrieved_model, model)}")
        with self.profile("metadata"):
            metadata['trainable_param_count_pretrained_model'], metadata['active_param_count_pretrained_model'] = count_parameters(pretrained_model)
            metadata['trainable_param_count_retrieved_model'], metadata['active_param_count_retrieved_model'] = count_parameters(models[modelpool.model_names[0]])
        self.print_profile_summary()
        return models


class SuperposedModelSoupAlgorithm(
    SuperposedAlgorithmBase,
):
    @torch.no_grad()
    def run(self, modelpool: ModelPool):
        modelpool = to_modelpool(modelpool)
        log.info(
            f"Compressing models using superposed model soup.\n"
            f"Models: {modelpool.model_names}")
        models = {}

        state_dicts = self._load_state_dicts(modelpool)
        with self.profile("load model"):
            pretrained_model = modelpool.load_model("_pretrained_")
        absorber_state_dict = self._compute_absorber(state_dicts, pretrained_model)
        if absorber_state_dict is not None:
            state_dicts['absorber'] = absorber_state_dict

        with self.profile("compress and retrieve"):
            retrieved_state_dicts, metadata = self._compress_and_retrieve(state_dicts)
        with self.profile("retrieve models"):
            for model_idx, model_name in enumerate(modelpool.model_names):
                retrieved_state_dict = retrieved_state_dicts[model_name]
                retrieved_model = modelpool.load_model(model_name)  # TODO: avoid repeated loading
                retrieved_model.load_state_dict(retrieved_state_dict)
                models[model_name] = retrieved_model          
        with self.profile("metadata"):
            metadata['trainable_param_count_pretrained_model'], metadata['active_param_count_pretrained_model'] = count_parameters(pretrained_model)
            metadata['trainable_param_count_retrieved_model'], metadata['active_param_count_retrieved_model'] = count_parameters(models[modelpool.model_names[0]])
        self.print_profile_summary()
        return models