from collections import OrderedDict, defaultdict
import numpy as np
import torch
from hf_model_and_data import load_hf_model, load_hf_dataset


def recursive_defaultdict():
    """Create a recursive defaultdict of arbitrary depth."""
    return defaultdict(recursive_defaultdict)


class Compressor:
    """Takes in a set of models, compress them into a set of superblocks with corresponding compression and retrieval config files."""

    def __init__(self, config):
        self.config = config
        # self.models = {model.hf_path: load_hf_model(model.hf_path) for model in self.config.model}
        self.models = {}
        self.pretrained = None
        for model in self.config.model:
            if getattr(model, 'pretrained', False):
                self.pretrained = load_hf_model(model.hf_path)
            else:
                self.models[model.hf_path] = load_hf_model(model.hf_path)
        # if self.config.compression.absorber == "average":
        #     self.models['absorber'] = self.compute_average_model()

        self.skeletons = self.get_skeletons()
        self.matrix_pointer = None  # Point to the current matrix being compressed
        # self.retrieval_config = {model.hf_path: {} for model in self.config.model}
        # # self.target_layers = self.get_target_layers() # TODO
        # self.cache = {model.hf_path: {} for model in self.config.model}
        # self.atomic_blocks = {model.hf_path: {} for model in self.config.model}
        # self.super_blocks = {}

        self.retrieval_config = recursive_defaultdict()
        self.cache = recursive_defaultdict()
        self.atomic_blocks = recursive_defaultdict()
        self.super_blocks = {}

    # def construct_absorber(self):
    #     """Construct the absorber model."""
    #     absorber_type = self.config.compression.absorber
    #     if absorber_type == 'None':
    #         return
    #     elif absorber_type == 'average':
    #         self.models['absorber'] = self.compute_average_model()
    #     elif absorber_type ==
    #
    # def compute_average_model(self):
    #     """Compute the average of all models in self.models and return the averaged model."""
    #     averaged_model = {}
    #     num_models = len(self.models)
    #
    #     first_model_params = list(self.models.values())[0]['model'].state_dict()
    #     for param_name in first_model_params:
    #         averaged_model[param_name] = first_model_params[param_name].clone()
    #     for model in self.models.values():
    #         model_params = model['model'].state_dict()
    #         for param_name in model_params:
    #             averaged_model[param_name] += model_params[param_name]
    #     for param_name in averaged_model:
    #         averaged_model[param_name] /= num_models
    #     averaged_model_instance = load_hf_model(self.config.model[0].hf_path)
    #     averaged_model_instance['model'].load_state_dict(averaged_model)
    #
    #     return averaged_model_instance

    def get_skeletons(self):
        skeletons = {}
        for hf_path, model in self.models.items():
            skeleton = OrderedDict()
            for k in model['model'].state_dict():
                skeleton[k] = model['model'].state_dict()[k].shape
            skeletons[hf_path] = skeleton
        return skeletons

    def get_target_layers(self, hf_path):
        target_layers = []
        for target_layer in self.config.compression.target_layer:
            if target_layer.type == 'mlp':
                mlp_layers = self.models[hf_path]['mlp_layers']
                if target_layer.layer_idx == 'all':
                    target_layers += mlp_layers
                else:
                    target_mlp_layers = []
                    for layer_idx in target_layer.layer_idx:  # TODO: improve efficiency
                        for mlp_layer in mlp_layers:
                            if str(layer_idx) in mlp_layer:
                                target_mlp_layers.append(mlp_layer)
                    target_layers += target_mlp_layers
                    # raise ValueError(f"Unsupported layer index: {target_layer.layer_idx}") # TODO
            elif target_layer.type == 'attn':
                attn_layers = self.models[hf_path]['attn_layers']
                if target_layer.layer_idx == 'all':
                    target_layers += attn_layers
                else:
                    raise ValueError(f"Unsupported layer index: {target_layer.layer_idx}")  # TODO
            else:
                raise ValueError(f"Unsupported layer type: {target_layer.type}")
        return target_layers

    def get_context(self, dim):
        """Get the context and its inverse for a block."""
        context_type = self.config.compression.context
        if context_type == 'binary_diagonal_matrix':
            context = np.random.binomial(p=.5, n=1, size=(dim, 1)).astype(np.float32)
            context = torch.from_numpy(context * 2 - 1)
            reverse_context = context
        elif context_type == 'identity_matrix':
            context = torch.ones((dim, 1))
            reverse_context = context
        elif context_type == 'manual_absorption':
            if self.matrix_pointer == 'absorber':
                context = torch.ones((dim, 1)) * (- len(self.models) + 3)
                reverse_context = 1 / context
            else:
                context = torch.ones((dim, 1))
                reverse_context = context
        else:
            raise ValueError(f"Unsupported context type: {context_type}")
        return context, reverse_context

    def get_atomic_blocks(self, weight_matrix):
        """Get the atomic blocks of a weight matrix along with their inverse contexts."""
        blocks = {}
        atomic_blocks = {}
        h, w = weight_matrix.shape
        if self.config.compression.block_size == "full":
            blocks[(0, 0, h, w)] = weight_matrix
        else:
            raise ValueError(f"Unsupported block size: {self.config.compression.block_size}")
        for block_name in blocks:
            context, reverse_context = self.get_context(blocks[block_name].shape[0])  # TODO: try different shape
            if context.shape[1] == 1:  # TODO: find more elegant solution
                atomic_block = blocks[block_name] * context
            else:
                atomic_block = blocks[block_name] @ context
            atomic_blocks[block_name] = (atomic_block, reverse_context)
        return atomic_blocks

    def get_superposition_plan(self):
        """Get the superposition plan for the atomic blocks."""
        # TODO: this is just a placeholder for model merging. Please generalize this to general superposition plan.
        # TODO: also add constraint from max_block_num.
        superposition_plan = []
        if True:
            layer_list = self.atomic_blocks[list(self.models.keys())[0]].keys()
            for layer in layer_list:
                superblock_plan = [(hf_path, layer, block_name) for hf_path in self.models for block_name in
                                   self.atomic_blocks[hf_path][layer]]
                superposition_plan.append(superblock_plan)
        else:
            raise ValueError(f"Unsupported layer order: {self.config.compression.target_layer.layer_order}")
        return superposition_plan

    def compress(self):
        """Use the compression config file to compress the models."""

        for hf_path, model in self.models.items():
            self.matrix_pointer = hf_path
            target_layers = self.get_target_layers(hf_path)
            for layer_name in model['model'].state_dict():
                if layer_name not in target_layers:
                    self.cache[hf_path][layer_name] = model['model'].state_dict()[layer_name]
                    self.retrieval_config[hf_path][layer_name] = 'cache'
                else:
                    if self.config.compression.strategy == 'model_soup':
                        weight_matrix = model['model'].state_dict()[layer_name]
                    elif self.config.compression.strategy == 'task_arithmetic':
                        weight_matrix = model['model'].state_dict()[layer_name] - self.pretrained['model'].state_dict()[
                            layer_name]
                    self.atomic_blocks[hf_path][layer_name] = self.get_atomic_blocks(weight_matrix)
        superposition_plan = self.get_superposition_plan()
        for i, superblock_plan in enumerate(superposition_plan):
            candidate_atomic_blocks = []
            for atomic_block_path in superblock_plan:
                model_name, layer_name, block_name = atomic_block_path
                atomic_block, reverse_context = self.atomic_blocks[model_name][layer_name][block_name]
                candidate_atomic_blocks.append(atomic_block)
                self.retrieval_config[model_name][layer_name][block_name] = (f"superblock{i}", reverse_context)
            superblock = sum(candidate_atomic_blocks)
            self.super_blocks[f"superblock{i}"] = superblock

    def retrieve(self, hf_path):
        """Retrieve the compressed model from the superblocks and cache."""
        model_skeleton = self.skeletons[hf_path]
        state_dict = OrderedDict()
        for k in model_skeleton:
            if self.retrieval_config[hf_path][k] == 'cache':
                state_dict[k] = self.cache[hf_path][k]
            else:
                for _, v in self.retrieval_config[hf_path][k].items():  # TODO: enable block reconstruct.
                    superblock_name, reverse_context = v
                    if reverse_context.shape[1] == 1:  # TODO: find more elegant solution
                        retrieved_layer = self.super_blocks[superblock_name] * reverse_context
                    else:
                        retrieved_layer = self.super_blocks[superblock_name] @ reverse_context
                    if self.config.compression.strategy == 'model_soup':
                        state_dict[k] = retrieved_layer
                    elif self.config.compression.strategy == 'task_arithmetic':
                        state_dict[k] = self.pretrained['model'].state_dict()[
                                            k] + self.config.compression.ta_coefficient * retrieved_layer
        model = load_hf_model(hf_path, state_dict=state_dict)  # TODO fix tokenizer
        return model