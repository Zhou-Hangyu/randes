from datasets import load_dataset
from transformers import CLIPVisionModel, CLIPModel, GPT2Tokenizer, GPT2ForSequenceClassification

def load_hf_model(hf_path: str, cache_dir: str = '/scratch/hz477/hf_models', state_dict = None):
    model = None
    tokenizer = None
    mlp_layers = []
    attn_layers = []

    if hf_path in [
        'openai/clip-vit-base-patch32',
        'tanganke/clip-vit-base-patch32_sun397',
        'tanganke/clip-vit-base-patch32_gtsrb',
        'tanganke/clip-vit-base-patch32_stanford-cars',
        'tanganke/clip-vit-base-patch32_resisc45',
        'tanganke/clip-vit-base-patch32_eurosat',
        'tanganke/clip-vit-base-patch32_svhn',
        'tanganke/clip-vit-base-patch32_gtsrb',
        'tanganke/clip-vit-base-patch32_mnist',
        'tanganke/clip-vit-base-patch32_dtd'
    ]:
        if state_dict == None:
            if hf_path == 'openai/clip-vit-base-patch32':
                model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", cache_dir=cache_dir)
            else:
                vision_model = CLIPVisionModel.from_pretrained(hf_path, cache_dir=cache_dir)
                model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", cache_dir=cache_dir)
                model.vision_model.load_state_dict(vision_model.vision_model.state_dict())
        else:
            model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", cache_dir=cache_dir)
            model.load_state_dict(state_dict)
        for k in model.state_dict(): # TODO: handle bias
            if 'vision_model' in k and 'mlp' in k and 'bias' not in k and 'fc2' not in k: # TODO temporary fix
                mlp_layers.append(k)
            elif 'vision_model' in k and 'attn' in k and 'bias' not in k:
                attn_layers.append(k)
    elif hf_path in [
        'gpt2',
        'tanganke/gpt2_cola',
        'tanganke/gpt2_mnli',
        'tanganke/gpt2_mrpc',
        'tanganke/gpt2_qnli',
        'tanganke/gpt2_qqp',
        'tanganke/gpt2_rte',
        'tanganke/gpt2_sst2'
    ]:
        if state_dict == None:
            tokenizer = GPT2Tokenizer.from_pretrained(hf_path, cache_dir=cache_dir)
            model = GPT2ForSequenceClassification.from_pretrained(hf_path, cache_dir=cache_dir)
        else:
            tokenizer = GPT2Tokenizer.from_pretrained(hf_path, cache_dir=cache_dir)
            model = GPT2ForSequenceClassification.from_pretrained(hf_path, cache_dir=cache_dir)
            model.load_state_dict(state_dict)
        for k in model.state_dict(): # TODO: handle bias
            if 'mlp' in k and 'bias' not in k:
                mlp_layers.append(k)
            elif 'attn' in k and 'bias' not in k:
                attn_layers.append(k)
    else:
        raise ValueError(f"Unsupported model: {hf_path}")
    return {"model": model, "tokenizer": tokenizer, 'mlp_layers': mlp_layers, 'attn_layers': attn_layers}

def load_hf_dataset(hf_path, cache_dir: str = '/scratch/hz477/hf_datasets'):
    if hf_path in ['tanganke/sun397', 'tanganke/gtsrb', 'tanganke/stanford-cars', 'tanganke/resisc45', 'tanganke/eurosat', 'tanganke/svhn', 'tanganke/gtsrb', 'tanganke/mnist', 'tanganke/dtd']:
        dataset = load_dataset(hf_path, cache_dir=cache_dir)
    elif hf_path in ['cola', 'mnli', 'mrpc', 'qnli', 'qqp', 'rte', 'sst2']:
        dataset = load_dataset("glue", hf_path, cache_dir=cache_dir)
    else:
        raise ValueError(f"Unsupported dataset: {hf_path}")
    return dataset