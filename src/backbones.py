"""Load locally licensed upstream pipelines in separate Python processes."""
from pathlib import Path
import sys
from unittest.mock import patch


def imports(model, upstream):
    """Resolve the original pipeline modules without shadowing this package."""
    import setuptools  # Supplies distutils for the older diffusion stack.
    root = Path(upstream).resolve(strict=True)
    sys.path.insert(0,str(root))
    if model=="idm":
        import src
        src.__path__.append(str(root/"src"))
        import inference as api
        if Path(api.__file__).resolve() != root/"inference.py":
            raise ImportError("IDM-VTON inference.py was shadowed")
        return api
    if model=="cat":
        from model.pipeline import CatVTONPipeline
        import utils
        if Path(utils.__file__).resolve() != root/"utils.py":
            raise ImportError("CatVTON utils.py was shadowed")
        return CatVTONPipeline,utils
    raise ValueError(model)


def load(model, upstream, weights):
    import torch
    root = Path(weights).resolve(strict=True)
    api = imports(model,upstream)
    if not torch.cuda.is_available():
        raise RuntimeError("Generation requires a CUDA device")
    if model=="cat":
        from diffusers import AutoencoderKL
        from safetensors.torch import load_file
        pipeline,utils = api
        original = AutoencoderKL.from_pretrained

        def local(name,*args,**kwargs):
            if str(name)=="stabilityai/sd-vae-ft-mse":
                name = root/"vae"
            return original(name,*args,**kwargs)

        with patch.object(AutoencoderKL,"from_pretrained",side_effect=local):
            pipe = pipeline(str(root/"sd15"),str(root/"cat"),"mix",
                            weight_dtype=torch.bfloat16,skip_safety_check=True)
        saved = load_file(str(root/"cat/mix-48k-1024/attention/model.safetensors"))
        active = pipe.attn_modules.state_dict()
        for key,value in saved.items():
            if not torch.equal(active[key].cpu(),value.to(active[key].dtype)):
                raise ValueError("Attention weight mismatch: "+key)
        if {t.data_ptr() for t in active.values()} != {active[k].data_ptr() for k in saved}:
            raise ValueError("Incomplete attention weights")
        return pipe,utils

    folder = str(root/"idm")
    components = {}
    for name,cls in [("unet",api.UNet2DConditionModel),("unet_encoder",api.UNet2DConditionModel_ref),
                     ("vae",api.AutoencoderKL),("text_encoder",api.CLIPTextModel),
                     ("text_encoder_2",api.CLIPTextModelWithProjection),
                     ("image_encoder",api.CLIPVisionModelWithProjection)]:
        part,info = cls.from_pretrained(folder,subfolder=name,output_loading_info=True,
                                       torch_dtype=torch.float16,local_files_only=True)
        if info.get("missing_keys") or info.get("mismatched_keys"):
            raise ValueError("Incomplete component: "+name)
        components[name] = part.eval().requires_grad_(False)
    if components["unet"].conv_in.in_channels != 13:
        raise ValueError("Expected the 13-channel try-on U-Net")
    for name in ("tokenizer","tokenizer_2"):
        components[name] = api.AutoTokenizer.from_pretrained(folder,subfolder=name,use_fast=False)
    components["scheduler"] = api.DDPMScheduler.from_pretrained(folder,subfolder="scheduler")
    pipe = api.TryonPipeline.from_pretrained(folder,feature_extractor=api.CLIPImageProcessor(),
                    torch_dtype=torch.float16,local_files_only=True,**components).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    return pipe,None
