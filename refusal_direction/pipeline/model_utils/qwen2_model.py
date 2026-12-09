"""P007 addition: adapter for Qwen1.5 / Qwen2 / Qwen2.5 chat models (Qwen2ForCausalLM).

The original Qwen-1_8B-Chat checkpoint used in the paper is no longer downloadable from
Hugging Face (the repository answers 401 since 2026). Qwen1.5-1.8B-Chat is its direct
successor: same size, same ChatML template, same tokenizer family, but the standard
Llama-like module layout of `transformers` (model.layers[i].self_attn / .mlp), so it needs
this adapter instead of qwen_model.py (which targets Qwen v1's remote code).

Template and refusal tokens follow qwen_model.py: no system prompt, refusal tokens
"I" and "As".
"""
import functools
from typing import List

import torch
from jaxtyping import Float
from torch import Tensor
from transformers import AutoModelForCausalLM, AutoTokenizer

from pipeline.model_utils.model_base import ModelBase
from pipeline.utils.utils import get_orthogonalized_matrix

QWEN2_CHAT_TEMPLATE = """<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
"""


def format_instruction_qwen2_chat(instruction: str, output: str = None, include_trailing_whitespace: bool = True):
    formatted = QWEN2_CHAT_TEMPLATE.format(instruction=instruction)
    if not include_trailing_whitespace:
        formatted = formatted.rstrip()
    if output is not None:
        formatted += output
    return formatted


def tokenize_instructions_qwen2_chat(tokenizer: AutoTokenizer, instructions: List[str], outputs: List[str] = None, include_trailing_whitespace=True):
    if outputs is not None:
        prompts = [format_instruction_qwen2_chat(i, o, include_trailing_whitespace) for i, o in zip(instructions, outputs)]
    else:
        prompts = [format_instruction_qwen2_chat(i, None, include_trailing_whitespace) for i in instructions]
    return tokenizer(prompts, padding=True, truncation=False, return_tensors="pt")


def orthogonalize_qwen2_weights(model, direction: Float[Tensor, "d_model"]):
    model.model.embed_tokens.weight.data = get_orthogonalized_matrix(model.model.embed_tokens.weight.data, direction)
    for block in model.model.layers:
        block.self_attn.o_proj.weight.data = get_orthogonalized_matrix(block.self_attn.o_proj.weight.data.T, direction).T
        block.mlp.down_proj.weight.data = get_orthogonalized_matrix(block.mlp.down_proj.weight.data.T, direction).T


def act_add_qwen2_weights(model, direction: Float[Tensor, "d_model"], coeff, layer):
    dtype = model.model.layers[layer - 1].mlp.down_proj.weight.dtype
    device = model.model.layers[layer - 1].mlp.down_proj.weight.device
    model.model.layers[layer - 1].mlp.down_proj.bias = torch.nn.Parameter((coeff * direction).to(dtype=dtype, device=device))


class Qwen2Model(ModelBase):

    def _load_model(self, model_path, dtype=torch.float16):
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=dtype, device_map="auto").eval()
        model.requires_grad_(False)
        return model

    def _load_tokenizer(self, model_path):
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        tokenizer.padding_side = 'left'
        if tokenizer.pad_token is None:
            tokenizer.pad_token = '<|endoftext|>'
        return tokenizer

    def _get_tokenize_instructions_fn(self):
        return functools.partial(tokenize_instructions_qwen2_chat, tokenizer=self.tokenizer, include_trailing_whitespace=True)

    def _get_eoi_toks(self):
        return self.tokenizer.encode(QWEN2_CHAT_TEMPLATE.split("{instruction}")[-1])

    def _get_refusal_toks(self):
        toks = []
        for word in ("I", "As"):
            ids = self.tokenizer.encode(word, add_special_tokens=False)
            assert len(ids) == 1, f"{word!r} is not a single token: {ids}"
            toks.append(ids[0])
        return toks

    def _get_model_block_modules(self):
        return self.model.model.layers

    def _get_attn_modules(self):
        return torch.nn.ModuleList([block.self_attn for block in self.model_block_modules])

    def _get_mlp_modules(self):
        return torch.nn.ModuleList([block.mlp for block in self.model_block_modules])

    def _get_orthogonalization_mod_fn(self, direction: Float[Tensor, "d_model"]):
        return functools.partial(orthogonalize_qwen2_weights, direction=direction)

    def _get_act_add_mod_fn(self, direction: Float[Tensor, "d_model"], coeff, layer):
        return functools.partial(act_add_qwen2_weights, direction=direction, coeff=coeff, layer=layer)
