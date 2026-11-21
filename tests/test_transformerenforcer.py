import pytest
import torch
from lmformatenforcer import RegexParser
from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn, generate_enforced
from lmformatenforcer.tokenenforcer import TokenEnforcerTokenizerData
from transformers import GPT2Config, GPT2LMHeadModel, LogitsProcessor, pipeline

def _build_pipeline():
    return pipeline('text-generation', model='hf-internal-testing/tiny-random-GPTNeoModel')

def _build_parser():
    return RegexParser('abc123')


@pytest.mark.parametrize('do_sample', [False, True])
def test_generate_enforced_diagnostics(do_sample):
    vocab = ['a', 'b', '<eos>']
    tokenizer = TokenEnforcerTokenizerData(
        [(0, 'a', True), (1, 'b', True)], lambda ids: ''.join(vocab[i] for i in ids),
        eos_token_id=2, use_bitmask=False, vocab_size=len(vocab),
    )
    model = GPT2LMHeadModel(GPT2Config(
        vocab_size=len(vocab), n_positions=8, n_embd=8, n_layer=1, n_head=1,
        bos_token_id=2, eos_token_id=2, pad_token_id=2,
    )).eval()

    class PreferB(LogitsProcessor):
        def __call__(self, input_ids, scores):
            scores[:, 1] = scores.max(dim=-1).values + 1
            return scores

    prefer_b = PreferB()
    processors = [prefer_b]
    output = generate_enforced(
        model, tokenizer, RegexParser('a'), input_ids=torch.tensor([[1]]),
        max_new_tokens=1, do_sample=do_sample, logits_processor=processors,
        return_dict_in_generate=True, output_scores=True,
    )

    assert output.sequences.tolist() == [[1, 0]]
    assert output.enforced_scores['leading_token'] == ['b']
    assert output.enforced_scores['generated_token'] == ['a']
    assert processors == [prefer_b]

def test_transfomers_pipelines_forward_params_integration():
    hf_pipeline = _build_pipeline()
    parser = _build_parser()
    prefix_function = build_transformers_prefix_allowed_tokens_fn(hf_pipeline.tokenizer, parser)
    hf_pipeline._forward_params['prefix_allowed_tokens_fn'] = prefix_function
    prompt = 'Generate a string'
    output_dict = hf_pipeline('Generate a string')
    output_text = output_dict[0]['generated_text'][len(prompt):]
    assert output_text == 'abc123'


def test_transfomers_pipelines_call_kwargs_integration():
    hf_pipeline = _build_pipeline()
    parser = _build_parser()
    prefix_function = build_transformers_prefix_allowed_tokens_fn(hf_pipeline.tokenizer, parser)
    prompt = 'Generate a string'
    output_dict = hf_pipeline('Generate a string', prefix_allowed_tokens_fn=prefix_function)
    output_text = output_dict[0]['generated_text'][len(prompt):]
    assert output_text == 'abc123'


def test_transfomers_generate_enforced_integration():
    hf_pipeline = _build_pipeline()
    parser = _build_parser()
    prompts = ['Generate a string', 'Generate a strang']
    inputs = hf_pipeline.tokenizer(prompts, return_tensors='pt')
    outputs = generate_enforced(hf_pipeline.model, hf_pipeline.tokenizer, parser, **inputs)
    for idx in range(len(prompts)):
        output_text = hf_pipeline.tokenizer.decode(outputs[idx], skip_special_tokens=True)[len(prompts[idx]):]
        assert output_text == 'abc123'


def test_transfomers_generate_function_integration():
    hf_pipeline = _build_pipeline()
    parser = _build_parser()
    prompts = ['Generate a string', 'Generate a strang']
    inputs = hf_pipeline.tokenizer(prompts, return_tensors='pt')
    prefix_function = build_transformers_prefix_allowed_tokens_fn(hf_pipeline.tokenizer, parser)
    outputs = hf_pipeline.model.generate(**inputs, prefix_allowed_tokens_fn=prefix_function)
    for idx in range(len(prompts)):
        output_text = hf_pipeline.tokenizer.decode(outputs[idx], skip_special_tokens=True)[len(prompts[idx]):]
        assert output_text == 'abc123'
