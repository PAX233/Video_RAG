import torch
import config
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained(config.RERANKER_MODEL, padding_side = 'left')
model = AutoModelForCausalLM.from_pretrained(config.RERANKER_MODEL).eval()
max_length = 8192

token_false_id = tokenizer.convert_token_to_ids('no')
token_true_id = tokenizer.convert_token_to_ids('yes')

prefix_tokens = tokenizer.encode(
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n",
    add_special_tokens = False
)
suffix_tokens = tokenizer.encode(
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
    add_special_tokens = False
)

def format_instruction(query, doc):
    ins = f"<Quety>: {query}\n<Document>: {doc}"
    return ins

def process_inputs(pairs):
    inputs = tokenizer(
        pairs, padding = False, trunction = "longest_first",
        return_attention_mast = False, max_length = max_length - len(prefix_tokens) - len(suffix_tokens)
    )
    for i, ele in enumerate(inputs['input_ids']):
        inputs['input_ids'][i] = prefix_tokens + ele + suffix_tokens
    inputs = tokenizer.pad(
        inputs,
        padding = True,
        return_tensors = 'pt',
        max_length = max_length,
    )
    for key in inputs:
        inputs[key] = inputs[key].to(model.device)

    return inputs

@torch.no_grad()
def compute_logits(inputs, **kwargs):
    batch_scores = model(**inputs).logits[:,-1,:]
    true_vector = batch_scores[:,token_true_id]
    false_vector = batch_scores[:,token_false_id]

    batch_scores = torch.stack([false_vector, true_vector], dim=1)
    batch_scores = torch.nn.functional.log_softmax(batch_scores, dim=1)
    scores = batch_scores[:, 1].exp().tolist()
    return scores

def reranker(query, doc):
    queries = [query]
    docs = [doc]
    pairs = [format_instruction(q,c) for q,c in zip(queries, docs)]

    inputs = process_inputs(pairs)

    scores = compute_logits(inputs)
    return scores[0]


