from functools import cache
from transformers import AutoModelForCausalLM

@cache
def get_model():
    model = AutoModelForCausalLM.from_pretrained(
        'openai/gpt-oss-20b',
        dtype='auto',
        device_map='auto',
    )
    model = model.eval()
    return model