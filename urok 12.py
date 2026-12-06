"""from transformers import pipeline

gen_model = pipeline("text-generation", "gpt2")

user_input = input("Enter your prompt: ")

result = gen_model(user_input, max_new_tokens = 50)
print(result[0])"""

"""from transformers import CTRLTokenizer, CTRLModel
import torch

tokenizer = CTRLTokenizer.from_pretrained("ctrl")
model = CTRLModel.from_pretrained("ctrl")

# CTRL was trained with control codes as the first token
inputs = tokenizer("Opinion My dog is cute", return_tensors="pt")
assert inputs["input_ids"][0, 0].item() in tokenizer.control_codes.values()

outputs = model(**inputs)

last_hidden_states = outputs.last_hidden_state
list(last_hidden_states.shape)"""

from transformers import pipeline, set_seed
generator = pipeline('text-generation', model='distilgpt2')
set_seed(42)
print(generator("Hello, I’m a language model", max_length=20, num_return_sequences=2))