from transformers import T5Tokenizer, T5ForConditionalGeneration

tokenizer = T5Tokenizer.from_pretrained('t5-base')
model = T5ForConditionalGeneration.from_pretrained('t5-base')

text = "How the weather today?"
input_ids = tokenizer.encode(text, return_tensors="pt")

output_ids = model.generate(input_ids, max_length=1000000)

decoded_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)

print(input_ids)
print(decoded_text)
