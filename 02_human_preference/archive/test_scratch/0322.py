# from sentence_transformers import SentenceTransformer
# model = SentenceTransformer("all-MiniLM-L6-v2")

# # Our sentences to encode
# sentences = [
#     "This framework generates embeddings for each input sentence",
#     "Sentences are passed as a list of string.",
#     "The quick brown fox jumps over the lazy dog."
# ]

# # Sentences are encoded by calling model.encode()
# embeddings = model.encode(sentences)

# # Print the embeddings
# for sentence, embedding in zip(sentences, embeddings):
#     print("Sentence:", sentence)
#     print("Embedding:", embedding)
#     print("")
# from transformers import pipeline

# classifier = pipeline("sentiment-analysis")
# classifier("I've been waiting for a HuggingFace course my whole life.")
# print(classifier("I've been waiting for a HuggingFace course my whole life."))
# print(classifier("It's a bad day."))

# generator = pipeline("text-generation")
# print(generator("In this course, we will teach you how to"))

# Tokenizer

# from transformers import AutoTokenizer

# checkpoint = "distilbert-base-uncased-finetuned-sst-2-english"
# tokenizer = AutoTokenizer.from_pretrained(checkpoint)

# sequence = "I've been waiting for a HuggingFace course my whole life."

# model_inputs = tokenizer(sequence)
# print(model_inputs)

# from transformers import BertTokenizer, BertForSequenceClassification
# import torch

# tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
# model = BertForSequenceClassification.from_pretrained('bert-base-uncased')

# text = "Here is some text to encode"
# inputs = tokenizer(text, padding=True, truncation=True, return_tensors="pt")
# outputs = model(**inputs)
# predictions = torch.softmax(outputs.logits, dim=-1)
# print(predictions)

from transformers import EncoderDecoderModel, BertTokenizer

# 初始化分词器和模型
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
model = EncoderDecoderModel.from_encoder_decoder_pretrained(
    "bert-base-uncased", "bert-base-uncased"
)

# 如果模型是基于BERT的，通常CLS token用作句子的开始
model.config.decoder_start_token_id = tokenizer.cls_token_id  # 已设置

# 或者尝试设置为bos_token_id，如果模型期望的是BOS token
model.config.bos_token_id = tokenizer.bos_token_id

# 确保pad_token_id也已经设置，这对于处理不同长度的序列很重要
model.config.pad_token_id = tokenizer.pad_token_id



# 示例文本
input_text = "This is a really long text"
target_text = input_text

# 編碼輸入和目標文本
input_ids = tokenizer(input_text, return_tensors="pt").input_ids
labels = tokenizer(target_text, return_tensors="pt").input_ids

# 训练模型（这里只是示例，实际上需要更复杂的训练流程）
outputs = model(input_ids=input_ids, labels=labels)
loss, logits = outputs.loss, outputs.logits

# 生成文本
generated = model.generate(input_ids)

# 将生成的文本解码
decoded_output = tokenizer.decode(generated[0], skip_special_tokens=True)
print(decoded_output)

