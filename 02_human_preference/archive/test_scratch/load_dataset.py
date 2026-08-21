from datasets import load_dataset

# dataset = load_dataset("openai/webgpt_comparisons")
# `question`: The text of the question, together with the name of the dataset from which it was taken and a unique ID.
# `quotes_0`: The extracts that the model found while browsing for `answer_0`, together with the title of the page on which the extract was found, constructed from the HTML title and domain name of the page.
# `answer_0`: The final answer that the model composed using `quotes_0`.
# `tokens_0`: The prefix that would have been given to the model in the final step of the episode to create `answer_0`, and the completion given by the model or human. The prefix is made up of the question and the quotes, with some truncation, and the completion is simply the answer. Both are tokenized using the GPT-2 tokenizer. The concatenation of the prefix and completion is the input used for reward modeling.
# `score_0`: The strength of the preference for `answer_0` over `answer_1` as a number from −1 to 1. It sums to 0 with `score_1`, and an answer is preferred if and only if its score is positive. For reward modeling, we treat scores of 0 as soft 50% labels, and all other scores as hard labels (using only their sign).
# `quotes_1`: The counterpart to `quotes_0`.
# `answer_1`: The counterpart to `answer_0`.
# `tokens_1`: The counterpart to `tokens_0`.
# `score_1`: The counterpart to `score_0`.
dataset1 = load_dataset("openai/webgpt_comparisons")

print(dataset1['train']['question'][80]['full_text'])
print('分割')
# print(dataset1['train']['quotes_0'][0])
print(dataset1['train']['answer_0'][80])
print('分割')
print(dataset1['train']['answer_1'][80])
print('分割')
print(dataset1['train']['score_0'][80])
print('分割')
print(dataset1['train']['score_1'][80])


# print(dir(dataset1))


# class WebGPT:
#     name = "openai/webgpt_comparisons"

#     def __init__(self, split: str = "train"):
#         super().__init__()
#         self.split = split
#         dataset = load_dataset(self.name, split=self.split)
#         self.dataset_dict = defaultdict(dict)
#         for item in dataset:
#             post_id = item["question"]["id"]
#             if post_id not in self.dataset_dict.keys():
#                 self.dataset_dict[post_id] = {
#                     "full_text": item["question"]["full_text"],
#                     "answers": [],
#                 }
#                 if item["score_0"] > 0:
#                     answers = [item["answer_0"], item["answer_1"]]
#                 elif item["score_0"] < 0:
#                     answers = [item["answer_1"], item["answer_0"]]
#                 else:
#                     answers = []
#                 answers = [re.sub(r"\[\d+\]", "", answer) for answer in answers]
#                 answers = [
#                     ".".join([sent.strip() for sent in answer.split(".")])
#                     for answer in answers
#                 ]
#                 if answers:
#                     self.dataset_dict[post_id]["answers"].extend(answers)
#                 else:
#                     _ = self.dataset_dict.pop(post_id)

#         self.post_ids = list(self.dataset_dict.keys())

#     def __len__(self):
#         return len(self.post_ids)

#     def __getitem__(self, idx):
#         question, answers = self.dataset_dict[self.post_ids[idx]].values()
        # return question, answers