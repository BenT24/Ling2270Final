from data_processing import *
import torch
import torch.nn as nn

device = torch.device('cuda')

from transformers import BertTokenizer, BertModel

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

bert = BertModel.from_pretrained('bert-base-uncased')

#bert_gpu = BertModel.from_pretrained('bert-base-uncased').to(device=device)

text = "It was the best of times, it was the worst of times."
encoded_input = tokenizer(text, return_tensors='pt')

for i in range(100):

  output = bert(**encoded_input)