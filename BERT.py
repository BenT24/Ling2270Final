from data_processing import *
import torch
import torch.nn as nn

device = torch.device('cuda')

from transformers import BertTokenizer, BertModel

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

bert = BertModel.from_pretrained('bert-base-uncased')

bert_gpu = BertModel.from_pretrained('bert-base-uncased').to(device=device)