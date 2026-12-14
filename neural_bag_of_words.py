import torch
import torch.nn as nn
import argparse
import random
from data_processing import *
from training import train_model, evaluate
from utils import *


# create a dataset (list of tuples) of articles represented by their GloVe embeddings,
# political bias labels, and weights
def create_dataset_glove(articles, article_IDs, section, word2vector, weights=None):
    dataset = []
    zero_vector = torch.zeros_like(next(iter(word2vector.values())))

    for article_ID in article_IDs:
        article = articles[article_ID]
        words = cleanString(article[section] or "").split()

        vectors = []
        for word in words:
            if word in word2vector:
                vectors.append(word2vector[word])

        if len(vectors) > 0:
            tensor_features = torch.stack(vectors).mean(dim=0)
        else:
            tensor_features = zero_vector

        tensor_label = torch.tensor(article["bias"], dtype=torch.long)

        if weights is not None:
            weight = weights[article_ID]
        else:
            weight = 1.0  # for the validation and test sets

        tensor_weight = torch.tensor(weight, dtype=torch.float32)

        dataset.append(({"vectors": tensor_features}, tensor_label, tensor_weight))

    return dataset


class NBOW(nn.Module):
    def __init__(self, embedding_dim, hidden_dim=10, dropout_p=0.0):
        super().__init__()

        self.layer1 = nn.Linear(embedding_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout_p)
        self.layer2 = nn.Linear(hidden_dim, 3)  # 3 for left, center, right

    def forward(self, vectors):
        hidden = self.relu(self.layer1(vectors))
        hidden = self.dropout(hidden)
        return self.layer2(hidden)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--glove", default="data/glove.2024.wikigiga.50d.txt")
    parser.add_argument("--section", default="content_original")
    parser.add_argument("--split", choices=["random", "media"], default="media")
    parser.add_argument("--weighting", choices=["none", "outlet", "sqrt_outlet"],
                        default="sqrt_outlet")
    parser.add_argument("--hidden_size", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--n_epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--eval_on_test", action="store_true")
    args = parser.parse_args()

    random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)

    articles = get_articles()
    get_split = get_media_split if args.split == "media" else get_random_split
    training_IDs, validation_IDs, testing_IDs = get_split()
    weights = calculate_article_weights(articles, training_IDs, method=args.weighting)

    word2vector = load_glove(args.glove)
    embedding_dim = len(next(iter(word2vector.values())))
    training_set = create_dataset_glove(articles, training_IDs, args.section, word2vector, weights)
    validation_set = create_dataset_glove(articles, validation_IDs, args.section, word2vector)

    model = NBOW(embedding_dim, args.hidden_size, args.dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    model = train_model(model, training_set, validation_set, optimizer, args.n_epochs,
                        batch_size=args.batch_size, patience=args.patience)

    if args.eval_on_test:
        testing_set = create_dataset_glove(articles, testing_IDs, args.section, word2vector)
        loss, accuracy = evaluate(model, testing_set)
        print(f"Test loss {loss:.4f} | Test accuracy {accuracy:.2%}")

