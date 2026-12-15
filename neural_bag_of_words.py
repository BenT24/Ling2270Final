import torch
import torch.nn as nn
import argparse
import random
import fasttext
from data_processing import *
from training import train_model, evaluate
from utils import calculate_article_weights
from ablations import apply_ablations, ABLATION_METHODS


# create a dataset (list of tuples) of articles represented by their average fastText
# embeddings, political bias labels, and weights
def create_dataset_fasttext(articles, article_IDs, section, ft, weights=None):
    dataset = []

    for article_ID in article_IDs:
        article = articles[article_ID]
        words = cleanString(article[section]).split()
        summed_vectors = torch.zeros(ft.get_dimension())

        for word in words:
            summed_vectors += torch.from_numpy(ft.get_word_vector(word))
        if len(words) > 0:
            summed_vectors /= len(words)

        tensor_label = torch.tensor(article["bias"], dtype=torch.long)

        if weights is not None:
            weight = weights[article_ID]
        else:
            weight = 1.0  # for the validation and test sets

        tensor_weight = torch.tensor(weight, dtype=torch.float32)

        dataset.append(({"vectors": summed_vectors}, tensor_label, tensor_weight))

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
    parser.add_argument("--fasttext", default="data/cc.en.300.bin")
    parser.add_argument("--section", default="content_original")
    parser.add_argument("--split", choices=["random", "media"], default="media")
    parser.add_argument("--weighting", choices=["none", "outlet", "sqrt_outlet"],
                        default="sqrt_outlet")
    parser.add_argument("--ablations", nargs="*", default=[], choices=ABLATION_METHODS)
    parser.add_argument("--words", nargs="*", default=[])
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

    articles = apply_ablations(get_articles(), args.section, args.ablations, args.words)
    get_split = get_media_split if args.split == "media" else get_random_split
    training_IDs, validation_IDs, testing_IDs = get_split()
    weights = calculate_article_weights(articles, training_IDs, method=args.weighting)

    print("Loading FastText model...")
    ft = fasttext.load_model(args.fasttext)
    embedding_dim = ft.get_dimension()

    print("Creating training and validation datasets...")
    training_set = create_dataset_fasttext(articles, training_IDs, args.section, ft, weights)
    validation_set = create_dataset_fasttext(articles, validation_IDs, args.section, ft)

    model = NBOW(embedding_dim, args.hidden_size, args.dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    model = train_model(model, training_set, validation_set, optimizer, args.n_epochs,
                        batch_size=args.batch_size, patience=args.patience)

    if args.eval_on_test:
        testing_set = create_dataset_fasttext(articles, testing_IDs, args.section, ft)
        loss, accuracy = evaluate(model, testing_set)
        print(f"Test loss {loss:.4f} | Test accuracy {accuracy:.2%}")

