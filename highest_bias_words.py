from data_processing import *
from naive_bayes import articlesToCounts
import math

if __name__ == "__main__":
    num_words = int(input("Enter a number. How many of the top most left/right words would you like to see? "))
    articles = get_articles()
    counts = articlesToCounts(articles, articles.keys())

    sumCounts = {bias: sum(counts[bias].values()) for bias in counts}

    vocab = set()
    for bias in counts:
        for word in counts[bias]:
            vocab.add(word)

    scores = {}
    for word in vocab:
        if counts[0].get(word,0) > 50 and counts[2].get(word,0) > 50:
            scores[word] = math.log((counts[0].get(word,0)+1)/(sumCounts[0]+len(vocab)))-math.log((counts[2].get(word,0)+1)/(sumCounts[2]+len(vocab)))
    
    top_left = list(reversed(sorted(scores, key=scores.get)[-num_words:]))
    top_right = sorted(scores, key=scores.get)[:num_words]
    print("Top " + str(num_words) + " left leaning words")
    print(top_left)
    print("Top " + str(num_words) + " right leaning words")
    print(top_right)