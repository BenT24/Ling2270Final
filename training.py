import torch
import torch.nn as nn
import random
import copy


# train model for one epoch
def train_epoch(model, training_set, optimizer, batch_size=1):
    model.train()
    loss_function = nn.CrossEntropyLoss()
    total_loss = 0

    random.shuffle(training_set)  # to avoid having many consecutive examples of the same political class
    optimizer.zero_grad()

    for i, (inputs, label, weight) in enumerate(training_set):
        prediction = model(**inputs)

        loss = loss_function(prediction, label) * weight
        total_loss += loss.item()
        loss.backward()

        # update parameters after each batch, including the final partial batch
        if (i + 1) % batch_size == 0 or (i + 1) == len(training_set):
            optimizer.step()
            optimizer.zero_grad()

    return total_loss / len(training_set)


# calculate average loss and accuracy on a given dataset
def evaluate(model, dataset):
    model.eval()
    loss_function = nn.CrossEntropyLoss()
    total_loss = 0
    total_correct = 0

    for inputs, label, weight in dataset:
        prediction = model(**inputs)

        loss = loss_function(prediction, label)
        total_loss += loss.item()

        if torch.argmax(prediction).item() == label.item():
            total_correct += 1

    average_loss = total_loss / len(dataset)
    accuracy = total_correct / len(dataset)

    return average_loss, accuracy


# train and evaluate across multiple epochs
def train_model(model, training_set, validation_set, optimizer, epochs, batch_size=1, patience=5):
    best_loss = float("inf")
    epochs_without_improvement = 0  # track for the purpose of early stopping

    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, training_set, optimizer, batch_size)
        validation_loss, accuracy = evaluate(model, validation_set)
        print(f"Epoch {epoch} | Training loss {loss:.4f} | "
              f"Validation loss {validation_loss:.4f} | Accuracy {accuracy:.2%}")

        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())  # save a copy of the model state with lowest validation loss
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break

    model.load_state_dict(best_state)
    print(f"Best validation loss {best_loss:.4f}")
    return model
