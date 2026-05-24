
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np
import random

torch.manual_seed(42)
np.random.seed(42)
random.seed(42)


def generate_synthetic_game_data(num_players=10):
    """
    Generates synthetic player features and interactions for a single game.
    """

    player_features = np.random.rand(num_players, 3)
    
    edge_index = []
    for i in range(num_players):
        for j in range(num_players):
            if i != j and random.random() > 0.7:
                edge_index.append([i, j])
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    
    x = torch.tensor(player_features, dtype=torch.float) 
    y = torch.tensor([random.randint(0, 1)], dtype=torch.long)
    data = Data(x=x, edge_index=edge_index, y=y)
    return data


def generate_dataset(num_games=100):
    dataset = []
    for _ in range(num_games):
        data = generate_synthetic_game_data()
        dataset.append(data)
    return dataset


class GCN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(GCN, self).__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, output_dim)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return x


def train_model(dataset, epochs=20):
    model = GCN(input_dim=3, hidden_dim=16, output_dim=2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    train_dataset = dataset[:80]
    test_dataset = dataset[80:]

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for data in train_dataset:
            optimizer.zero_grad()
            out = model(data.x, data.edge_index)
            out = out.mean(dim=0, keepdim=True)
            loss = loss_fn(out, data.y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_dataset):.4f}")
    
    return model, test_dataset


def evaluate_model(model, test_dataset):
    model.eval()
    y_true = []
    y_pred = []
    with torch.no_grad():
        for data in test_dataset:
            out = model(data.x, data.edge_index)
            out = out.mean(dim=0, keepdim=True)
            pred = out.argmax(dim=1)
            y_true.append(data.y.item())
            y_pred.append(pred.item())
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    print("\nModel Evaluation Metrics:")
    print(f"Accuracy : {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall   : {recall:.4f}")
    print(f"F1 Score : {f1:.4f}")


if __name__ == "__main__":
    dataset = generate_dataset(num_games=100)
    model, test_dataset = train_model(dataset, epochs=20)
    evaluate_model(model, test_dataset)
