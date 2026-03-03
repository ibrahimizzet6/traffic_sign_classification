import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import numpy as np



train_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

test_transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])


dataset = datasets.ImageFolder(root=r'C:\Users\BB\python_icin\CV\Projeler\project-2-traffic-sign-classification\Train',transform=train_transform)
train_loader = DataLoader(dataset, batch_size=16, shuffle=True)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


class TrafficSignClassifier(nn.Module):
    def __init__(self, num_classes):
        super(TrafficSignClassifier, self).__init__()

        self.convlayers = nn.Sequential(
             nn.Conv2d(3, 32, 3, 1, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, 3, 1, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(64, 128, 3, 1, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(128, 256, 3, 1, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )

        self.fclayers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.convlayers(x)
        x = self.fclayers(x)
        return x


def train(model, device, train_loader, optimizer, criterion, epochs):

    for epoch in range(epochs):
        model.train()

        total_correct = 0
        total_loss = 0.0
        total_samples = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            predictions = model(inputs)
            loss = criterion(predictions, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            predicted_labels = torch.argmax(predictions, dim=1)
            total_correct += (predicted_labels == labels).sum().item()
            total_samples += labels.size(0)

        avg_loss = total_loss / total_samples
        train_acc = 100 * total_correct / total_samples

        print(f"Epoch [{epoch+1}/{epochs}] ",", Loss: {avg_loss:.4f} ",",Train Acc: {train_acc:.2f}% ")


def evaluate(model, image_path, transform, class_names):
    model.eval()

    image = datasets.folder.default_loader(image_path)
    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(image)
        predicted_label = torch.argmax(output, dim=1).item()

    return class_names[predicted_label]



if __name__ == "__main__":

    num_classes = len(dataset.classes)
    model = TrafficSignClassifier(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    epochs = 15

    train(model, device, train_loader, optimizer, criterion, epochs)

    sample_path = r"C:\Users\BB\python_icin\CV\Projeler\project-2-traffic-sign-classification\Train\0\00000_00005_00025.png"

    predicted_class = evaluate(model,sample_path,test_transform,dataset.classes)

    print(f"Predicted class: {predicted_class}")
