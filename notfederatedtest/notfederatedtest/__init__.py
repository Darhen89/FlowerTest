import torch
import torch.nn as nn
import torch.nn.functional as F
from flwr_datasets.partitioner import IidPartitioner
from flwr_datasets import FederatedDataset
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, ToTensor
import torchvision
from torchvision import transforms

class Net(nn.Module):
    """Model (simple CNN adapted from 'PyTorch: A 60 Minute Blitz')"""

    def __init__(self):
        super(Net, self).__init__()
        """self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)"""
        self.conv1 = nn.Conv2d(3, 32 * 2, 3, padding=1)
        self.conv2 = nn.Conv2d(32 * 2, 64 * 2, 3, padding=1)
        self.conv3 = nn.Conv2d(64 * 2, 64 * 2, 3, padding=1)
        self.conv4 = nn.Conv2d(64 * 2, 128 * 2, 3, padding=1)
        self.conv5 = nn.Conv2d(128 * 2, 128 * 2, 3, padding=1)
        self.conv6 = nn.Conv2d(128 * 2, 128 * 2, 3, padding=1)
        self.conv7 = nn.Conv2d(128 * 2, 256 * 2, 3, padding=1)
        self.conv8 = nn.Conv2d(256 * 2, 256 * 2, 3, padding=1)
        self.conv9 = nn.Conv2d(256 * 2, 256 * 2, 3, padding=1)

        self.bn1 = nn.BatchNorm2d(32 * 2)
        self.bn2 = nn.BatchNorm2d(128 * 2)
        self.bn3 = nn.BatchNorm2d(256 * 2)

        self.pool = nn.MaxPool2d(2, 2)
        self.dropout = nn.Dropout2d(0.2)

        self.fc1 = nn.Linear(4096 * 2, 4096 * 2)
        self.fc2 = nn.Linear(4096 * 2, 2048 * 2)
        self.fc3 = nn.Linear(2048 * 2, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        """x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)"""

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.conv2(x))
        x = self.pool(F.relu(self.conv3(x)))

        x = F.relu(self.bn2(self.conv4(x)))
        x = F.relu(self.conv5(x))
        x = self.pool(F.relu(self.conv6(x)))
        x = self.dropout(x)

        x = F.relu(self.bn3(self.conv7(x)))
        x = F.relu(self.conv8(x))
        x = self.pool(F.relu(self.conv9(x)))
        x = self.dropout(x)

        x = x.view(-1, 4096 * 2)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

pytorch_transforms = Compose([ToTensor(), Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])

def apply_transforms(batch):
    """Apply transforms to the partition from FederatedDataset."""
    batch["img"] = [pytorch_transforms(img) for img in batch["img"]]
    return batch

partitioner = IidPartitioner(num_partitions=1)
fds = FederatedDataset(
            dataset="uoft-cs/cifar10",
            partitioners={"train": partitioner},
        )

partition = fds.load_partition(0)
partition_train_test = partition.train_test_split(test_size=0.2, seed=42)
# Construct dataloaders
partition_train_test = partition_train_test.with_transform(apply_transforms)

trainloader = DataLoader(partition_train_test['train'], batch_size=64, shuffle=True, num_workers=2)
testloader = DataLoader(partition_train_test['test'], batch_size=32)

net = Net()
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
epochs = 100
lr = 0.001

net.to(device)  # move model to GPU if available
criterion = torch.nn.CrossEntropyLoss().to(device)
optimizer = torch.optim.Adam(net.parameters(), lr=lr)
net.train()
running_loss = 0.0
for _ in range(epochs):
    for batch in trainloader:
        images = batch["img"].to(device)
        labels = batch["label"].to(device)
        optimizer.zero_grad()
        loss = criterion(net(images), labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
avg_trainloss = running_loss / len(trainloader)
print("train loss: ", avg_trainloss)

net.to(device)
criterion = torch.nn.CrossEntropyLoss()
correct, loss = 0, 0.0
with torch.no_grad():
    for batch in testloader:
        images = batch["img"].to(device)
        labels = batch["label"].to(device)
        outputs = net(images)
        loss += criterion(outputs, labels).item()
        correct += (torch.max(outputs.data, 1)[1] == labels).sum().item()
accuracy = correct / len(testloader.dataset)
loss = loss / len(testloader)
print("test loss: ", loss)
print("test acc: ", accuracy)
