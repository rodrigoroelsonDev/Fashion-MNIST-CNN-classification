import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

torch.manual_seed(43)
BATCH_SIZE = 64
EPOCHS = 3
LEARNING_RATE = 0.001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
transform = transforms.ToTensor()

train_dataset = datasets.FashionMNIST(
    root = "dados",
    train = True,
    download = True,
    transform = transform
)
test_dataset = datasets.FashionMNIST(
    root = "dados",
    train = False,
    download = True,
    transform = transform
)

train_loader = DataLoader(train_dataset,batch_size = BATCH_SIZE,shuffle = True)
test_loader = DataLoader(test_dataset, batch_size = BATCH_SIZE)

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size = 3, stride = stride, padding = 1, bias = False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size = 3, padding = 1, bias = False)
        self.bn2 = nn.BatchNorm2d (out_channels)
        self.relu = nn.ReLU(inplace = True)
        if in_channels == out_channels and stride == 1:
                self.shortcut = nn.Identity()
        else:
                self.shortcut = nn.Sequential(
                    nn.Conv2d(in_channels, out_channels,kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(out_channels)
                )

    def forward(self,x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        return self.relu(out)

class ResNetFashion(nn.Module):
    def __init__(self,num_classes = 10):
         super().__init__()

         self.stem = nn.Sequential(
              nn.Conv2d(1, 32, kernel_size = 3, padding = 1, bias = False),
              nn.BatchNorm2d(32),
              nn.ReLU(inplace = True)
         )

         self.block1 = ResidualBlock(32,32)
         self.block2 = ResidualBlock(32,64,stride = 2)
         self.block3 = ResidualBlock(64,64,stride = 2)
         self.pool = nn.AdaptiveAvgPool2d((1,1))
         self.classifier = nn.Linear(64, num_classes)

    def forward(self,x):
         x = self.stem(x)
         x = self.block1(x)
         x = self.block2(x)
         x = self.block3(x)
         x = self.pool(x)
         x = torch.flatten(x,1)
         return self.classifier(x)

model = ResNetFashion().to(device)
loss_function = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = LEARNING_RATE)

def train_one_epoch(model, loader, loss_fn, optimizer,device):
     model.train()
     total_loss = 0

     for X, y in loader:
         X, y = X.to(device), y.to(device)
         optimizer.zero_grad()
         logits = model(X)
         loss = loss_fn(logits, y)
         loss.backward()
         optimizer.step()
         total_loss += loss.item()

     return total_loss / len(loader)

@torch.no_grad()
def evaluate(model, loader,device):
    model.eval()
    correct = 0
    total = 0

    for X,y in loader:
        X, y = X.to(device), y.to(device)
        logits = model(X)
        predicted = logits.argmax(dim = 1)
        total += y.size(0)
        correct += (predicted == y).sum().item()

    return correct / total

for epoch in range(EPOCHS):
     average_loss = train_one_epoch(model,train_loader, loss_function, optimizer, device)
     print(f"Epoch {epoch + 1}: average loss = {average_loss:.2f}")   

accuracy = evaluate (model,test_loader,device=device)
print(f"{accuracy * 100:.2f}%")