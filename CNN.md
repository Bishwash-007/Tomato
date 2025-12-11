


## Flow
Transform Load Train Evaluate

Image H X W X C

### Transform

```python
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])
```

### Train and Test Split

```python
train_data = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
test_data = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)

train_loader = torch.utils.data.DataLoader(train_data, batch_size=4, shuffle=True, num_workers=2)
test_loader = torch.utils.data.DataLoader(test_data, batch_size=4, shuffle=False, num_workers=2)
```


### Define The Model


```python
class NeuralNet(nn.Module):
    def __init__(self):
        super(NeuralNet, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 12, 5)  # Input: (3, 32, 32), Output: (12, 28, 28)
        self.pool = nn.MaxPool2d(2, 2)    # Output: (12, 14, 14)
        self.conv2 = nn.Conv2d(12, 24, 5) # Output: (24, 10, 10), after pooling: (24, 5, 5)
        
        # Calculate the input size for the first fully connected layer
        fc1_input_size = 24 * 5 * 5
        
        self.fc1 = nn.Linear(fc1_input_size, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)
        
    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # Output: (12, 14, 14)
        x = self.pool(F.relu(self.conv2(x)))  # Output: (24, 5, 5)
        x = torch.flatten(x, 1)               # Flatten to (batch_size, 24*5*5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
```






Training
Forward
Convolution Layer
Activation Function ReLu Regularization


Backward

Loss Function 
CrossEntropyLoss

Gradient Descent
Optimizer Optim.SGD Stocastic Gradient Descent


net = NeuralNet()
loss_fn = nn.CrossEntropyLoss()
optimizer = optim.SGD(net.parameters(), lr=0.001, momentum=0.9)




Training in Batch

```python
for epoch in range(4):
    print(f'Training Epoch {epoch+1}...')
    running_loss = 0.0
    for i, data in enumerate(train_loader, 0):
        inputs, labels = data
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        if i % 2000 == 1999:
            print(f'[{epoch+1}, {i+1}] loss: {running_loss/2000}')
            running_loss = 0.0
print('Finished Training')

```


### Evaluate The model 
```python
correct = 0
total = 0

net.eval()
with torch.no_grad():
    for data in test_loader:
        images, labels = data
        outputs = net(images)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
accuracy = 100 * correct / total
print(f'Accuracy: {accuracy}%')
```




