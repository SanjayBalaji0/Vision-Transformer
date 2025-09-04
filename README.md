# Vision Transformer for Intel Image Classification

## Abstract

This project implements a Vision Transformer (ViT) model for classifying natural scene images from the Intel Image Classification dataset. The dataset contains 6 categories: buildings, forest, glacier, mountain, sea, and street. Our compact ViT model uses 256 embedding dimensions, 8 attention heads, and 4 transformer layers. The model processes 224×224 images divided into 16×16 patches and achieves competitive classification performance through self-attention mechanisms, demonstrating the effectiveness of transformer architectures in computer vision tasks.

## Objective

- Implement Vision Transformer architecture for image classification
- Apply ViT to Intel Image Classification dataset (6 natural scene categories)
- Evaluate transformer-based approach vs traditional CNN methods
- Demonstrate practical deep learning implementation on real-world dataset

## Introduction

Vision Transformers represent a paradigm shift from CNN-based approaches to attention-based image processing. Originally designed for NLP, transformers treat images as sequences of patches, using self-attention to capture global dependencies. The Intel dataset presents challenges with intra-class variation and inter-class similarity across natural scenes. This project explores ViT's capability to handle these challenges through attention mechanisms rather than convolutional feature extraction.

## Methodology

**Architecture:**
- **Input**: 224×224 images divided into 196 patches (16×16 each)
- **Embedding**: 256-dimensional patch embeddings with learnable positional encoding
- **Transformer**: 4 encoder layers with 8 multi-head attention heads
- **Output**: Classification head with layer normalization

**Training Setup:**
- **Dataset**: 14,034 training images, 3,000 test images
- **Preprocessing**: ImageNet normalization and basic augmentation
- **Optimization**: Adam optimizer (lr=0.001) with StepLR scheduling
- **Configuration**: 32 batch size, 10 epochs, GPU acceleration

**Implementation**: PyTorch framework with Google Colab deployment and Google Drive dataset integration.

## Code

```py
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score
import numpy as np
from tqdm import tqdm
```

```py
BATCH_SIZE, IMG_SIZE, PATCH_SIZE, NUM_CLASSES = 32, 224, 16, 6
EMBED_DIM, NUM_HEADS, NUM_LAYERS, EPOCHS = 256, 8, 4, 2
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

```py
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
```

```py
class VisionTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_size = PATCH_SIZE
        self.num_patches = (IMG_SIZE // PATCH_SIZE) ** 2
        self.patch_embed = nn.Conv2d(3, EMBED_DIM, PATCH_SIZE, PATCH_SIZE)
        self.cls_token = nn.Parameter(torch.randn(1, 1, EMBED_DIM))
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches + 1, EMBED_DIM))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=EMBED_DIM, nhead=NUM_HEADS, dim_feedforward=EMBED_DIM*4,
            dropout=0.1, activation='gelu', batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, NUM_LAYERS)
        self.classifier = nn.Sequential(
            nn.LayerNorm(EMBED_DIM),
            nn.Linear(EMBED_DIM, NUM_CLASSES)
        )
    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)  
        x = x.flatten(2).transpose(1, 2)     
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        x = x + self.pos_embed
        x = self.transformer(x)
        return self.classifier(x[:, 0])
```

```py
DATA_DIR = "/content/drive/MyDrive/SanjayBalaji/C/archive"
```

```py
from google.colab import drive
print("Mounting Google Drive...")
drive.mount('/content/drive')
print(f"Using dataset from: {DATA_DIR}")
```

```py
import os
try:
    train_dataset = ImageFolder(os.path.join(DATA_DIR, "seg_train"), transform=transform)
    test_dataset = ImageFolder(os.path.join(DATA_DIR, "seg_test"), transform=transform)   
    train_loader = DataLoader(train_dataset, BATCH_SIZE, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, BATCH_SIZE, shuffle=False, num_workers=2)
    class_names = train_dataset.classes
    print(f" Dataset loaded successfully!")
    print(f"   Training samples: {len(train_dataset):,}")
    print(f"   Test samples: {len(test_dataset):,}")
    print(f"   Classes ({len(class_names)}): {class_names}")
except Exception as e:
    print(f" Error loading dataset: {e}")
    print("Please ensure your dataset is at the specified path with seg_train and seg_test folders")
    exit()
```

```py
model = VisionTransformer().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
```

```py
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
```

```py
def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for data, target in tqdm(loader, desc="Training"):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        pred = output.argmax(dim=1)
        correct += pred.eq(target).sum().item()
        total += target.size(0)
    
    return total_loss/len(loader), 100.*correct/total
```

```py
def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for data, target in tqdm(loader, desc="Evaluating"):
            data, target = data.to(device), target.to(device)
            output = model(data)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
    return 100.*correct/total
```

```py
train_losses, train_accs, test_accs = [], [], []
```

```py
print(f"\nTraining Vision Transformer for {EPOCHS} epochs...")
for epoch in range(EPOCHS):
    train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer)
    test_acc = evaluate(model, test_loader)
    scheduler.step()
    train_losses.append(train_loss)
    train_accs.append(train_acc)
    test_accs.append(test_acc)
    print(f"Epoch {epoch+1}/{EPOCHS}: Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%")
```

```py
print(f"\nFinal Test Accuracy: {test_accs[-1]:.2f}%")
```

```py
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(train_losses)
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
```

```py
plt.plot(train_accs, label='Train Acc')
plt.plot(test_accs, label='Test Acc')
plt.title('Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()
plt.tight_layout()
plt.show()
```

```py
torch.save(model.state_dict(), 'vit_intel_model.pth')
print("Model saved as 'vit_intel_model.pth'")
```

## Output

![alt text](<Screenshot 2025-09-04 171125.png>)

![alt text](<Screenshot 2025-09-04 171140.png>)

![alt text](<Screenshot 2025-09-04 171145.png>)

![alt text](<Screenshot 2025-09-04 171152.png>)

![alt text](<Screenshot 2025-09-04 171201.png>)

![alt text](<Screenshot 2025-09-04 171208.png>)

## Conclusion

The Vision Transformer successfully classified Intel dataset images, demonstrating transformer effectiveness in computer vision. Key achievements include stable training convergence, effective patch-based processing, and competitive performance through self-attention mechanisms. The compact architecture (256 embedding dimensions, 4 layers) balanced model capacity with computational efficiency.

## Challenges
 Limited dataset size, computational requirements, and training time compared to CNNs.
 
 ## Future Work
  Larger architectures, pre-training, hybrid CNN-transformer models, and attention visualization. This project validates transformer versatility beyond NLP and establishes foundation for advanced computer vision applications.