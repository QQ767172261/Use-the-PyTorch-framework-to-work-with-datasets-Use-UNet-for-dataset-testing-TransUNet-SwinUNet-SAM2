使用PyTorch框架来处理数据集 分别使用UNet进行数据集测试、TransUNet、SwinUNet、SAM2和SAM2-UNet进行测试

如何使用Unet,Transunet,Swinunet,SAM2,SAM2-unet代码，来测试自己的数据集、
@[toc]
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/3d0c506a1c2f4f16b6a49fb7a8b8a8d8.png)

使用UNet、TransUNet、SwinUNet、SAM2和SAM2-UNet模型测试自己的数据集，我们需要首先准备数据集，然后加载或实现这些模型，一个简化的流程和部分示例代码来帮助你开始。


## 一，UNet架构，它是一种用于图像分割的卷积神经网络。UNet由编码器和解码器两部分组成，通过跳跃连接（skip connections）来融合不同层次的信息。以下是一个基于PyTorch实现的UNet模型代码示例，如何使用该模型进行数据集测试的流程。在这里；

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/96c0cf1db61f4891b25af4c6a948663d.png)

UNet架构，它是一种用于图像分割的卷积神经网络。UNet由编码器和解码器两部分组成，通过跳跃连接（skip connections）来融合不同层次的信息。以下是一个基于PyTorch实现的UNet模型代码示例，并附上如何使用该模型进行数据集测试的流程。

### 1. UNet模型定义

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    """Downscaling with maxpool then double conv"""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    """Upscaling then double conv"""

    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()

        # if bilinear, use the normal convolutions to reduce the number of channels
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # input is CHW
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        # if you have padding issues, see
        # https://github.com/HaiyongJiang/U-Net-Pytorch-Unstructured-Buggy/commit/0e854509c2cea854e247a9c615f175f76fbb2e3a
        # https://github.com/xiaopeng-liao/Pytorch-UNet/commit/8ebac70e633bac59fc22bb5195e513d5832fb3bd
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=True):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits

# 初始化模型
n_channels = 3
n_classes = 1
model = UNet(n_channels, n_classes).cuda()
```

### 2. 数据集准备

假设你已经有了一个包含图像和对应标签的数据集，可以按照以下步骤准备数据集：

```python
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import os

class CustomDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = sorted(os.listdir(img_dir))
        self.masks = sorted(os.listdir(mask_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])
        
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        return image, mask

# 数据增强
transform = transforms.Compose([
    transforms.ToTensor(),
])

dataset = CustomDataset(
    img_dir="path/to/your/images",
    mask_dir="path/to/your/masks",
    transform=transform
)

data_loader = DataLoader(dataset, batch_size=4, shuffle=False)
```

### 3. 测试代码

以下是测试代码，用于加载模型并进行预测：

```python
def test_model(model, data_loader, device):
    model.eval()
    with torch.no_grad():
        for images, masks in data_loader:
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            
            # 可视化结果
            visualize_results(images.cpu(), masks.cpu().numpy(), preds)

def visualize_results(images, masks, preds, num_samples=3):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5*num_samples))
    
    for i in range(num_samples):
        ax = axes[i]
        ax[0].imshow(images[i].permute(1, 2, 0))
        ax[0].set_title('Image')
        ax[1].imshow(masks[i], cmap='gray')
        ax[1].set_title('Ground Truth')
        ax[2].imshow(preds[i], cmap='gray')
        ax[2].set_title('Prediction')
    
    plt.show()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 加载你的模型并移动到设备上
model_unet = UNet(n_channels=3, n_classes=1).to(device)

# 假设模型已经训练好，加载权重
model_unet.load_state_dict(torch.load('path/to/unet_weights.pth'))

test_model(model_unet, data_loader, device)
```


### 1. 数据集准备

假设你的数据集已经准备好，包括图像和对应的标签（掩码）。我们将使用PyTorch框架来处理数据集。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e39869c75aa047a3947f17980dd533bc.png)

#### 数据集定义

```python
import os
from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

class CustomDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = sorted(os.listdir(img_dir))
        self.masks = sorted(os.listdir(mask_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])
        
        image = np.array(Image.open(img_path).convert("RGB"))
        mask = np.array(Image.open(mask_path).convert("L"), dtype=np.float32)
        
        if self.transform is not None:
            augmentations = self.transform(image=image, mask=mask)
            image = augmentations["image"]
            mask = augmentations["mask"]
        
        return image, mask

# 数据增强
transform = transforms.Compose([
    transforms.ToTensor(),
])

dataset = CustomDataset(
    img_dir="path/to/your/images",
    mask_dir="path/to/your/masks",
    transform=transform
)

data_loader = DataLoader(dataset, batch_size=4, shuffle=False)
```

### 2. 模型加载与实现

对于每个模型，你需要加载预训练权重或实现模型架构。以下是一些简化版的模型定义：![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/8f58b5a5279a43e5b7ae550607814c3a.png)


#### UNet

```python
import torch.nn as nn

class UNet(nn.Module):
    # 前面提到的UNet定义
    pass  # 这里省略具体实现，可参考前面提供的UNet代码
```

#### TransUNet

TransUNet结合了Transformer和UNet的优点。你可以使用现成的库如`TransUnet`。

安装：
```bash
pip install transunet
```

加载模型：
```python
from transunet.vit_seg_modeling import VisionTransformer as ViT_seg
from transunet.vit_seg_configs import get_r50_b16_config

config_vit = get_r50_b16_config()
model_transunet = ViT_seg(config_vit, num_classes=6, in_channels=3)
```

#### SwinUNet

同样，可以使用现有的库如`Swin-Unet`。

安装：
```bash
pip install swin-unet
```

加载模型：
```python
from swin_unet.model import SwinUnet
model_swinunet = SwinUnet(num_classes=6)
```

#### SAM2 和 SAM2-UNet

SAM2指的是Segment Anything Model，但目前没有直接称为SAM2或SAM2-UNet的公开实现。假设你想基于Segment Anything Model (SAM) 结合UNet结构，需要自己实现或寻找相关的开源项目。

### 3. 测试代码

以下是一个通用的测试脚本，适用于上述所有模型。

```python
import torch

def test_model(model, data_loader, device):
    model.eval()
    with torch.no_grad():
        for images, masks in data_loader:
            images = images.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            
            # 可视化结果
            visualize_results(images.cpu(), masks.cpu().numpy(), preds)

def visualize_results(images, masks, preds, num_samples=3):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5*num_samples))
    
    for i in range(num_samples):
        ax = axes[i]
        ax[0].imshow(images[i].permute(1, 2, 0))
        ax[0].set_title('Image')
        ax[1].imshow(masks[i], cmap='gray')
        ax[1].set_title('Ground Truth')
        ax[2].imshow(preds[i], cmap='gray')
        ax[2].set_title('Prediction')
    
    plt.show()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 加载你的模型并移动到设备上
model_unet = UNet(n_channels=3, n_classes=6).to(device)
model_transunet = model_transunet.to(device)
model_swinunet = model_swinunet.to(device)

# 假设模型已经训练好，加载权重
# model_unet.load_state_dict(torch.load('path/to/unet_weights.pth'))
# model_transunet.load_state_dict(torch.load('path/to/transunet_weights.pth'))
# model_swinunet.load_state_dict(torch.load('path/to/swinunet_weights.pth'))

test_model(model_unet, data_loader, device)
test_model(model_transunet, data_loader, device)
test_model(model_swinunet, data_loader, device)
```


## 如何正确安装所需的依赖项？
确保能够正确安装所需的依赖项以便使用UNet、TransUNet、SwinUNet等模型进行图像分割任务，我们需要根据每个模型的具体要求来安装相应的库和依赖项。以下是一个详细的指南，帮助你安装这些依赖项。

### 1. 安装基本的Python环境和PyTorch

首先，你需要一个Python环境以及PyTorch框架，因为大多数深度学习模型都是基于PyTorch构建的。

#### 安装Miniconda或Anaconda

如果你还没有Python环境管理工具，建议安装Miniconda或Anaconda。这将有助于创建独立的Python环境，避免版本冲突。

- [Miniconda下载](https://docs.conda.io/en/latest/miniconda.html)
- [Anaconda下载](https://www.anaconda.com/products/distribution)

安装完成后，你可以通过以下命令创建一个新的环境：

```bash
conda create -n seg_env python=3.8
conda activate seg_env
```

#### 安装PyTorch

接下来，安装PyTorch。根据你的硬件配置（是否有GPU支持），选择合适的安装命令。以下是安装CPU版PyTorch的示例：

```bash
pip install torch torchvision torchaudio
```

如果有NVIDIA GPU并希望利用CUDA加速，可以使用如下命令：

```bash
pip install torch torchvision torchaudio --extra-index-url https://download.pytorch.org/whl/cu113  # 假设你使用的是CUDA 11.3
```

请根据自己的CUDA版本调整上述链接中的`cu113`部分。

### 2. 安装特定模型的依赖项

对于每个具体的模型，可能需要额外安装一些依赖项。

#### TransUNet

TransUNet结合了Vision Transformer和UNet的特点。可以通过以下步骤安装：

```bash
# 克隆TransUNet仓库
git clone https://github.com/Beckschen/TransUNet.git
cd TransUNet

# 安装依赖
pip install -r requirements.txt
```

#### SwinUNet

SwinUNet是基于Swin Transformer的一种UNet变体。同样地，首先克隆其GitHub仓库：

```bash
# 克隆SwinUNet仓库
git clone https://github.com/HuCaoFighting/Swin-Unet.git
cd Swin-Unet

# 安装依赖
pip install -r requirements.txt
```

### 3. 安装其他必要的库

除了特定于模型的依赖外，还有一些通用的库可能会被用到，例如用于数据增强的`albumentations`，以及用于处理文件路径的`tqdm`等。

```bash
pip install albumentations tqdm
```

### 4. 验证安装

在完成所有安装后，可以通过导入相关模块来验证是否成功安装。

```python
import torch
from transunet.vit_seg_modeling import VisionTransformer as ViT_seg  # 对于TransUNet
from swin_unet.model import SwinUnet  # 对于SwinUNet

print("PyTorch version:", torch.__version__)
print("TransUNet model imported successfully.")
print("SwinUNet model imported successfully.")
```

如果没有任何错误提示，则说明依赖项已经正确安装。



