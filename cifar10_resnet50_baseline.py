import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models


def get_transforms():
    """
    这里定义数据增强 / 预处理。
    当前版本：只做 ImageNet 风格的 Resize + CenterCrop + Normalize，
    不做任何额外增强（baseline）。
    后续其他组只需要在这里改 train_transform 即可。
    """

    # ImageNet 的均值和方差（标准配置）
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )

    # 训练集 transform（baseline：不做增强）
    train_transform = transforms.Compose([
        transforms.Resize(256),      # 先缩放到短边 256
        transforms.CenterCrop(224),  # 再裁剪成 224x224（ResNet-50 标准输入）
        transforms.ToTensor(),
        normalize,
    ])

    # 测试集 transform（同上，一般不做数据增强）
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        normalize,
    ])

    return train_transform, test_transform


def get_dataloaders(batch_size=64):
    """
    下载 CIFAR-10，并构建 DataLoader。
    训练集和测试集各一份。
    """
    train_transform, test_transform = get_transforms()

    train_dataset = datasets.CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=train_transform
    )

    test_dataset = datasets.CIFAR10(
        root="./data",
        train=False,
        download=True,
        transform=test_transform
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=4
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=4
    )

    return train_loader, test_loader


def get_model(num_classes=10, use_pretrained=True):
    """
    加载 ResNet-50 模型（ImageNet 预训练），并把最后一层改成 10 类。
    """

    # 新版 torchvision 的用法（推荐）
    try:
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if use_pretrained else None
        model = models.resnet50(weights=weights)
    except AttributeError:
        # 兼容旧版本 torchvision
        model = models.resnet50(pretrained=use_pretrained)

    # 替换全连接层
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model


def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)

            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


def main():
    # 1. 设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print("Using device:", device)

    # 2. 数据
    train_loader, test_loader = get_dataloaders(batch_size=64)

    # 3. 模型
    model = get_model(num_classes=10, use_pretrained=True)
    model = model.to(device)

    # 4. 损失函数 & 优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=0.01,
        momentum=0.9,
        weight_decay=5e-4
    )

    num_epochs = 10  # 可以根据时间调整

    # 5. 训练循环
    print("Start training loop...")
    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        test_loss, test_acc = evaluate(
            model, test_loader, criterion, device
        )

        print(
            f"Epoch [{epoch}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f}  Train Acc: {train_acc:.4f}  "
            f"Test Loss: {test_loss:.4f}   Test Acc: {test_acc:.4f}"
        )

    # 6. 保存模型（可选）
    torch.save(model.state_dict(), "resnet50_cifar10_baseline.pth")
    print("Baseline model saved to resnet50_cifar10_baseline.pth")


if __name__ == "__main__":
    main()