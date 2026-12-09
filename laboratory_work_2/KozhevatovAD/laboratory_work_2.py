#!/usr/bin/env python
# coding: utf-8
#
# Лабораторная работа 2. Классификация CIFAR-10 сверточной сетью на PyTorch.
# Кожеватов Алексей Дмитриевич, группа 3825М1сФИ1

import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "cifar10"

# гиперпараметры
SEED = 67
BATCH_SIZE = 128
LEARNING_RATE = 0.05
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
EPOCHS = 30
NUM_WORKERS = 0
DROPOUT_RATE = 0.20

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Параметры:")
print(f"  устройство: {device}")
print(f"  размер мини-пачки: {BATCH_SIZE}")
print(f"  скорость обучения: {LEARNING_RATE}")
print(f"  моментум: {MOMENTUM}; weight decay: {WEIGHT_DECAY}")
print(f"  эпох: {EPOCHS}; вероятность dropout: {DROPOUT_RATE}")
print(f"  случайное зерно: {SEED}")
print(f"  папка данных: {DATA_DIR}")
print(f"  PyTorch: {torch.__version__}")

# --- данные ---
# CIFAR-10: 50k картинок 32x32 на обучении, 10k на тесте.
# На трейне делаем random crop с паддингом и горизонтальный флип.
train_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=True,
)

CIFAR10_MEAN = tuple(
    (train_dataset.data.mean(axis=(0, 1, 2), dtype=np.float64) / 255.0).tolist()
)
CIFAR10_STD = tuple(
    (train_dataset.data.std(axis=(0, 1, 2), dtype=np.float64) / 255.0).tolist()
)

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
])

train_dataset.transform = train_transform

train_eval_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=True,
    download=False,
    transform=eval_transform,
)

test_dataset = datasets.CIFAR10(
    root=DATA_DIR,
    train=False,
    download=True,
    transform=eval_transform,
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=device.type == "cuda",
)

train_eval_loader = DataLoader(
    train_eval_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=device.type == "cuda",
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=device.type == "cuda",
)

CLASS_NAMES = [
    "самолёт", "автомобиль", "птица", "кот", "олень",
    "собака", "лягушка", "лошадь", "корабль", "грузовик",
]

print("Набор данных CIFAR-10 загружен.")
print(f"  классы: {CLASS_NAMES}")

# проверим размерности
sample_image, sample_label = train_dataset[0]

print("Размерности данных:")
print(f"  обучающая выборка: X={train_dataset.data.shape}, y=({len(train_dataset.targets)},)")
print(f"  тестовая выборка:  X={test_dataset.data.shape}, y=({len(test_dataset.targets)},)")
print(f"  форма одного изображения: {tuple(sample_image.shape)}")
print(f"  форма одной метки: {tuple(torch.tensor(sample_label).shape)} (скаляр)")

first_images, first_labels = next(iter(train_eval_loader))
print(f"  форма мини-пачки изображений: {tuple(first_images.shape)}")
print(f"  форма мини-пачки меток: {tuple(first_labels.shape)}")
print(f"  первые 10 меток обучающей выборки: {first_labels[:10].tolist()}")

# смотрим на несколько исходных картинок
preview_dataset = datasets.CIFAR10(
    root=DATA_DIR, train=True, download=False, transform=transforms.ToTensor(),
)
preview_loader = DataLoader(preview_dataset, batch_size=10, shuffle=False)
preview_images, preview_labels = next(iter(preview_loader))

fig, axes = plt.subplots(2, 5, figsize=(10, 5))
for index, ax in enumerate(axes.flat):
    image = preview_images[index].permute(1, 2, 0).numpy()
    label = int(preview_labels[index])
    ax.imshow(image)
    ax.set_title(f"Метка: {CLASS_NAMES[label]}")
    ax.axis("off")
fig.suptitle("Примеры изображений CIFAR-10")
fig.tight_layout()
plt.show()

# пиксели переводим из [0, 255] в [0, 1], затем нормализуем:
# x_norm = (x - mean) / std по каждому каналу
print("После предобработки:")
print(f"  обучающие изображения: {tuple(first_images.shape)}, тип: {first_images.dtype}")
print(f"  диапазон нормализованной пачки: [{first_images.min():.3f}, {first_images.max():.3f}]")
print(f"  метки обучающей выборки: {tuple(first_labels.shape)}, классы: {sorted(set(train_dataset.targets))}")
print(f"  средние значения каналов: {tuple(round(value, 4) for value in CIFAR10_MEAN)}")
print(f"  стандартные отклонения каналов: {tuple(round(value, 4) for value in CIFAR10_STD)}")

# --- сеть ---
# три свёрточных блока по два conv+bn+relu подряд, maxpool между блоками,
# затем адаптивный пулинг до 2x2 и два полносвязных слоя с dropout
class CIFAR10CNN(nn.Module):
    def __init__(self, dropout_rate=0.20):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(128 * 2 * 2, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


model = CIFAR10CNN(dropout_rate=DROPOUT_RATE).to(device)
print(model)
print(f"\nЧисло обучаемых параметров: {sum(p.numel() for p in model.parameters()):,}")

# --- обучение ---
# лосс - кросс-энтропия, на выходе сети логиты (softmax внутри лосса).
# веса инициализируем He, оптимизатор SGD с моментумом и weight decay.
def initialize_weights(module):
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


model.apply(initialize_weights)

criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
optimizer = torch.optim.SGD(
    model.parameters(),
    lr=LEARNING_RATE,
    momentum=MOMENTUM,
    weight_decay=WEIGHT_DECAY,
)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

print("Функция потерь:", criterion)
print("Оптимизатор:", optimizer)

# проходит одну эпоху по лоадеру; при training=True обновляет веса,
# иначе просто считает лосс и accuracy (без градиентов).
def run_epoch(data_loader, training):
    model.train(training)
    total_loss = 0.0
    correct = 0
    processed = 0

    with torch.set_grad_enabled(training):
        for images, labels in data_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                optimizer.step()

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct += (logits.argmax(dim=1) == labels).sum().item()
            processed += batch_size

    avg_loss = total_loss / processed
    accuracy = correct / processed
    return {
        "loss": avg_loss,
        "error": 1.0 - accuracy,
        "accuracy": accuracy,
    }

# sanity check на одном батче
example_images, example_labels = next(iter(train_loader))
example_logits = model(example_images.to(device))

print("Проверка форм на одном шаге:")
print(f"  вход: {tuple(example_images.shape)}")
print(f"  логиты: {tuple(example_logits.shape)}")
print(f"  метки: {tuple(example_labels.shape)}")

history = {
    "train_loss": [], "train_error": [], "train_accuracy": [],
    "test_loss": [], "test_error": [], "test_accuracy": [],
    "epoch_seconds": [], "learning_rate": [],
}

print("Начинаю обучение")
print(
    f"свёрточная сеть CIFAR10CNN, размер мини-пачки={BATCH_SIZE}, "
    f"скорость обучения={LEARNING_RATE}, эпох={EPOCHS}"
)

for epoch in range(1, EPOCHS + 1):
    start_time = time.perf_counter()

    run_epoch(train_loader, training=True)
    train_metrics = run_epoch(train_eval_loader, training=False)
    test_metrics = run_epoch(test_loader, training=False)

    epoch_seconds = time.perf_counter() - start_time
    current_lr = optimizer.param_groups[0]["lr"]
    scheduler.step()

    history["train_loss"].append(train_metrics["loss"])
    history["train_error"].append(train_metrics["error"])
    history["train_accuracy"].append(train_metrics["accuracy"])
    history["test_loss"].append(test_metrics["loss"])
    history["test_error"].append(test_metrics["error"])
    history["test_accuracy"].append(test_metrics["accuracy"])
    history["epoch_seconds"].append(epoch_seconds)
    history["learning_rate"].append(current_lr)

    print(
        f"Эпоха {epoch:02d}/{EPOCHS}: "
        f"ошибка классификации={train_metrics['error']:.2%}, "
        f"точность={train_metrics['accuracy']:.2%}, "
        f"кросс-энтропия={train_metrics['loss']:.4f}; "
        f"тест: ошибка={test_metrics['error']:.2%}, "
        f"точность={test_metrics['accuracy']:.2%}; "
        f"время={epoch_seconds:.2f} с"
    )

# финальная оценка на train и test
final_train_metrics = run_epoch(train_eval_loader, training=False)
final_test_metrics = run_epoch(test_loader, training=False)

print("Результат на тренировочной выборке:")
print(f"  кросс-энтропия: {final_train_metrics['loss']:.4f}")
print(f"  ошибка классификации: {final_train_metrics['error']:.2%}")
print(f"  точность: {final_train_metrics['accuracy']:.2%}")

print("Результат на тестовой выборке:")
print(f"  кросс-энтропия: {final_test_metrics['loss']:.4f}")
print(f"  ошибка классификации: {final_test_metrics['error']:.2%}")
print(f"  точность: {final_test_metrics['accuracy']:.2%}")

# графики ошибки и лосса
epochs = np.arange(1, EPOCHS + 1)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)

axes[0].plot(epochs, history["train_error"], marker="o", label="Тренировочная")
axes[0].plot(epochs, history["test_error"], marker="o", label="Тестовая")
axes[0].set_title("Ошибка классификации")
axes[0].set_xlabel("Эпоха")
axes[0].set_ylabel("Ошибка")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

axes[1].plot(epochs, history["train_loss"], marker="o", label="Тренировочная")
axes[1].plot(epochs, history["test_loss"], marker="o", label="Тестовая")
axes[1].set_title("Кросс-энтропия")
axes[1].set_xlabel("Эпоха")
axes[1].set_ylabel("Потери")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

fig.suptitle("Изменение качества модели в процессе обучения")
plt.show()

# примеры предсказаний на первых 10 тестовых картинках
test_images, test_labels = next(iter(test_loader))
test_images = test_images.to(device)

with torch.no_grad():
    test_probabilities = torch.softmax(model(test_images), dim=1)
    test_predictions = test_probabilities.argmax(dim=1).cpu()

count = 10
mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
display_images = (test_images[:count].cpu() * std + mean).permute(0, 2, 3, 1).numpy()

fig, axes = plt.subplots(2, 5, figsize=(11, 5), constrained_layout=True)
for index, ax in enumerate(axes.flat):
    true_label = int(test_labels[index])
    predicted_label = int(test_predictions[index])
    ax.imshow(np.clip(display_images[index], 0.0, 1.0))
    ax.set_title(
        f"Правильно: {CLASS_NAMES[true_label]}\n"
        f"Предсказано: {CLASS_NAMES[predicted_label]}",
        fontsize=8,
    )
    ax.axis("off")
fig.suptitle("Примеры предсказаний на тестовой выборке")
plt.show()

print("\nИтоговый результат:")
print(f"  точность на тестовой выборке: {final_test_metrics['accuracy']:.2%}")
print(f"  ошибка классификации: {final_test_metrics['error']:.2%}")
print(f"  кросс-энтропия: {final_test_metrics['loss']:.4f}")