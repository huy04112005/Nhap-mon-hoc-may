import os
import json
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from collections import Counter
from skimage.transform import resize
from skimage import exposure
import random
from skimage.feature import hog
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
import torchvision.transforms as T
from torchvision import models
from sklearn.linear_model import LogisticRegression
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
import torch.nn.functional as F

# 1. Khám phá dữ liệu
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
VALID_DIR = os.path.join(DATA_DIR, 'valid')
TEST_DIR = os.path.join(DATA_DIR, 'test')
LABELS_PATH = os.path.join(DATA_DIR, 'cat_to_name.json')

# Đọc nhãn
with open(LABELS_PATH, 'r', encoding='utf-8') as f:
    cat_to_name = json.load(f)

# Hàm lấy danh sách file ảnh và nhãn
def get_image_paths_and_labels(folder):
    image_paths = []
    labels = []
    for label in os.listdir(folder):
        label_folder = os.path.join(folder, label)
        if os.path.isdir(label_folder):
            for img_file in os.listdir(label_folder):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    image_paths.append(os.path.join(label_folder, img_file))
                    labels.append(label)
    return image_paths, labels

# Lấy dữ liệu train
train_image_paths, train_labels = get_image_paths_and_labels(TRAIN_DIR)

# Thống kê số lượng mẫu và phân phối nhãn
label_counts = Counter(train_labels)
print(f"Số lượng ảnh train: {len(train_image_paths)}")
print(f"Số lượng lớp: {len(label_counts)}")
print("Phân phối nhãn:")
for label, count in label_counts.items():
    print(f"{label} ({cat_to_name.get(label, label)}): {count}")

# Trực quan hóa phân phối nhãn
plt.figure(figsize=(12, 5))
plt.bar([cat_to_name.get(l, l) for l in label_counts.keys()], label_counts.values())
plt.xticks(rotation=90)
plt.title('Phân phối số lượng ảnh theo nhãn (train)')
plt.tight_layout()
plt.show()

# Thống kê kích thước ảnh và số kênh
heights, widths, channels = [], [], []
for img_path in train_image_paths[:200]:  # chỉ lấy 200 ảnh đầu để nhanh
    img = Image.open(img_path)
    w, h = img.size
    c = len(img.getbands())
    heights.append(h)
    widths.append(w)
    channels.append(c)
print(f"Kích thước trung bình: {np.mean(widths):.1f} x {np.mean(heights):.1f}")
print(f"Số kênh màu phổ biến: {Counter(channels)}")

# Trực quan hóa một vài ảnh mẫu từ mỗi lớp
n_classes = min(8, len(label_counts))
plt.figure(figsize=(15, 6))
for i, label in enumerate(list(label_counts.keys())[:n_classes]):
    label_folder = os.path.join(TRAIN_DIR, label)
    img_file = os.listdir(label_folder)[0]
    img_path = os.path.join(label_folder, img_file)
    img = Image.open(img_path)
    plt.subplot(2, n_classes//2, i+1)
    plt.imshow(img)
    plt.title(cat_to_name.get(label, label))
    plt.axis('off')
plt.suptitle('Một số ảnh mẫu từ các lớp')
plt.tight_layout()
plt.show()

# 2. Tiền xử lý ảnh
def preprocess_image(img, size=(128, 128), normalize=True, augment=False):
    # Resize
    img = img.resize(size)
    img = np.array(img)
    # Data augmentation
    if augment:
        if random.random() > 0.5:
            img = np.fliplr(img)
        if random.random() > 0.5:
            img = np.flipud(img)
        angle = random.choice([0, 90, 180, 270])
        img = np.rot90(img, k=angle//90)
        # Thay đổi độ sáng/contrast
        if random.random() > 0.5:
            img = exposure.adjust_gamma(img, gamma=0.8 + 0.4*random.random())
    # Normalize pixel
    if normalize:
        img = img / 255.0
    return img

# Ví dụ tiền xử lý và hiển thị một số ảnh đã tăng cường dữ liệu
plt.figure(figsize=(12, 4))
for i in range(6):
    img = Image.open(train_image_paths[i])
    img_aug = preprocess_image(img, augment=True)
    plt.subplot(1, 6, i+1)
    plt.imshow(img_aug)
    plt.axis('off')
plt.suptitle('Ảnh sau khi tiền xử lý & tăng cường dữ liệu')
plt.tight_layout()
plt.show()

# 3. Trích xuất đặc trưng HOG và huấn luyện SVM
# Chuẩn bị dữ liệu HOG
hog_features = []
hog_labels = []
for img_path, label in zip(train_image_paths[:500], train_labels[:500]):  # chỉ lấy 500 ảnh cho nhanh
    img = Image.open(img_path).convert('L')  # chuyển grayscale
    img = preprocess_image(img, size=(128, 128), normalize=False)
    feat = hog(img, pixels_per_cell=(16, 16), cells_per_block=(2, 2), feature_vector=True)
    hog_features.append(feat)
    hog_labels.append(label)
hog_features = np.array(hog_features)
hog_labels = np.array(hog_labels)

# Chia train/test
X_train, X_test, y_train, y_test = train_test_split(hog_features, hog_labels, test_size=0.2, random_state=42, stratify=hog_labels)

# Huấn luyện SVM
clf = SVC(kernel='linear', probability=True)
clf.fit(X_train, y_train)

# Đánh giá
y_pred = clf.predict(X_test)
print('Báo cáo phân loại (HOG + SVM):')
print(classification_report(y_test, y_pred, target_names=[cat_to_name.get(l, l) for l in np.unique(y_test)]))

# Ma trận nhầm lẫn
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
plt.imshow(cm, cmap='Blues')
plt.title('Confusion Matrix (HOG + SVM)')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.colorbar()
plt.tight_layout()
plt.show()

# 4. Trích xuất đặc trưng bằng Transfer Learning (CNN) và huấn luyện phân loại
# Chỉ chạy nếu có GPU, nếu không thì dùng CPU
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Sử dụng ResNet18 pre-trained
resnet = models.resnet18(pretrained=True)
resnet = nn.Sequential(*list(resnet.children())[:-1])  # bỏ lớp phân loại cuối
resnet.to(DEVICE)
resnet.eval()

# Hàm trích xuất đặc trưng từ ảnh bằng ResNet
transform = T.Compose([
    T.Resize((128, 128)),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])
def extract_resnet_features(img_paths, batch_size=32):
    features = []
    for i in range(0, len(img_paths), batch_size):
        batch_imgs = []
        for img_path in img_paths[i:i+batch_size]:
            img = Image.open(img_path).convert('RGB')
            img = transform(img)
            batch_imgs.append(img)
        batch_tensor = torch.stack(batch_imgs).to(DEVICE)
        with torch.no_grad():
            feats = resnet(batch_tensor).squeeze(-1).squeeze(-1).cpu().numpy()
        features.append(feats)
    return np.vstack(features)

# Lấy đặc trưng và nhãn cho 500 ảnh đầu
cnn_image_paths = train_image_paths[:500]
cnn_labels = np.array(train_labels[:500])
cnn_features = extract_resnet_features(cnn_image_paths)

# Chia train/test
X_train_cnn, X_test_cnn, y_train_cnn, y_test_cnn = train_test_split(cnn_features, cnn_labels, test_size=0.2, random_state=42, stratify=cnn_labels)

# Huấn luyện Logistic Regression trên đặc trưng CNN
clf_cnn = LogisticRegression(max_iter=1000)
clf_cnn.fit(X_train_cnn, y_train_cnn)

# Đánh giá
y_pred_cnn = clf_cnn.predict(X_test_cnn)
print('Báo cáo phân loại (ResNet18 + Logistic Regression):')
print(classification_report(y_test_cnn, y_pred_cnn, target_names=[cat_to_name.get(l, l) for l in np.unique(y_test_cnn)]))

# Ma trận nhầm lẫn
cm_cnn = confusion_matrix(y_test_cnn, y_pred_cnn)
plt.figure(figsize=(8, 6))
plt.imshow(cm_cnn, cmap='Blues')
plt.title('Confusion Matrix (ResNet18 + Logistic Regression)')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.colorbar()
plt.tight_layout()
plt.show()

# 4b. Fine-tuning ResNet18 (huấn luyện lại một vài lớp cuối)
# Custom Dataset cho fine-tune
class FlowerDataset(Dataset):
    def __init__(self, img_paths, labels, label2idx, transform=None):
        self.img_paths = img_paths
        self.labels = labels
        self.label2idx = label2idx
        self.transform = transform
    def __len__(self):
        return len(self.img_paths)
    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        label = self.label2idx[self.labels[idx]]
        return img, label

# Chỉ lấy 500 ảnh đầu để huấn luyện nhanh
num_classes = len(np.unique(train_labels[:500]))
label2idx = {l: i for i, l in enumerate(np.unique(train_labels[:500]))}
idx2label = {i: l for l, i in label2idx.items()}

# Chia train/test
ft_train_paths, ft_test_paths, ft_train_labels, ft_test_labels = train_test_split(
    train_image_paths[:500], train_labels[:500], test_size=0.2, random_state=42, stratify=train_labels[:500])

train_ds = FlowerDataset(ft_train_paths, ft_train_labels, label2idx, transform)
test_ds = FlowerDataset(ft_test_paths, ft_test_labels, label2idx, transform)
train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

# Tạo lại ResNet18 và fine-tune layer4 + fc
ft_resnet = models.resnet18(pretrained=True)
for param in ft_resnet.parameters():
    param.requires_grad = False
for param in ft_resnet.layer4.parameters():
    param.requires_grad = True
ft_resnet.fc = nn.Linear(ft_resnet.fc.in_features, num_classes)
ft_resnet.fc.requires_grad = True
ft_resnet.to(DEVICE)

optimizer = optim.Adam(filter(lambda p: p.requires_grad, ft_resnet.parameters()), lr=1e-3)

# Huấn luyện nhanh 3 epoch
for epoch in range(3):
    ft_resnet.train()
    total_loss = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        outputs = ft_resnet(imgs)
        loss = F.cross_entropy(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader):.4f}")

# Đánh giá trên test set
ft_resnet.eval()
all_preds, all_true = [], []
with torch.no_grad():
    for imgs, labels in test_loader:
        imgs = imgs.to(DEVICE)
        outputs = ft_resnet(imgs)
        preds = outputs.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_true.extend(labels.numpy())

# Chuyển lại về label gốc
all_preds_label = [idx2label[i] for i in all_preds]
all_true_label = [idx2label[i] for i in all_true]

print('Báo cáo phân loại (Fine-tune ResNet18):')
print(classification_report(all_true_label, all_preds_label, target_names=[cat_to_name.get(l, l) for l in np.unique(all_true_label)]))

cm_ft = confusion_matrix(all_true_label, all_preds_label)
plt.figure(figsize=(8, 6))
plt.imshow(cm_ft, cmap='Blues')
plt.title('Confusion Matrix (Fine-tune ResNet18)')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.colorbar()
plt.tight_layout()
plt.show()

ft_report = classification_report(all_true_label, all_preds_label, output_dict=True)

# 5. Tổng kết, so sánh kết quả và trực quan hóa so sánh các phương pháp

# So sánh các chỉ số giữa HOG+SVM và ResNet+Logistic Regression
hog_report = classification_report(y_test, y_pred, output_dict=True)
cnn_report = classification_report(y_test_cnn, y_pred_cnn, output_dict=True)

methods = ['HOG+SVM', 'ResNet18+LogReg']
accuracies = [hog_report['accuracy'], cnn_report['accuracy']]
macro_f1 = [hog_report['macro avg']['f1-score'], cnn_report['macro avg']['f1-score']]

plt.figure(figsize=(8,4))
plt.bar(methods, accuracies, color=['skyblue','orange'])
plt.ylabel('Accuracy')
plt.title('So sánh Accuracy giữa các phương pháp')
plt.ylim(0,1)
plt.show()

plt.figure(figsize=(8,4))
plt.bar(methods, macro_f1, color=['skyblue','orange'])
plt.ylabel('Macro F1-score')
plt.title('So sánh Macro F1-score giữa các phương pháp')
plt.ylim(0,1)
plt.show()

print('--- Tổng kết ---')
print(f"HOG+SVM: Accuracy={accuracies[0]:.3f}, Macro F1={macro_f1[0]:.3f}")
print(f"ResNet18+LogReg: Accuracy={accuracies[1]:.3f}, Macro F1={macro_f1[1]:.3f}")
print("\nNhận xét: Transfer Learning với ResNet18 thường cho kết quả tốt hơn rõ rệt so với đặc trưng HOG truyền thống. Tuy nhiên, HOG+SVM vẫn là baseline tốt cho các bài toán nhỏ hoặc tài nguyên hạn chế.")