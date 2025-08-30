import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
import torchvision
from torchvision import datasets, transforms, models
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
from collections import defaultdict

# GPU kullanımı için device ayarı
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Kullanılan cihaz: {device}")

# Veri önişleme transformasyonları
train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.5),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
])

test_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                        std=[0.229, 0.224, 0.225])
])

class TransferLearningModel(nn.Module):
    def __init__(self, num_classes, model_name='resnet50', pretrained=True):
        super(TransferLearningModel, self).__init__()
        
        self.model_name = model_name
        
        if model_name == 'resnet50':
            self.backbone = models.resnet50(pretrained=pretrained)
            num_features = self.backbone.fc.in_features
            # Son katmanı değiştir
            self.backbone.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 512),
                nn.ReLU(),
                nn.BatchNorm1d(512),
                nn.Dropout(0.3),
                nn.Linear(512, num_classes)
            )
            
        elif model_name == 'densenet121':
            self.backbone = models.densenet121(pretrained=pretrained)
            num_features = self.backbone.classifier.in_features
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 512),
                nn.ReLU(),
                nn.BatchNorm1d(512),
                nn.Dropout(0.3),
                nn.Linear(512, num_classes)
            )
            
        elif model_name == 'efficientnet_b0':
            self.backbone = models.efficientnet_b0(pretrained=pretrained)
            num_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 512),
                nn.ReLU(),
                nn.BatchNorm1d(512),
                nn.Dropout(0.3),
                nn.Linear(512, num_classes)
            )
            
        elif model_name == 'vgg16':
            self.backbone = models.vgg16(pretrained=pretrained)
            # VGG'nin classifier kısmını değiştir
            self.backbone.classifier = nn.Sequential(
                nn.Linear(512 * 7 * 7, 4096),
                nn.ReLU(True),
                nn.Dropout(),
                nn.Linear(4096, 1024),
                nn.ReLU(True),
                nn.Dropout(),
                nn.Linear(1024, num_classes),
            )
        
        # İlk katmanları dondur (fine-tuning için)
        self.freeze_base_layers()
    
    def freeze_base_layers(self):
        """
        Önceden eğitilmiş katmanları dondurur
        """
        if self.model_name == 'resnet50':
            # İlk birkaç katmanı dondur
            for param in list(self.backbone.parameters())[:-20]:
                param.requires_grad = False
        elif self.model_name == 'densenet121':
            for param in list(self.backbone.parameters())[:-30]:
                param.requires_grad = False
        elif self.model_name == 'efficientnet_b0':
            for param in list(self.backbone.parameters())[:-25]:
                param.requires_grad = False
        elif self.model_name == 'vgg16':
            for param in list(self.backbone.parameters())[:-10]:
                param.requires_grad = False
    
    def unfreeze_all_layers(self):
        """
        Tüm katmanları çözür (fine-tuning için)
        """
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def forward(self, x):
        return self.backbone(x)

def load_data_transfer(data_dir, batch_size=32):
    """
    Transfer learning için veri yükler
    """
    # Tam veri setini yükle
    full_dataset = datasets.ImageFolder(data_dir, transform=train_transforms)
    
    # Sınıf sayısını al
    num_classes = len(full_dataset.classes)
    print(f"Toplam sınıf sayısı: {num_classes}")
    
    # Train/validation split (80/20)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # Validation için farklı transform
    val_dataset.dataset = datasets.ImageFolder(data_dir, transform=test_transforms)
    
    # DataLoader'ları oluştur
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    return train_loader, val_loader, num_classes, full_dataset.classes

def train_transfer_model(model, train_loader, val_loader, num_epochs=20, learning_rate=0.001, fine_tune_epoch=10):
    """
    Transfer learning ile modeli eğitir
    """
    criterion = nn.CrossEntropyLoss()
    
    # İlk aşama: sadece classifier'ı eğit
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), 
                          lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)
    
    train_losses = []
    train_accuracies = []
    val_losses = []
    val_accuracies = []
    
    best_val_acc = 0.0
    best_model_state = None
    
    for epoch in range(num_epochs):
        # Fine-tuning aşamasında tüm katmanları çöz
        if epoch == fine_tune_epoch:
            print(f"\nEpoch {epoch+1}'de fine-tuning başlıyor...")
            model.unfreeze_all_layers()
            optimizer = optim.Adam(model.parameters(), lr=learning_rate/10, weight_decay=1e-4)
            scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)
        
        # Eğitim fazı
        model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_samples = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            
            optimizer.zero_grad()
            outputs = model(data)
            loss = criterion(outputs, target)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_samples += target.size(0)
            correct_predictions += (predicted == target).sum().item()
            
            if batch_idx % 50 == 0:
                print(f'Epoch {epoch+1}/{num_epochs}, Batch {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}')
        
        train_loss = running_loss / len(train_loader)
        train_acc = 100. * correct_predictions / total_samples
        
        # Validation fazı
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                outputs = model(data)
                val_loss += criterion(outputs, target).item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += target.size(0)
                val_correct += (predicted == target).sum().item()
        
        val_loss /= len(val_loader)
        val_acc = 100. * val_correct / val_total
        
        # Metrikleri kaydet
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)
        
        # En iyi modeli kaydet
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = model.state_dict().copy()
        
        print(f'Epoch {epoch+1}/{num_epochs}:')
        print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
        print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
        print('-' * 50)
        
        scheduler.step()
    
    # En iyi modeli yükle
    model.load_state_dict(best_model_state)
    
    return model, {
        'train_losses': train_losses,
        'train_accuracies': train_accuracies,
        'val_losses': val_losses,
        'val_accuracies': val_accuracies,
        'best_val_acc': best_val_acc
    }

def compare_models(data_dir, batch_size=32):
    """
    Farklı modelleri karşılaştırır
    """
    model_names = ['resnet50', 'densenet121', 'efficientnet_b0', 'vgg16']
    results = {}
    
    # Veri yükle
    train_loader, val_loader, num_classes, class_names = load_data_transfer(data_dir, batch_size)
    
    for model_name in model_names:
        print(f"\n{'='*50}")
        print(f"Model eğitiliyor: {model_name}")
        print(f"{'='*50}")
        
        try:
            # Model oluştur
            model = TransferLearningModel(num_classes, model_name=model_name).to(device)
            
            # Eğit
            trained_model, history = train_transfer_model(
                model, train_loader, val_loader, 
                num_epochs=15, learning_rate=0.001
            )
            
            results[model_name] = {
                'model': trained_model,
                'history': history,
                'best_val_acc': history['best_val_acc']
            }
            
            print(f"{model_name} eğitimi tamamlandı. En iyi accuracy: {history['best_val_acc']:.2f}%")
            
        except Exception as e:
            print(f"{model_name} eğitiminde hata: {str(e)}")
            continue
    
    # Sonuçları karşılaştır
    print(f"\n{'='*50}")
    print("MODEL KARŞILAŞTIRMASI")
    print(f"{'='*50}")
    
    best_model_name = None
    best_accuracy = 0
    
    for model_name, result in results.items():
        accuracy = result['best_val_acc']
        print(f"{model_name}: {accuracy:.2f}%")
        
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model_name = model_name
    
    print(f"\nEn iyi model: {best_model_name} ({best_accuracy:.2f}%)")
    
    return results, best_model_name, class_names

def visualize_model_comparison(results):
    """
    Model karşılaştırmasını görselleştirir
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    for i, (model_name, result) in enumerate(results.items()):
        history = result['history']
        
        # Loss grafiği
        ax1 = axes[i//2, i%2]
        ax1.plot(history['train_losses'], label='Train Loss', color='blue', alpha=0.7)
        ax1.plot(history['val_losses'], label='Val Loss', color='red', alpha=0.7)
        ax1.set_title(f'{model_name} - Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Accuracy'yi text olarak ekle
        best_acc = result['best_val_acc']
        ax1.text(0.7, 0.9, f'Best Val Acc: {best_acc:.2f}%', 
                transform=ax1.transAxes, fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7))
    
    plt.tight_layout()
    plt.show()
    
    # Accuracy karşılaştırma grafiği
    plt.figure(figsize=(10, 6))
    model_names = list(results.keys())
    accuracies = [results[name]['best_val_acc'] for name in model_names]
    
    bars = plt.bar(model_names, accuracies, color=['skyblue', 'lightgreen', 'lightcoral', 'lightsalmon'])
    plt.title('Model Accuracy Karşılaştırması')
    plt.ylabel('Validation Accuracy (%)')
    plt.ylim(0, 100)
    
    # Bar'ların üzerine değer yaz
    for bar, acc in zip(bars, accuracies):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{acc:.2f}%', ha='center', va='bottom', fontweight='bold')
    
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.show()

def create_ensemble_model(models_dict, class_names):
    """
    En iyi modelleri birleştirerek ensemble oluşturur
    """
    class EnsembleModel(nn.Module):
        def __init__(self, models):
            super(EnsembleModel, self).__init__()
            self.models = nn.ModuleList(models)
            
        def forward(self, x):
            outputs = []
            for model in self.models:
                output = F.softmax(model(x), dim=1)
                outputs.append(output)
            
            # Ortalama al
            ensemble_output = torch.mean(torch.stack(outputs), dim=0)
            return ensemble_output
    
    # En iyi 2-3 modeli seç
    sorted_models = sorted(models_dict.items(), key=lambda x: x[1]['best_val_acc'], reverse=True)
    top_models = [result['model'] for name, result in sorted_models[:3]]
    
    ensemble = EnsembleModel(top_models)
    
    print(f"Ensemble model oluşturuldu. Kullanılan modeller:")
    for i, (name, result) in enumerate(sorted_models[:3]):
        print(f"{i+1}. {name}: {result['best_val_acc']:.2f}%")
    
    return ensemble

def advanced_prediction(model, image_path, class_names, transform, show_image=True):
    """
    Gelişmiş tahmin fonksiyonu - güven aralıkları ve görselleştirme ile
    """
    model.eval()
    
    # Görüntüyü yükle
    image = Image.open(image_path).convert('RGB')
    
    if show_image:
        plt.figure(figsize=(8, 6))
        plt.imshow(image)
        plt.title("Tahmin edilecek görüntü")
        plt.axis('off')
        plt.show()
    
    # Görüntüyü işle
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)
        
        # En yüksek 10 tahmini al
        top10_prob, top10_indices = torch.topk(probabilities, 10)
        
        print(f"En olası landmark: {class_names[top10_indices[0][0].item()]}")
        print(f"Güven: {top10_prob[0][0].item()*100:.2f}%")
        
        print(f"\nEn yüksek 10 tahmin:")
        for i in range(10):
            idx = top10_indices[0][i].item()
            prob = top10_prob[0][i].item()
            print(f"{i+1:2d}. {class_names[idx]:30s}: {prob*100:6.2f}%")
        
        # Güven aralığı analizi
        confidence = top10_prob[0][0].item()
        if confidence > 0.8:
            confidence_level = "Çok Yüksek"
        elif confidence > 0.6:
            confidence_level = "Yüksek"
        elif confidence > 0.4:
            confidence_level = "Orta"
        else:
            confidence_level = "Düşük"
        
        print(f"\nGüven seviyesi: {confidence_level}")
        
        # En yüksek 5 tahmini görselleştir
        plt.figure(figsize=(12, 8))
        top5_names = [class_names[top10_indices[0][i].item()] for i in range(5)]
        top5_probs = [top10_prob[0][i].item()*100 for i in range(5)]
        
        bars = plt.barh(range(5), top5_probs, color=['gold', 'silver', 'chocolate', 'lightblue', 'lightgreen'])
        plt.yticks(range(5), [f"{i+1}. {name}" for i, name in enumerate(top5_names)])
        plt.xlabel('Güven (%)')
        plt.title('En Yüksek 5 Landmark Tahmini')
        plt.gca().invert_yaxis()
        
        # Bar'ların üzerine değer yaz
        for i, (bar, prob) in enumerate(zip(bars, top5_probs)):
            plt.text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2, 
                    f'{prob:.1f}%', va='center', fontweight='bold')
        
        plt.tight_layout()
        plt.show()
    
    return top10_indices[0][0].item(), top10_prob[0][0].item()

def evaluate_model_detailed(model, test_loader, class_names):
    """
    Modeli detaylı şekilde değerlendirir
    """
    model.eval()
    
    all_predictions = []
    all_targets = []
    all_probabilities = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            outputs = model(data)
            probabilities = F.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
    
    # Genel accuracy
    total_correct = sum(p == t for p, t in zip(all_predictions, all_targets))
    total_samples = len(all_predictions)
    overall_accuracy = 100.0 * total_correct / total_samples
    
    print(f"Genel Test Accuracy: {overall_accuracy:.2f}%")
    
    # Top-5 accuracy
    top5_correct = 0
    for i, (prob, target) in enumerate(zip(all_probabilities, all_targets)):
        top5_indices = np.argsort(prob)[-5:]
        if target in top5_indices:
            top5_correct += 1
    
    top5_accuracy = 100.0 * top5_correct / total_samples
    print(f"Top-5 Accuracy: {top5_accuracy:.2f}%")
    
    # Sınıf bazında performans
    class_correct = defaultdict(int)
    class_total = defaultdict(int)
    
    for pred, target in zip(all_predictions, all_targets):
        class_total[target] += 1
        if pred == target:
            class_correct[target] += 1
    
    print(f"\nSınıf bazında accuracy (ilk 10 sınıf):")
    for class_idx in sorted(class_total.keys())[:10]:
        if class_total[class_idx] > 0:
            class_acc = 100. * class_correct[class_idx] / class_total[class_idx]
            class_name = class_names[class_idx] if class_idx < len(class_names) else f"Class_{class_idx}"
            print(f"{class_name:30s}: {class_acc:6.2f}% ({class_correct[class_idx]:3d}/{class_total[class_idx]:3d})")
    
    return overall_accuracy, top5_accuracy

def save_transfer_model(model, file_path, class_names, model_name):
    """
    Transfer learning modelini kaydeder
    """
    model.eval()
    
    # Örnek input oluştur
    example_input = torch.randn(1, 3, 224, 224).to(device)
    
    # TorchScript'e çevir
    traced_model = torch.jit.trace(model, example_input)
    
    # Kaydet
    torch.jit.save(traced_model, file_path)
    
    # Model bilgilerini kaydet
    info_path = file_path.replace('.pt', '_info.txt')
    with open(info_path, 'w') as f:
        f.write(f"Model: {model_name}\n")
        f.write(f"Sınıf sayısı: {len(class_names)}\n")
        f.write(f"Görüntü boyutu: 224x224\n")
        f.write(f"Sınıflar:\n")
        for i, class_name in enumerate(class_names):
            f.write(f"{i}: {class_name}\n")
    
    print(f"Transfer learning modeli kaydedildi: {file_path}")
    print(f"Model bilgileri kaydedildi: {info_path}")

# Ana fonksiyon
def main_transfer_learning():
    """
    Transfer learning ana süreci
    """
    # Veri yolu
    data_dir = "./landmark_images/train"  # Kendi veri yolunuzu buraya yazın
    
    print("Transfer Learning ile Landmark Classification")
    print("=" * 50)
    
    # Modelleri karşılaştır
    results, best_model_name, class_names = compare_models(data_dir, batch_size=32)
    
    # Sonuçları görselleştir
    if results:
        visualize_model_comparison(results)
        
        # En iyi modeli kaydet
        best_model = results[best_model_name]['model']
        model_save_path = f"landmark_classifier_transfer_{best_model_name}.pt"
        save_transfer_model(best_model, model_save_path, class_names, best_model_name)
        
        # Ensemble model oluştur
        ensemble_model = create_ensemble_model(results, class_names)
        ensemble_save_path = "landmark_classifier_ensemble.pt"
        
        # Ensemble'ı kaydet
        ensemble_model.eval()
        example_input = torch.randn(1, 3, 224, 224).to(device)
        traced_ensemble = torch.jit.trace(ensemble_model, example_input)
        torch.jit.save(traced_ensemble, ensemble_save_path)
        
        print(f"Ensemble model kaydedildi: {ensemble_save_path}")
        
        return best_model, ensemble_model, class_names, results
    
    else:
        print("Hiçbir model başarıyla eğitilemedi!")
        return None, None, None, None

# Test fonksiyonu
def test_saved_model(model_path, test_image_path, class_names):
    """
    Kaydedilmiş modeli test eder
    """
    # Modeli yükle
    model = torch.jit.load(model_path, map_location=device)
    model.eval()
    
    print(f"Model yüklendi: {model_path}")
    
    # Tahmin yap
    prediction, confidence = advanced_prediction(
        model, test_image_path, class_names, test_transforms
    )
    
    return prediction, confidence

# Kullanım örneği
if __name__ == "__main__":
  
    best_model, ensemble_model, class_names, results = main_transfer_learning()
    
    if best_model is not None:
        print("\nTransfer learning eğitimi başarıyla tamamlandı!")
        
   