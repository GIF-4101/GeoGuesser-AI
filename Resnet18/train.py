import torch
from torch.utils.data import DataLoader, Subset
from dataset import Dataset
from torchvision import transforms
from model import build_model
from tqdm import tqdm
from utils import spatial_split, evaluate


if __name__ == "__main__":
    nb_epoch = 20
    batch_size = 64
    max_lr = 0.025
    momentum = 0.9
    val_fraction = 0.1
    dropout_layers=2
    dropout_prob=0.2
    last_dropout=0.5
    
    #WEIGHT DECAY
    weight_decay_val = 1e-3
    
    debug_size = None
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop((240, 320), scale=(0.6, 1.0), ratio=(1.25, 1.42)),
        transforms.ColorJitter(0.4, 0.4, 0.4, 0.03),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.25),
    ])

    val_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
 
    train_dataset = Dataset("data/train.csv", "data/images_resized/train", transform=train_tf)
    val_dataset = Dataset("data/train.csv", "data/images_resized/train", transform=val_tf)

    train_idx, val_idx = spatial_split("data/train.csv", val_fraction=0.1,
                                   cell_deg=0.5, buffer_km=10)
    if debug_size is not None:
        n_val_debug = max(1, round(val_fraction * debug_size))
        n_train_debug = debug_size - n_val_debug
        train_idx = train_idx[:n_train_debug]
        val_idx = val_idx[:n_val_debug]

    train_set = Subset(train_dataset, train_idx)
    val_set = Subset(val_dataset, val_idx)
    print(f"Train: {len(train_set)} images, Validation: {len(val_set)} images")

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=8, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True, persistent_workers=True)

    model = build_model(6, dropout_layers, dropout_prob, last_dropout).to(device)

    optimizer = torch.optim.SGD(model.parameters(), lr=max_lr, momentum=momentum, weight_decay=weight_decay_val, nesterov=True)

    class_weights = torch.tensor([
        0.25,  # Ontario
        0.97,  # British Columbia
        1.23,  # Alberta
        1.87,  # Quebec
        2.11,  # Saskatchewan
        2.56   # Manitoba
    ]).to(device)
    
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr,
        epochs=nb_epoch,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
    )
    
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    best_val_acc = 0.0

    for i_epoch in range(nb_epoch):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        pbar = tqdm(train_loader, desc=f"Epoch {i_epoch + 1}/{nb_epoch}", leave=False)
        for X, y in pbar:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            y_hat = model(X)
            loss = criterion(y_hat, y)
            loss.backward()
            optimizer.step()

            # Mise à jour du learning rate
            scheduler.step()

            total_loss += loss.item() * y.size(0)
            correct += (y_hat.argmax(dim=1) == y).sum().item()
            total += y.size(0)

            # met à jour les chiffres affichés à droite de la barre
            pbar.set_postfix(loss=f"{total_loss / total:.4f}",
                            acc=f"{100 * correct / total:.1f}%")

        train_loss, train_acc = total_loss / total, 100 * correct / total
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)

        current_lr = optimizer.param_groups[0]["lr"] # Pour récup le learning rate de l'optimiseur

        tqdm.write(f"Epoch {i_epoch + 1}/{nb_epoch} | "
                f"train loss {train_loss:.4f} acc {train_acc:.2f}% | "
                f"val loss {val_loss:.4f} acc {val_acc:.2f}% | "
                f"LR {current_lr:.6f}")

        # On garde le meilleur modèle selon la validation
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "results/model.pt")