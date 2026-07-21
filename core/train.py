import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
import math
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, accuracy_score, precision_score, recall_score, f1_score

from core.dataset_v5 import NanosncDataset
from core.model_v4 import NanosncMIL

def get_lr_multiplier(step, train_loader_len, warmup_epochs=5, target_decay_epochs=50, min_lr_ratio=1e-3):
    current_epoch = step / train_loader_len
    warmup_steps = warmup_epochs * train_loader_len
    decay_steps = (target_decay_epochs - warmup_epochs) * train_loader_len
    total_decay_steps = target_decay_epochs * train_loader_len
    
    if step < warmup_steps:
        return float(step) / float(max(1, warmup_steps))
    elif step < total_decay_steps:
        progress = float(step - warmup_steps) / float(max(1, decay_steps))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        return min_lr_ratio

def get_optimal_metrics(labels, probs):
    if len(np.unique(labels)) <= 1:
        return 0.5, 0.0, 0.0, 0.0, 0.0
        
    precision, recall, thresholds = precision_recall_curve(labels, probs)
    
    f1_scores = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-8)
    
    if len(f1_scores) == 0:
        return 0.5, 0.0, 0.0, 0.0, 0.0
        
    best_idx = np.argmax(f1_scores)
    best_thresh = thresholds[best_idx]
    
    preds = (np.array(probs) >= best_thresh).astype(int)
    acc = accuracy_score(labels, preds)
    pre = precision_score(labels, preds, zero_division=0)
    rec = recall_score(labels, preds, zero_division=0)
    f1 = f1_score(labels, preds, zero_division=0)
    
    return best_thresh, acc, pre, rec, f1

def start_training(config, output_dir, seed=42, out_label=None, early_stop=False, patience=15):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device(config['train']['device'])
    
    train_dataset = NanosncDataset(config, set_type='Train')
    val_dataset = NanosncDataset(config, set_type='Val')
    
    train_loader = DataLoader(train_dataset, batch_size=config['train']['batch_size'], shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=config['train']['batch_size'], shuffle=False, num_workers=4)
    
    model = NanosncMIL(config).to(device)
    
    pos_weight = torch.tensor([config['train']['pos_weight']]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    
    base_lr = config['train']['learning_rate']
    min_lr = config['train'].get('min_lr', 1e-5)
    min_lr_ratio = min_lr / base_lr
    optimizer = optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)
    
    epochs = config['train']['epochs'] 
    warmup_epochs = config['train'].get('warmup_epochs', 5)
    
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: get_lr_multiplier(
            step=step, 
            train_loader_len=len(train_loader), 
            warmup_epochs=warmup_epochs, 
            target_decay_epochs=50, 
            min_lr_ratio=min_lr_ratio
        )
    )
    
    best_val_auroc = 0.0
    best_val_auprc = 0.0
    
    patience_counter = 0
    best_es_metric = 0.0
    
    csv_metrics = []
    
    print("="*85)
    print("STARTING TRAINING (V9 - EARLY STOPPING ENABLED)")
    print("="*85)
    if early_stop:
        print(f">>> Early Stopping is ON. Monitoring Val AUPRC with patience = {patience}")
    
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        train_labels = []
        train_preds = []
        
        print(f"\n[Epoch {epoch}/{epochs}]")
        print(f"  [Train Phase] Starting epoch with {len(train_loader)} batches...")
        
        for batch_idx, (reads, labels, mask, _) in enumerate(train_loader):
            reads, labels, mask = reads.to(device), labels.to(device), mask.to(device)
            
            optimizer.zero_grad()
            logits = model(reads, mask)
            loss = criterion(logits, labels.squeeze(-1))
            loss.backward()
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            train_preds.extend(probs)
            train_labels.extend(labels.cpu().numpy())
            
            if (batch_idx + 1) % max(1, len(train_loader)//5) == 0 or (batch_idx + 1) == len(train_loader):
                progress = int(100. * (batch_idx + 1) / len(train_loader))
                avg_loss = total_loss / (batch_idx + 1)
                print(f"    - Training Progress: {progress:3d}% ({batch_idx + 1}/{len(train_loader)}) | Avg Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")
        
        train_loss = total_loss / len(train_loader)
        try:
            train_auroc = roc_auc_score(train_labels, train_preds)
            train_auprc = average_precision_score(train_labels, train_preds)
        except ValueError:
            train_auroc, train_auprc = 0.0, 0.0
            
        train_thresh, train_acc, train_pre, train_rec, train_f1 = get_optimal_metrics(train_labels, train_preds)
        
        model.eval()
        val_loss = 0
        val_labels = []
        val_preds = []
        with torch.no_grad():
            for reads, labels, mask, _ in val_loader:
                reads, labels, mask = reads.to(device), labels.to(device), mask.to(device)
                logits = model(reads, mask)
                loss = criterion(logits, labels.squeeze(-1))
                val_loss += loss.item()
                
                probs = torch.sigmoid(logits).cpu().numpy()
                val_preds.extend(probs)
                val_labels.extend(labels.cpu().numpy())
        
        val_loss /= len(val_loader)
        try:
            val_auroc = roc_auc_score(val_labels, val_preds)
            val_auprc = average_precision_score(val_labels, val_preds)
        except ValueError:
            val_auroc, val_auprc = 0.0, 0.0
            
        val_thresh, val_acc, val_pre, val_rec, val_f1 = get_optimal_metrics(val_labels, val_preds)
        
        print(f"  [Summary - Train] Loss: {train_loss:.4f} | AUROC: {train_auroc:.4f} | AUPRC: {train_auprc:.4f}")
        print(f"                    Opt-Thresh: {train_thresh:.4f} | Acc: {train_acc:.4f} | Pre: {train_pre:.4f} | Rec: {train_rec:.4f} | F1: {train_f1:.4f}")
        print(f"  [Summary - Val  ] Loss: {val_loss:.4f} | AUROC: {val_auroc:.4f} | AUPRC: {val_auprc:.4f}")
        print(f"                    Opt-Thresh: {val_thresh:.4f} | Acc: {val_acc:.4f} | Pre: {val_pre:.4f} | Rec: {val_rec:.4f} | F1: {val_f1:.4f}")
        
        if out_label is not None:
            csv_metrics.append({
                'epoch': epoch,
                'train_loss': train_loss, 'train_auroc': train_auroc, 'train_auprc': train_auprc,
                'train_thresh': train_thresh, 'train_acc': train_acc, 'train_pre': train_pre, 'train_rec': train_rec, 'train_f1': train_f1,
                'val_loss': val_loss, 'val_auroc': val_auroc, 'val_auprc': val_auprc,
                'val_thresh': val_thresh, 'val_acc': val_acc, 'val_pre': val_pre, 'val_rec': val_rec, 'val_f1': val_f1
            })
        
        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            torch.save(model.state_dict(), os.path.join(output_dir, 'best_auroc_model.pt'))
            print("  *** New Best Validation AUROC! Model saved. ***")
            
        if val_auprc > best_val_auprc:
            best_val_auprc = val_auprc
            torch.save(model.state_dict(), os.path.join(output_dir, 'best_auprc_model.pt'))
            print("  *** New Best Validation AUPRC! Model saved. ***")
            
        if early_stop:
            if val_auprc > best_es_metric:
                best_es_metric = val_auprc
                patience_counter = 0
            else:
                patience_counter += 1
                print(f"  [Early Stop] Patience Counter: {patience_counter}/{patience} (Best AUPRC: {best_es_metric:.4f})")
                if patience_counter >= patience:
                    print(f"\n>>> Early Stopping Triggered! Training halted at epoch {epoch} to prevent overfitting.")
                    break
            
    if out_label is not None:
        df_metrics = pd.DataFrame(csv_metrics)
        out_dir_path = os.path.dirname(os.path.abspath(out_label))
        if out_dir_path:
            os.makedirs(out_dir_path, exist_ok=True)
        df_metrics.to_csv(out_label, index=False)
        print(f"\n  [Log Saved] Detailed metrics saved to: {out_label}")
            
    print("\n>>> Training Execution Completed.")