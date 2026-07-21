from sklearn.metrics import precision_recall_curve, auc, roc_auc_score
import torch

def compute_metrics(y_true, y_probs):
    # AUPRC 是不平衡数据集的金标准
    precision, recall, _ = precision_recall_curve(y_true, y_probs)
    auprc = auc(recall, precision)
    
    # ROC-AUC
    auroc = roc_auc_score(y_true, y_probs)
    
    return {"auprc": auprc, "auroc": auroc}