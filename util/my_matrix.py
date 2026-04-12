import os
import pickle as pickle
import random
import time
import argparse
import datetime

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from torch.autograd import Variable
from torch.multiprocessing import set_start_method   # 新增
from sklearn.metrics import roc_auc_score
from util.to_cuda import to_cuda

# Helper functions
def to_var(x, device):
    if x is None:
        return None
    if torch.cuda.is_available():
        x = x.to(device)
    return Variable(x)


def evaluate_new(validate_loader, model, criterion, progbar=None, setting={}, device="cuda"):

    mix_loss_meter  = 0.0
    img_loss_meter  = 0.0
    text_loss_meter = 0.0
    loss_total_samples   = 0

    model.eval()
    # print(f"[evaluate_new] model.training = {model.training}")
    val_loss = 0

    threshold = setting["thresh"]
    # THRESH = [threshold]
    if setting["is_use_bce"]:
        THRESH = [round(i * 0.05, 2) for i in range(21)]
    else:
        THRESH = [0.5]

    # 收集全部预测概率和标签（用于 AUC）
    y_prob_all, y_true_all = [], []

    # 总体混淆矩阵
    total_TP, total_TN, total_FP, total_FN = 0, 0, 0, 0

    # 单模态统计（仍按阈值列表，保持不变）
    img_correct  = [0] * len(THRESH)
    text_correct = [0] * len(THRESH)
    vgg_correct  = [0] * len(THRESH)
    ssim_correct = [0] * len(THRESH)

    y_GT_full = []
    results   = []

    tsnef = torch.zeros(1, 64, device=device)
    tsnei = torch.zeros(1, 64, device=device)
    tsnet = torch.zeros(1, 64, device=device)
    all_labels = torch.zeros(1, 1, device=device)
    img_preds  = [[] for _ in range(len(THRESH))]
    text_preds = [[] for _ in range(len(THRESH))]

    expert_mask_all = []

    for i, items in enumerate(validate_loader):

        hate_texts, non_hate_texts, others, clip_inputs, GT_path, flava_processed, sents_token = items
        flava_processed = to_cuda(flava_processed, device)
        hate_texts = to_cuda(hate_texts, device)
        non_hate_texts = to_cuda(non_hate_texts, device)
        others = to_cuda(others, device)
        clip_inputs = to_cuda(clip_inputs, device)
        sents_token = to_cuda(sents_token, device)

        input_ids_hate, attention_mask_hate, token_type_ids_hate = hate_texts
        input_ids_non_hate, attention_mask_non_hate, token_type_ids_non_hate = non_hate_texts
        clip_inputs_hate, clip_inputs_non_hate = clip_inputs
        image, image_aug, labels, category, sents = others
        
        (
            mix_output,  # 分类输出
            image_only_output,
            text_only_output,
            features,
            dispatch_vec, # 专家分配概率
            hate_select_class, # 观点选择类别
        ) = model(
            input_ids=(input_ids_hate, input_ids_non_hate),  # 文本的token id
            attention_mask=(attention_mask_hate, attention_mask_non_hate),  # 文本的attention mask
            token_type_ids=(token_type_ids_hate, token_type_ids_non_hate),  # 文本的token type id
            image=image,  # 一个batch的图像像素值，3*224*224
            clip_inputs=(clip_inputs_hate, clip_inputs_non_hate),
            flava_processed=flava_processed,
            return_features=True,
            sents_token=sents_token,
        )
        only_index = True
        if image_only_output is None or text_only_output is None:
            only_index = False

        # 收集概率和标签
        if setting["is_use_bce"]:
            y_prob_all.append(torch.sigmoid(mix_output).detach().cpu().numpy())
        else:
            y_prob_all.append(torch.softmax(mix_output, dim=1)[:, 1].detach().cpu().numpy())
        y_true_all.append(labels.cpu().numpy())

        # (
        #     final_feature_main_task,
        #     shared_image_feature,
        #     shared_text_feature,
        # ) = features if features
        # tsnef = torch.cat([tsnef, final_feature_main_task], 0)
        # tsnei = torch.cat([tsnei, shared_image_feature], 0)
        # tsnet = torch.cat([tsnet, shared_text_feature], 0)

        if setting["is_use_bce"]:
            labels = labels.float().unsqueeze(1)
        else:
            labels = labels.long().squeeze()

        # all_labels = torch.cat([all_labels, labels], 0)
        val_loss = criterion(mix_output, labels)
        val_img_loss = criterion(image_only_output, labels) if only_index else torch.tensor(0, device=device)
        val_text_loss = criterion(text_only_output, labels) if only_index else torch.tensor(0, device=device)

        batch_size = image.size(0)
        mix_loss_meter  += val_loss.item() * batch_size
        img_loss_meter  += val_img_loss.item() * batch_size
        text_loss_meter += val_text_loss.item() * batch_size
        loss_total_samples   += batch_size

        if progbar is not None:
            logs = [
                ("mix_loss", val_loss.item()),
                ("image_loss", val_img_loss.item()),
                ("text_loss", val_text_loss.item()),
            ]
            progbar.add(len(image), values=logs)

        # 根据损失类型决定激活方式
        if setting["is_use_bce"]:
            mix_output = torch.sigmoid(mix_output)
            if only_index:
                image_only_output = torch.sigmoid(image_only_output)
                text_only_output = torch.sigmoid(text_only_output)
        else:
            # 多类 logits -> 取正类概率
            mix_output = torch.softmax(mix_output, dim=1)[:, 1]
            if only_index:
                image_only_output = torch.softmax(image_only_output, dim=1)[:, 1]
                text_only_output = torch.softmax(text_only_output, dim=1)[:, 1]

        y_GT_batch = labels.int().cpu().numpy()
        y_GT_full.append(y_GT_batch)

        for thresh_idx, thresh in enumerate(THRESH):
            y_pred = (mix_output >= thresh).int().cpu().numpy()
            if only_index:
                y_pred_img  = (image_only_output >= thresh).int().cpu().numpy()
                y_pred_text = (text_only_output >= thresh).int().cpu().numpy()

                img_preds[thresh_idx].append(y_pred_img)
                text_preds[thresh_idx].append(y_pred_text)

            # 总体混淆矩阵
            total_TP += np.sum((y_pred == 1) & (y_GT_batch == 1))
            total_TN += np.sum((y_pred == 0) & (y_GT_batch == 0))
            total_FP += np.sum((y_pred == 1) & (y_GT_batch == 0))
            total_FN += np.sum((y_pred == 0) & (y_GT_batch == 1))

            # 单模态正确数
            if only_index:
                img_correct[thresh_idx]  += np.sum(y_pred_img  == y_GT_batch)
                text_correct[thresh_idx] += np.sum(y_pred_text == y_GT_batch)

            # 保存每条样本信息（仅阈值 0 时）
            if thresh_idx == 0:
                for idx in range(len(y_pred)):
                    results.append({
                        "dispatch_vec": dispatch_vec[idx].cpu().numpy().tolist() if dispatch_vec is not None else 0,
                        "image_no": i * len(y_pred) + idx,
                        "text": sents[idx],
                        "y_GT": int(y_GT_batch[idx]),
                        "y_pred": float(mix_output[idx].item()),
                        "y_pred_img":  float(image_only_output[idx].item() ) if only_index else 0.0,
                        "y_pred_text": float(text_only_output[idx].item()) if only_index else 0.0,
                        "hate_select_class": hate_select_class[idx].cpu().numpy().tolist() if hate_select_class is not None else 0,
                    })

    mix_loss_meter  /= loss_total_samples
    img_loss_meter  /= loss_total_samples
    text_loss_meter /= loss_total_samples

    # 计算总体指标
    eps = 1e-8
    precision = total_TP / (total_TP + total_FP + eps)
    recall    = total_TP / (total_TP + total_FN + eps)
    f1        = 2 * precision * recall / (precision + recall + eps)
    overall_metrics = (precision, recall, f1)

    # 计算 AUC
    y_prob_all = np.concatenate(y_prob_all)
    y_true_all = np.concatenate(y_true_all)
    try:
        val_auc = roc_auc_score(y_true_all, y_prob_all) * 100
    except ValueError:
        val_auc = float('nan')

    # 单模态准确率（按阈值列表）
    total_samples = len(y_true_all)
    if only_index:
        img_acc  = [c / total_samples for c in img_correct]
        text_acc = [c / total_samples for c in text_correct]


    # vgg / ssim 如需要同理
    val_acc_list = [(total_TP + total_TN) /
                    (total_TP + total_TN + total_FP + total_FN + 1e-8)]
    val_acc_list = [acc * 100 for acc in val_acc_list]
    
    best_idx = int(np.argmax(val_acc_list))
    best_img_acc  = img_acc[best_idx] if only_index else 0.0
    best_text_acc = text_acc[best_idx] if only_index else 0.0

    return (
        val_acc_list,                 # 占位 val_accuracy（不再区分阈值）
        overall_metrics,       # (precision, recall, f1)
        mix_loss_meter,
        ([best_img_acc], [best_text_acc], [0.0], [0.0]),  # 占位 vgg/ssim
        (img_preds, text_preds),
        np.concatenate(y_GT_full),
        val_auc,
        results,
    )