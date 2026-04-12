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
from torch.utils.data import DataLoader
from transformers import (BertTokenizer, ChineseCLIPImageProcessor, 
                          CLIPProcessor, AutoTokenizer, RobertaTokenizer,
                          FlavaProcessor)
from torch.multiprocessing import set_start_method   # 新增
from util import Progbar
from util.my_matrix import evaluate_new
import pytorch_warmup as warmup
from models.vimoe_v2 import Vimoe_V2
from models.idmoe import Idmoe
from sklearn.metrics import roc_auc_score
from data.data_management import DataManagement
from functools import partial
import json
from util.plot import plot_curves
import re
from util.to_cuda import to_cuda
import torch.distributed as dist   # 新增
from torch.nn.parallel import DistributedDataParallel as DDP   # 新增
from torch.utils.data.distributed import DistributedSampler   # 新增
import torch.nn.functional as F
from util.contrastive import info_nce_loss
from torchvision.transforms import functional as TF


# constants
stateful_metrics = [
    "L-RealTime",
    "lr",
    "APEXGT",
    "empty",
    "exclusion",
    "FW1",
    "QF",
    "QFGT",
    "QFR",
    "BK1",
    "FW",
    "BK",
    "FW1",
    "BK1",
    "LC",
    "Kind",
    "FAB1",
    "BAB1",
    "A",
    "AGT",
    "1",
    "2",
    "3",
    "4",
    "0",
    "gt",
    "pred",
    "RATE",
    "SSBK",
]

# Helper functions
def to_var(x):
    if x is None:
        return None
    if torch.cuda.is_available():
        x = x.to(args.device)
    return Variable(x)

def collate_fn_english(data,
                       token_uncased,
                       word_token_length,
                       clip_processor,
                       flava_processor):
    """
    data: List[ ((content, image, image_aug, label, 0, hate, non_hate), GT_path) ]
    image / image_aug 均为 PIL.Image
    """
    # 1. 拆开
    sents           = [i[0][0] for i in data]
    hate_content    = [i[0][5] for i in data]   # 
    non_hate_content= [i[0][6] for i in data]
    image_pil       = [i[0][1] for i in data]      # List[PIL.Image]
    image_aug_pil   = [i[0][2] for i in data]      # List[PIL.Image]
    labels          = [i[0][3] for i in data]
    category        = [0 for _ in data]
    GT_path         = [i[1] for i in data]

    # 2. 文本 tokenize（保持原逻辑）
    def tok(text_list):
        return token_uncased(
            text_list,
            truncation=True,
            padding='max_length',
            max_length=word_token_length,
            return_tensors='pt')

    token_data_hate       = tok(hate_content)
    token_data_non_hate   = tok(non_hate_content)
    token_sents             = tok(sents)

    input_ids_hate          = token_data_hate['input_ids']
    attention_mask_hate     = token_data_hate['attention_mask']
    token_type_ids_hate     = token_data_hate.get('token_type_ids')
    input_ids_non_hate      = token_data_non_hate['input_ids']
    attention_mask_non_hate = token_data_non_hate['attention_mask']
    token_type_ids_non_hate = token_data_non_hate.get('token_type_ids')
    input_ids_sents         = token_sents['input_ids']
    attention_mask_sents    = token_sents['attention_mask']
    token_type_ids_sents    = token_sents.get('token_type_ids')



    # 3. 图像 → processor 直接出 tensor
    if flava_processor is not None:
        flava_processed = flava_processor(
            images=image_pil,          # List[PIL.Image]
            text=sents,
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=77)
    else:
        flava_processed = None

    # 4. CLIP 输入（同样用 PIL）
    clip_inputs_hate = clip_processor(
        text=hate_content,
        images=image_pil,
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=77)

    clip_inputs_non_hate = clip_processor(
        text=non_hate_content,
        images=image_pil,
        return_tensors='pt',
        padding=True,
        truncation=True,
        max_length=77)

    # 5. 组装与原来一致的 tuple
    image_tensor = flava_processed.pixel_values if flava_processed is not None \
                   else torch.stack(image_pil)
    image_aug_tensor = torch.stack(image_aug_pil)
    labels   = torch.LongTensor(labels)
    category = torch.LongTensor(category)

    return (
        (input_ids_hate, attention_mask_hate, token_type_ids_hate),
        (input_ids_non_hate, attention_mask_non_hate, token_type_ids_non_hate),
        (image_tensor, image_aug_tensor, labels, category, sents),
        (clip_inputs_hate, clip_inputs_non_hate),
        GT_path,
        flava_processed,
        (input_ids_sents, attention_mask_sents, token_type_ids_sents),
    )

def load_model(model, load_path, strict=False):
    load_net = torch.load(load_path)
    model.load_state_dict(load_net, strict=strict)

def main(args):

    if args.model_parallel:
        # ------------------ DDP 初始化 ------------------
        dist.init_process_group(backend='nccl')        # 初始化
        local_rank = int(os.environ["LOCAL_RANK"])     # 当前 GPU 编号
        torch.cuda.set_device(local_rank)              # 绑定 GPU
        args.device = torch.device("cuda", local_rank)  # 覆盖原来的 device
        # ------------------------------------------------
    rank = dist.get_rank() if dist.is_initialized() else 0

    # parameter
    GT_size = args.img_size
    shuffle, num_workers = True, 4
    train_sampler = None
    word_token_length = 197
    image_token_length = 197
    if "roberta" in args.bert_path:
        token_uncased = RobertaTokenizer.from_pretrained(args.bert_path)
    elif "bert" in args.bert_path:
        token_uncased = BertTokenizer.from_pretrained(args.bert_path)
    else:
        raise ValueError("bert_path must contain 'roberta' or 'bert'")
    clip_processor = CLIPProcessor.from_pretrained(
        args.clip_path,
        do_rescale=False,          # 对 image_processor 生效
        do_resize=False            # 如果你也不想让它再 resize
    )
    if "flava" in args.img_encoding_path:
        flava_processor = FlavaProcessor.from_pretrained(args.img_encoding_path, do_rescale=False)
    else:
        flava_processor = None

    print(args)

    # ====================== Reproducibility ======================
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

    setting = {}
    setting["checkpoint_path"] = args.checkpoint
    if len(setting["checkpoint_path"]) != 0:
        print("loading checkpoint from {}".format(setting["checkpoint_path"]))
    setting["train_dataname"] = args.train_dataset
    setting["test_dataname"] = args.test_dataset
    setting["val_dataname"] = args.val_dataset
    setting["val"] = args.val
    setting["duplicate_fake_times"] = args.duplicate_fake_times
    setting["data_augment"] = False
    setting["is_use_bce"] = args.is_use_bce
    ######## ADDITIONAL FEATURES ###########
    setting["get_MLP_score"] = args.get_MLP_score
    setting["device"] = args.device
    custom_batch_size = args.batch_size
    custom_num_epochs = args.epochs
    
    # ====================== Data Preparation ======================
    train_dataset, val_dataset, test_dataset, train_loader, val_loader, test_loader = (
        None,
        None,
        None,
        None,
        None,
        None,
    )

    # train dataset
    print(f"Using {args.train_dataset} as training")
    train_dataset = DataManagement(
            is_train=True,
            root_path=args.data_root,
            dataset=setting["train_dataname"],
            image_size=GT_size,
            data_augment=setting["data_augment"],
            duplicate_fake_times=setting["duplicate_fake_times"],
        )
    val_dataset = DataManagement(
        is_train=False,
        root_path=args.data_root,
        dataset=setting["val_dataname"],
        image_size=GT_size,
        use_validset = "valid",)
    test_dataset = DataManagement(
        is_train=False,
        root_path=args.data_root,
        dataset=setting["test_dataname"],
        image_size=GT_size,)
    
    collate_fn = partial(
        collate_fn_english,
        token_uncased=token_uncased,
        word_token_length=word_token_length,
        clip_processor=clip_processor,
        flava_processor=flava_processor,
    )
    if args.model_parallel:
        train_sampler = DistributedSampler(train_dataset) if dist.is_initialized() else None
        val_sampler = DistributedSampler(val_dataset, shuffle=False) if dist.is_initialized() else None
        test_sampler = DistributedSampler(test_dataset, shuffle=False) if dist.is_initialized() else None
    train_loader = DataLoader(
            train_dataset,
            batch_size=custom_batch_size,
            shuffle=(train_sampler is None) if args.model_parallel else True,
            collate_fn=collate_fn,
            num_workers=num_workers,
            sampler=train_sampler if args.model_parallel else None,
            drop_last=True,
            pin_memory=True,
        )
    
    setting["thresh"] = train_dataset.thresh
    print(f"thresh:{setting['thresh']}")

    # val dataset
    print(f"Using {args.val_dataset} as validation")

    val_loader = DataLoader(
        val_dataset,
        batch_size=custom_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        sampler=val_sampler if args.model_parallel else None,
        drop_last=False,
        pin_memory=True,)
    
    # test dataset
    print(f"Using {args.test_dataset} as test")
    test_loader = DataLoader(
        test_dataset,
        batch_size=custom_batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=num_workers,
        sampler=test_sampler if args.model_parallel else None,
        drop_last=False,
        pin_memory=True,)
    
    # ====================== Model ======================
    print("building ViMoE V2 model")
    model = Idmoe(
        dataset=setting["train_dataname"],
        text_token_len=word_token_length,
        image_token_len=image_token_length,
        is_use_bce=setting["is_use_bce"],  # True
        batch_size=custom_batch_size,
        thresh=setting["thresh"],
        agr_threshold=args.agr_threshold,  # 0.3
        sem_threshold=args.sem_threshold,  # 0.3
        warmup_epochs=0,
        text_model_path=args.bert_path,
        clip_path=args.clip_path,
        img_encoding_path=args.img_encoding_path,
    )  # 初始化框架参数

    if len(setting["checkpoint_path"]) != 0:
        print("loading checkpoint: {}".format(setting["checkpoint_path"]))
        load_model(model, setting["checkpoint_path"])
    model = model.to(args.device)
    if args.model_parallel:
            model = DDP(model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=True)   # ← 加这一行
    model.train()

    
    # # # === 显式冻结encoder ===
    # for p in model.image_model.parameters():
    #     p.requires_grad_(False)
    # for p in model.text_model.parameters():
    #     p.requires_grad_(False)

    # 1. 先全部冻住
    # for p in model.clip.parameters():
    #     p.requires_grad_(False)

    # # 2. 再放开最后一层
    # # 2.1 视觉端
    # for block in model.clip.vision_model.encoder.layers[-1:]:
    #     for p in block.parameters():
    #         p.requires_grad_(True)

    # # 2.2 文本端
    # for block in model.clip.text_model.encoder.layers[-1:]:
    #     for p in block.parameters():
    #         p.requires_grad_(True)

    # ====================== Loss and Optimizer ======================
    
    optim_params_normal, optim_params_fast, optim_params_extremefast = [], [], []
    name_params_normal, name_params_fast, name_params_extremefast = [], [], []
    # 构造 extremefast 优化器参数
    if hasattr(model, 'interaction_module'):
        if args.model_parallel:
            threshold_params = [
                model.module.interaction_module.agr_threshold,
                model.module.interaction_module.sem_threshold,
            ]
        else:
            threshold_params = [
                model.interaction_module.agr_threshold,
                model.interaction_module.sem_threshold,
            ]

    for k, v in model.named_parameters():
        if v.requires_grad:
            if "text_model" in k or "image_model" in k:  # image_model: mae_vit_transformer_patch16, text_model: bert-base-uncased
                name_params_normal.append(k)
                optim_params_normal.append(v)
            elif "interaction" in k and id(v) not in {id(p) for p in threshold_params}:
                name_params_extremefast.append(k)
                optim_params_extremefast.append(v)
            else:
                name_params_fast.append(k)
                optim_params_fast.append(v)

    fine_tuning = args.finetune > 0
    print(f"THE CURRENT MODE FOR FINETUNING:{fine_tuning}")
# 构造优化器：只放 backbone_params（即全部 BERT 层）
    num_steps = int(len(train_loader) * custom_num_epochs * 1.1)
    optimizer_fast = torch.optim.AdamW(
        optim_params_fast,
        lr=2e-5 if not fine_tuning > 0 else 1e-5,
        betas=(0.9, 0.999),
        weight_decay=0.01,
    )
    optimizer_extremefast = None
    if len(optim_params_extremefast) > 0:
        optimizer_extremefast = torch.optim.AdamW(
            optim_params_extremefast,
            lr=args.int_lr if not fine_tuning else 1e-5,
            betas=(0.9, 0.999),
            weight_decay=0.01,
        )
    # optimizer = torch.optim.AdamW(
    #         optim_params_normal, lr=1e-5, betas=(0.9, 0.999), weight_decay=0.01
    #     )
    # scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_steps)  # 余弦退火学习率
    # warmup_scheduler = warmup.UntunedLinearWarmup(optimizer)
    # scheduler_fast = torch.optim.lr_scheduler.CosineAnnealingLR(
    #     optimizer_fast, T_max=num_steps
    # )
    # warmup_scheduler_fast = warmup.UntunedLinearWarmup(optimizer_fast)
    # scheduler_extremefast = torch.optim.lr_scheduler.CosineAnnealingLR(
    #     optimizer_extremefast, T_max=num_steps
    # )
    # warmup_scheduler_extremefast = warmup.UntunedLinearWarmup(optimizer_extremefast)
    # ============================不使用余弦退火============================
    optimizer = None
    scheduler = None
    if len(optim_params_normal) > 0:
        optimizer = torch.optim.AdamW(
                optim_params_normal, lr=1e-5, betas=(0.9, 0.999), weight_decay=0.01
            )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.1, patience=3, verbose=True
    )
    # 同理替换 scheduler_fast / scheduler_extremefast
    scheduler_fast = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer_fast, mode='min', factor=0.1, patience=3, verbose=True
    )
    scheduler_extremefast = None
    if len(optim_params_extremefast) > 0:
        scheduler_extremefast = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer_extremefast, mode='min', factor=0.1, patience=3, verbose=True
        )
    
    # ====================== Training ======================
    print("loader size " + str(len(train_loader)))
    best_validate_acc = 0.000

    best_val_loss = float('inf')   # 新增
    acc_no_improve = 0             # 新增
    loss_no_improve = 0            # 新增

    best_acc_so_far = 0.000
    best_img_acc = 0.000
    best_text_acc = 0.000
    best_epoch_record = 0
    global_step = 0

    best_f1           = 0.0
    patience          = 5
    no_improve        = 0
    test_losses        = []
    train_losses       = []      # 新增：保存每个 epoch 的训练 loss
    test_accs          = []      # 新增：保存每个 epoch 的测试 acc
    test_aucs          = []      # 新增：保存每个 epoch 的测试 auc

    # ====== 新增：AUC 早停专用变量 ======
    best_val_auc       = -np.inf
    val_auc_decline    = 0        # 连续下降计数器
    early_stop_flag    = False
    # ====================================

    # 用于保存最佳模型
    best_validate_dir = None

    print("training model")

    if setting["val"] != 0:
        custom_num_epochs = 1

    for epoch in range(custom_num_epochs):  # 50个epoch

        if args.model_parallel and train_sampler is not None:
            train_sampler.set_epoch(epoch)   # 保证各进程 shuffle 一致

        cost_vector = []
        acc_vector = []
        int_beta = args.int_beta

        # 新增：训练集 AUC 用
        y_prob_train, y_true_train = [], []
        model.train()
        if setting["val"] == 0:
            total = len(train_dataset)
            progbar = Progbar(total, width=10, stateful_metrics=stateful_metrics)
            times = []
            for i, items in enumerate(train_loader):

                with torch.enable_grad():
                    logs = []
                    """
                        (input_ids_hate, attention_mask_hate, token_type_ids_hate),
                        (input_ids_non_hate, attention_mask_non_hate, token_type_ids_non_hate),
                        (image, image_aug, labels, category, sents),
                        (clip_inputs_hate, clip_inputs_non_hate),
                        GT_path
                    """

                    # 转换到 CUDA
                    hate_texts, non_hate_texts, others, clip_inputs, GT_path, flava_processed = items
                    flava_processed = to_cuda(flava_processed, args.device)
                    hate_texts = to_cuda(hate_texts, args.device)
                    non_hate_texts = to_cuda(non_hate_texts, args.device)
                    others = to_cuda(others, args.device)
                    clip_inputs = to_cuda(clip_inputs, args.device)

                    input_ids_hate, attention_mask_hate, token_type_ids_hate = hate_texts
                    input_ids_non_hate, attention_mask_non_hate, token_type_ids_non_hate = non_hate_texts
                    clip_inputs_hate, clip_inputs_non_hate = clip_inputs
                    image, image_aug, labels, category, sents = others

                    (
                        mix_output,  # 分类输出
                        image_only_output,
                        text_only_output,
                        loss_int,  # 总损失
                        hate_select_label,
                    ) = model(
                        input_ids=(input_ids_hate, input_ids_non_hate),  # 文本的token id
                        attention_mask=(attention_mask_hate, attention_mask_non_hate),  # 文本的attention mask
                        token_type_ids=(token_type_ids_hate, token_type_ids_non_hate),  # 文本的token type id
                        image=image,  # 一个batch的图像像素值，3*224*224
                        clip_inputs=(clip_inputs_hate, clip_inputs_non_hate),
                        flava_processed=flava_processed
                    )
                    loss_int = loss_int.mean() if loss_int else 0
                    # 收集训练集预测
                    
                    if setting["is_use_bce"]:
                        prob_for_auc = torch.sigmoid(mix_output)
                    else:
                        prob_for_auc = torch.softmax(mix_output, dim=1)[:, 1]
                    y_prob_train.append(prob_for_auc.detach().cpu().numpy())
                    y_true_train.append(labels.cpu().numpy())

                    if setting["is_use_bce"]:
                        labels = labels.float().unsqueeze(1)
                        criterion = nn.BCEWithLogitsLoss(train_dataset.pos_weight).to(args.device)  # 用于平衡感数据集标签造成的不平衡
                    else:
                        labels = labels.long().squeeze()
                        criterion = nn.CrossEntropyLoss().to(args.device)

                    # =================== Loss Calculation ===================
                    ce_alpha = 1.0
                    single_alpha = 0
                    ce_text_alpha = 1.0
                    ce_image_alpha = 1.0
                    cl_temp = 1.0
                    # cl_weight = args.cl_weight
                    # if cl_weight > 0:
                    #     # 取融合特征做对比；labels 为 0/1
                    #     loss_cl = info_nce_loss(fused_feat, labels, temperature=cl_temp)
                    # else:
                    #     loss_cl = 0.0

                    if hate_select_label is not None:
                        hate_select_alpha = 0.1
                        loss_CE_hate_select = hate_select_alpha * criterion(hate_select_label, labels)
                    else:
                        hate_select_alpha = 0.0
                        loss_CE_hate_select = 0.0
                    loss_CE = criterion(mix_output, labels)
                    loss_CE_image = criterion(image_only_output, labels) if image_only_output is not None else 0
                    loss_CE_text = criterion(text_only_output, labels) if text_only_output is not None else 0
                    loss_single_modal = (ce_text_alpha*loss_CE_text + ce_image_alpha*loss_CE_image)
                    loss = ce_alpha*loss_CE + single_alpha*loss_single_modal + int_beta * loss_int + loss_CE_hate_select  # 总的损失

                    # =================== Backward ===================
                    global_step += 1
                    if optimizer:
                        optimizer.zero_grad()
                    optimizer_fast.zero_grad()
                    if optimizer_extremefast:
                        optimizer_extremefast.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)  # 梯度裁剪，防止梯度爆炸
                    if optimizer:
                        optimizer.step()
                    optimizer_fast.step()
                    if optimizer_extremefast:
                        optimizer_extremefast.step()
                    # # ====================================================

                    logs.append(("CE_loss", ce_alpha*loss_CE.item()))
                    if single_alpha > 0:
                        logs.append(("Image_loss", single_alpha*ce_image_alpha*loss_CE_image.item()))
                        logs.append(("Text_loss", single_alpha*ce_text_alpha*loss_CE_text.item()))
                    logs.append(("Int_loss", int_beta * loss_int.item() if loss_int != 0 else 0))
                    # if cl_weight>0:
                    #     logs.append(("CL_loss", cl_weight * loss_cl.item() if cl_weight > 0 else 0))
                    if hate_select_label is not None:
                        logs.append(("Hate_select_loss", loss_CE_hate_select.item()))
                    if not setting["is_use_bce"]:
                        probs = torch.softmax(mix_output, dim=1)
                        _, pred = torch.max(probs, 1)
                        accuracy = (labels == pred).float().mean()
                    else:
                        accuracy = (
                            (torch.sigmoid(mix_output).round_() == labels.round_())
                            .float()
                            .mean()
                        )

                    cost_vector.append(loss.item())
                    acc_vector.append(accuracy.item())
                    mean_cost, mean_acc = np.mean(cost_vector), np.mean(acc_vector)
                    logs.append(("mean_acc", mean_acc))
                    progbar.add(len(image), values=logs)

                    # # 更新 scheduler
                    # with warmup_scheduler.dampening():
                    #     scheduler.step()
                    # with warmup_scheduler_fast.dampening():
                    #     scheduler_fast.step()
                    # with warmup_scheduler_extremefast.dampening():
                    #     scheduler_extremefast.step()

            # 计算训练集 AUC
            y_prob_train = np.concatenate(y_prob_train)
            y_true_train = np.concatenate(y_true_train)
            try:
                train_auc = roc_auc_score(y_true_train, y_prob_train)
            except ValueError:
                train_auc = float('nan')

            if rank == 0:
                print(
                    "Epoch [%d/%d],  Loss: %.4f, Train_Acc: %.4f, Train_AUC: %.4f,  "
                    % (
                        epoch + 1,
                        custom_num_epochs,
                        np.mean(cost_vector),
                        np.mean(acc_vector),
                        train_auc,
                    )
                )
            train_losses.append(np.mean(cost_vector))   # 新增
            print("end training...")

        # ====================== Validation ======================
        early_stop = False
        if val_loader is not None:
            with torch.no_grad():
                total = len(val_dataset)
                progbar = Progbar(total, width=10, stateful_metrics=stateful_metrics)
                model.eval()
                print("begin validation...")
                (
                    val_acc_list,
                    overall_metrics,
                    val_loss,
                    single_items,
                    unimodal_preds,
                    y_GT,
                    val_auc,
                    _
                ) = evaluate_new(  # 这个要改
                    val_loader, model, criterion, progbar=progbar,
                    setting=setting, device=args.device
                )

                val_acc = max(val_acc_list)
                val_thresh = val_acc_list.index(val_acc)
                precision, recall, f1 = overall_metrics
                img_acc, text_acc, *_ = single_items
                img_acc = img_acc[val_thresh]
                text_acc = text_acc[val_thresh]
                if rank == 0:
                    print(
                        f"Epoch [{epoch+1}/{custom_num_epochs}], "
                        f"Val_Acc: {val_acc:.4f}, Val_AUC: {val_auc:.4f}, "
                        f"Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}"
                    )
                    print(
                        f"Single Modalities Accuracy: Img {img_acc} Text {text_acc}"
                    )

            # ====== AUC 早停：连续 3 次下降 ======
            if (val_auc+1e-3) < best_val_auc:          # 本次比历史最佳低
                val_auc_decline += 1
            else:                               # 刷新最佳
                best_val_auc = val_auc
                val_auc_decline = 0             # 重置计数器

            if val_auc_decline >= 5:            # 连续 5 次下降
                if rank == 0:
                    print(f"[EarlyStop] Val-AUC dropped for 5 consecutive epochs at epoch {epoch+1}")
                early_stop = True                           # 立即跳出 epoch 循环
            # =====================================
        if val_loader is not None and val_loss is not None:
            if scheduler:
                scheduler.step(val_loss)
            scheduler_fast.step(val_loss)
            if scheduler_extremefast:
                scheduler_extremefast.step(val_loss)

        # ====================== test ======================
        with torch.no_grad():
            total = len(test_dataset)
            progbar = Progbar(total, width=10, stateful_metrics=stateful_metrics)
            model.eval()
            print("begin evaluate...")
            (
                validate_acc_list,        # 这里仍保留阈值列表
                overall_metrics,          # 总体 (precision, recall, f1)
                test_loss,
                single_items,
                unimodal_preds,
                y_GT,
                test_auc,                  # 新增 AUC
                results # 专家分配概率
            ) = evaluate_new(
                test_loader, model, criterion, progbar=progbar, setting=setting, device=args.device
            )

            expert_prob_path = os.path.join(
                args.output_file,
                f"results_{args.device}.json"
            )
            os.makedirs(args.output_file, exist_ok=True)
            with open(expert_prob_path,"w",encoding="utf-8") as f:
                f.write(f"epoch: {epoch+1}\n")
                for row in results:
                    json.dump(row,f,ensure_ascii=False)
                    f.write("\n")

            # 取最优阈值
            validate_acc = max(validate_acc_list)
            test_thresh = validate_acc_list.index(validate_acc)

            # 解包总体指标
            precision, recall, f1 = overall_metrics

            # 单模态准确率
            img_correct, text_correct, vgg_correct, ssim_correct = single_items
            img_acc, text_acc, vgg_acc, ssim_acc = (
                img_correct[test_thresh],
                text_correct[test_thresh],
                vgg_correct[test_thresh],
                ssim_correct[test_thresh],
            )

            # 更新最佳指标
            if validate_acc > best_acc_so_far:
                best_acc_so_far = validate_acc
                best_metrics = {
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "auc": test_auc,
                    "thresh_idx": test_thresh,
                }
                best_epoch_record = epoch + 1

            # 打印结果
            if rank == 0:
                print(
                    "Epoch [%d/%d],  Test_Acc: %.4f, Test_AUC: %.4f, Precision: %.4f, Recall: %.4f, F1: %.4f"
                    % (
                        epoch + 1,
                        custom_num_epochs,
                        validate_acc,
                        test_auc,
                        precision,
                        recall,
                        f1,
                    )
                )
                print(
                    f"Single Modalities Accuracy: Img {img_acc} Text {text_acc}"
                )
            print("end evaluate...")
            print(args)
            test_losses.append(test_loss)
            # 新增：收集画图用的 acc / auc
            test_accs.append(validate_acc)
            test_aucs.append(test_auc)

            # 1. 周期性保存
            state_dict = model.state_dict()
            if args.model_parallel:
                state_dict = model.module.state_dict()
            if setting["val"] == 0:
                save_flag = (epoch + 1) % 10 == 0 or (epoch + 1 > custom_num_epochs - 1)
                if save_flag:
                    os.makedirs(args.output_file, exist_ok=True)
                    ckpt_path = f"./checkpoints/{setting['train_dataname']}/{datetime.datetime.now().month}{datetime.datetime.now().day}_{args.device}.pkl"
                    if rank ==0:
                        torch.save(state_dict, ckpt_path)
                        print("Periodic model saved at {}".format(ckpt_path))

            # 2. 最佳模型保存：只要精度创新高就存
            if validate_acc > best_validate_acc and setting["val"] == 0:
                best_validate_acc = validate_acc
                best_validate_dir = f"./checkpoints/{setting['train_dataname']}/{args.device}_bestmodel.pkl"
                os.makedirs(os.path.dirname(best_validate_dir), exist_ok=True)
                if rank ==0:
                    torch.save(state_dict, best_validate_dir)
                    print("Best model updated at {}".format(best_validate_dir))

        # ========== 每个 epoch 画一次 loss 曲线 ==========
        if rank == 0:
            plot_curves(epoch, train_losses, test_losses, test_accs, test_aucs,
                args.output_file, args.device)

        if early_stop:
            break
    if rank == 0:
        with open(f"./{args.output_file}/results-{args.train_dataset}.log", "a") as f:
            if setting["val"] == 0:
                f.write(
                    f"==================== {args.device}_{datetime.datetime.now()} ===================\n\n"
                )
                f.write(f"test_acc: {best_acc_so_far}\n")
                f.write(f"Overall metrics: {best_metrics}\n")
                f.write(f"Model checkpoint: {best_validate_dir}\n")
                f.write(f"args: {args}\n\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-output_file", type=str, default="./output/fhm_intent", help="")
    parser.add_argument("-bert_path", type=str, default="../models/roberta-base", help="")
    parser.add_argument("-img_encoding_path", type=str, default="../models/flava-full", help="")
    parser.add_argument("-clip_path", type=str, default="../models/clip-vit-base-patch16", help="")
    parser.add_argument("-data_root", type=str, default="./dataset/FHM", help="")
    parser.add_argument("-train_dataset", type=str, default="fhm_intent", help="")
    parser.add_argument("-test_dataset", type=str, default="fhm_intent", help="")
    parser.add_argument("-val_dataset", type=str, default="fhm_intent", help="val dataset name")
    parser.add_argument("-checkpoint", type=str, default="", help="")
    parser.add_argument("-device", type=str, default="cuda:0", help="cuda device")
    parser.add_argument("-finetune", type=int, default=0, help="")
    parser.add_argument("-val", type=int, default=0, help="")
    parser.add_argument("-duplicate_fake_times", type=int, default=0, help="")
    parser.add_argument("-batch_size", type=int, default=36, help="")
    parser.add_argument("-epochs", type=int, default=15, help="")
    parser.add_argument("-hidden_dim", type=int, default=512, help="")
    parser.add_argument("-embed_dim", type=int, default=32, help="")
    parser.add_argument("-vocab_size", type=int, default=25, help="")
    parser.add_argument("-img_size", type=int, default=224, help="")
    parser.add_argument("-text_only", type=bool, default=False, help="")
    parser.add_argument("-get_MLP_score", type=int, default=0, help="")
    parser.add_argument("-int_lr", type=float, default=5e-6, help="")
    parser.add_argument("-int_beta", type=float, default=0.1, help="")
    parser.add_argument("-agr_threshold", type=float, default=0.3, help="")
    parser.add_argument("-sem_threshold", type=float, default=0.3, help="")
    parser.add_argument("-note", type=str, default="train", help="")
    parser.add_argument("-model_parallel", type=bool, default=False, help="")
    parser.add_argument("-is_use_bce", type=bool, default=False, help="")
    parser.add_argument("-cl_weight", type=float, default=0,
                        help="weight for batch-wise contrastive loss")
    args = parser.parse_args()
    if args.get_MLP_score > 0 and args.val == 0:
        args.val = 1

    main(args)