# vimoe_pl_module.py
import torch, torch.nn as nn, torch.nn.functional as F, numpy as np
import pytorch_lightning as pl
# from sklearn.metrics import classification_report, roc_auc_score
from util.my_matrix import evaluate_new  
from util.contrastive import info_nce_loss
from util.plot import plot_curves
import os, datetime

class ViMoE_Lightning(pl.LightningModule):
    def __init__(self, model, args, train_loader, val_loader, test_loader):
        super().__init__()
        self.model      = model
        self.args       = args
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.test_loader  = test_loader
        self.criterion = nn.BCEWithLogitsLoss(pos_weight=train_loader.dataset.pos_weight) \
                         if args.is_use_bce else nn.CrossEntropyLoss()


        self.save_hyperparameters(ignore=['model', 'train_loader', 'val_loader', 'test_loader'])


        self.best_val_acc = 0.0
        self.best_val_auc = -np.inf
        self.best_test_acc = 0.0
        self.best_metrics  = {}


        self.train_losses, self.val_losses = [], []
        self.val_accs,  self.val_aucs  = [], []
        self.test_accs, self.test_aucs = [], [] 
        self._train_loss_batch = []


        self.text_model_frozen = False
        self.image_model_frozen = False

        self.expert_mask_list = []
    def training_step(self, batch, idx):

        items = batch
        hate_texts, non_hate_texts, others, clip_inputs, _, flava_processed, sents_token = items
        # print("hate_text shape", hate_texts[0].shape)
        # print("image shape",     others[0].shape)
        flava_processed = self._to_dev(flava_processed)
        hate_texts   = self._to_dev(hate_texts)
        non_hate_texts = self._to_dev(non_hate_texts)
        others       = self._to_dev(others)
        clip_inputs  = self._to_dev(clip_inputs)
        sents_token = self._to_dev(sents_token)

        input_ids_hate, attention_mask_hate, token_type_ids_hate = hate_texts
        input_ids_non_hate, attention_mask_non_hate, token_type_ids_non_hate = non_hate_texts
        clip_inputs_hate, clip_inputs_non_hate = clip_inputs
        image, image_aug, labels, category, sents = others

        # forward
        (mix_output, image_only_output, text_only_output,
         loss_int, hate_select_label) = self.model(
            input_ids=(input_ids_hate, input_ids_non_hate),
            attention_mask=(attention_mask_hate, attention_mask_non_hate),
            token_type_ids=(token_type_ids_hate, token_type_ids_non_hate),
            image=image,
            clip_inputs=(clip_inputs_hate, clip_inputs_non_hate),
            flava_processed=flava_processed,
            true_labels = labels,
            sents_token = sents_token,
        )
        loss_int = loss_int.mean() if loss_int else 0.0

        # loss
        if self.args.is_use_bce:
            labels = labels.float().unsqueeze(1)
        else:
            labels = labels.long().squeeze()

        ce_alpha, single_alpha = 1.0, 0.0
        ce_text_alpha = ce_image_alpha = 1.0
        # cl_weight = self.args.cl_weight
        # loss_cl = info_nce_loss(fused_feat, labels, temperature=1.0) if cl_weight > 0 else 0.0

        loss_CE       = self.criterion(mix_output, labels)
        if image_only_output is not None and text_only_output is not None:
            loss_CE_image = self.criterion(image_only_output, labels)
            loss_CE_text  = self.criterion(text_only_output, labels)
        else:
            loss_CE_image = loss_CE_text = 0
        loss_single   = ce_text_alpha*loss_CE_text + ce_image_alpha*loss_CE_image
        hate_select_alpha = 0.5
        if hate_select_label is not None:
            loss_CE_hate_select = hate_select_alpha * self.criterion(hate_select_label, labels)
        else:
            loss_CE_hate_select = 0
        loss = (ce_alpha*loss_CE + single_alpha*loss_single +
                self.args.int_beta*loss_int + loss_CE_hate_select)

        # log
        if self.args.is_use_bce:
            prob = torch.sigmoid(mix_output)
            acc = (prob.round() == labels.round()).float().mean() * 100
        else:
            acc = (mix_output.argmax(1) == labels).float().mean() * 100
        self.log('train_loss', loss, prog_bar=True)
        self.log('balance_loss', self.args.int_beta*loss_int, prog_bar=True)
        self.log('hate_select_loss', loss_CE_hate_select, prog_bar=True)
        self.log('train_acc',  acc, prog_bar=True)
        self._train_loss_batch.append(loss.detach())

        return loss


    # def on_after_backward(self):
    #     print("on_after_backward", self.global_step)


    def validation_step(self, batch, idx):

        pass

    def on_train_epoch_end(self):

        if self.current_epoch == 3 and not self.text_model_frozen:
            # print("[INFO] Freezing text_model parameters at epoch 1.")
            # for param in self.model.text_model.parameters():
            #     param.requires_grad = False
            for param in self.model.text_model.parameters():
                param.requires_grad = False
            self.text_model_frozen = True
        # # if self.current_epoch == 10 and not self.image_model_frozen:
        # #     print("[INFO] Freezing image_model parameters at epoch 1.")
        # #     for param in self.model.image_model.parameters():
        # #         param.requires_grad = False
        # #     self.image_model_frozen = True

        if self._train_loss_batch:
            avg = torch.stack(self._train_loss_batch).mean().item()
            self.train_losses.append(avg)
            self._train_loss_batch.clear()
        self._plot_curves()

    def on_validation_epoch_end(self):
        if self.trainer.sanity_checking: 
            return
        val_loader = self.val_loader
        setting = {'is_use_bce': self.args.is_use_bce, 'thresh': self.train_loader.dataset.thresh}
        (val_acc_list, overall_metrics, val_loss,
         single_items, _, _, val_auc, _) = evaluate_new(
            val_loader, self.model, self.criterion, setting=setting, device=self.device)

        val_acc = max(val_acc_list)
        precision, recall, f1 = overall_metrics
        self.log('val_loss', val_loss, sync_dist=True)
        self.log('val_acc',  val_acc, sync_dist=True)
        self.log('val_auc',  val_auc, sync_dist=True)

        if val_auc > self.best_val_auc:
            self.best_val_auc = val_auc
        if val_acc > self.best_val_acc:
            self.best_val_acc = val_acc

        self.val_losses.append(val_loss)
        self.val_accs.append(val_acc)  
        self.val_aucs.append(val_auc)  

        # ----------- 新增：同步跑测试集 -----------
        test_loader = self.test_loader
        (test_acc_list, test_metrics, test_loss,
        _, _, _, test_auc, _) = evaluate_new(
            test_loader, self.model, self.criterion, setting=setting, device=self.device)

        test_acc = max(test_acc_list)

        self.test_accs.append(max(test_acc_list))
        self.test_aucs.append(test_auc)

    def _plot_curves(self):
        import matplotlib.pyplot as plt
        import os
        n = len(self.val_losses)
        if n == 0:
            return
        epochs = range(1, n + 1)

        plt.figure(figsize=(15, 5))

        # loss
        plt.subplot(1, 3, 1)
        plt.plot(epochs, self.train_losses[:n], label='Train loss')
        plt.plot(epochs, self.val_losses,      label='Val loss')
        plt.title('Loss'); plt.legend(); plt.grid()

        # ACC
        plt.subplot(1, 3, 2)
        plt.plot(epochs, self.val_accs,  label='Val ACC')
        plt.plot(epochs, self.test_accs, label='Test ACC')
        plt.title('Accuracy'); plt.legend(); plt.grid()

        # AUC
        plt.subplot(1, 3, 3)
        plt.plot(epochs, self.val_aucs,  label='Val AUC')
        plt.plot(epochs, self.test_aucs, label='Test AUC')
        plt.title('AUC'); plt.legend(); plt.grid()

        # 保存
        fig_path = os.path.join(self.args.output_file, f'curve_{self.args.device}.png')
        os.makedirs(self.args.output_file, exist_ok=True)
        plt.tight_layout()
        plt.savefig(fig_path)
        plt.close()
        print(f"[Epoch {n}] 实时曲线已保存 -> {fig_path}")


    def test_step(self, batch, idx):
        self.model.is_last_epoch = True



    def on_fit_end(self):
        import matplotlib.pyplot as plt
        import os

        n = len(self.val_losses) 
        if n == 0:
            print("[FIT-END] 无验证数据，跳过最终汇总图")
            return

        epochs = range(1, n + 1)

        plt.figure(figsize=(15, 5))

        plt.subplot(1, 3, 1)
        plt.plot(epochs, self.train_losses[:n], label='Train loss')
        plt.plot(epochs, self.val_losses,      label='Val loss')
        plt.title('Loss'); plt.legend(); plt.grid()

        plt.subplot(1, 3, 2)
        plt.plot(epochs, self.val_accs,  label='Val ACC')
        plt.plot(epochs, self.test_accs[:n], label='Test ACC')
        plt.title('Accuracy'); plt.legend(); plt.grid()

        plt.subplot(1, 3, 3)
        plt.plot(epochs, self.val_aucs,  label='Val AUC')
        plt.plot(epochs, self.test_aucs[:n], label='Test AUC')
        plt.title('AUC'); plt.legend(); plt.grid()

        fig_path = os.path.join(self.args.output_file, f'curve_{self.args.device}.png')
        os.makedirs(self.args.output_file, exist_ok=True)
        plt.tight_layout()
        plt.savefig(fig_path)
        plt.close()
        print(f"[FIT-END] 汇总曲线已保存 -> {fig_path}")

    def on_test_epoch_end(self):
        test_loader = self.test_loader
        setting = {'is_use_bce': self.args.is_use_bce, 'thresh': self.train_loader.dataset.thresh}
        (acc_list, overall_metrics, test_loss,
         single_items, _, y_GT, test_auc, results) = evaluate_new(
            test_loader, self.model, self.criterion, setting=setting, device=self.device)

        sums = [0] * len(results[0]["dispatch_vec"])
        prob_sum = [0] * len(results[0]["dispatch_vec"])
        print("测试集数量：", len(results))
        expert_mask_list = []
        hate_select_pred_num = 0
        hate_select_pred_equal = 0
        for result in results:
            hate_select_class = result["hate_select_class"]
            if hate_select_class[0] > hate_select_class[1]:
                hate_select_pred = 0
            else:
                hate_select_pred = 1
            if result["y_pred"] > 0.5:
                hate_pred = 1
            else:
                hate_pred = 0
            if hate_select_pred == hate_pred:
                hate_select_pred_equal += 1
            if hate_select_pred == result["y_GT"]:  # 不应该是gt，而是最终的pred
                hate_select_pred_num += 1
            
            expert_mask = result["dispatch_vec"]
            expert_mask_list.append(expert_mask)
            for i in range(len(expert_mask)):
                if expert_mask[i] > 0:
                    sums[i] += 1
                else:
                    sums[i] += 0
                if expert_mask[i] > 0:
                    prob_sum[i] += expert_mask[i]
        print("============测试集hate_select跟随pred的准确率==========")
        print(hate_select_pred_equal / len(results))
        print("======= 测试集专家出现次数 =======")
        print(sums)
        print("======= 测试集专家分配概率 =======")
        for i in range(len(prob_sum)):
            if sums[i] > 0:
                prob_sum[i] /= sums[i]
            else:
                prob_sum[i]=0
            print(f"专家 {i} 分配概率: {prob_sum[i]:.4f}")


        test_acc = max(acc_list)
        precision, recall, f1 = overall_metrics
        self.log('test_acc',  test_acc, sync_dist=True)
        self.log('test_auc',  test_auc, sync_dist=True)
        self.log('test_f1',   f1,       sync_dist=True)
        device_id = self.args.device[0] if self.args.device else -1
        device_tensor = torch.tensor(device_id, dtype=torch.int)
        self.log('cuda_device', device_tensor, sync_dist=True)

        # 保存专家分配结果
        os.makedirs(self.args.output_file, exist_ok=True)
        expert_prob_path = os.path.join(self.args.output_file, f'results_{self.device}.json')
        with open(expert_prob_path, 'w', encoding='utf-8') as f:
            f.write(f'epoch: {self.current_epoch}\n')
            for row in results:
                import json
                json.dump(row, f, ensure_ascii=False)
                f.write('\n')

        self.best_test_acc = max(self.best_test_acc, test_acc)
        self.best_metrics  = {'precision': precision, 'recall': recall,
                              'f1': f1, 'auc': test_auc, 'best_test_acc': self.best_test_acc}

    # ---------------- 优化器 ----------------
    def configure_optimizers(self):

        params = list(filter(lambda p: p.requires_grad, self.model.parameters()))
        print(f"rank {self.global_rank} 可训练参数: {len(params)}")
        assert len(params) > 0, "空参数组！"

        # # 所有可训练参数放一起，统一 2e-5
        # optimizer = torch.optim.AdamW(
        #     filter(lambda p: p.requires_grad, self.model.parameters()),
        #     lr=1e-5,
        #     weight_decay=0.01
        # )
        # scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        #     optimizer, mode='min', factor=0.7, patience=2, verbose=True)

        # return {
        #     "optimizer": optimizer,
        #     "lr_scheduler": {
        #         "scheduler": scheduler,
        #         "monitor": "val_loss",
        #         "interval": "epoch"
        #     }
        # }

        # return torch.optim.AdamW(
        #    params,
        #     lr=2e-5,
        #     # weight_decay=0.01
        #     )

        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=1e-5,
            weight_decay=0.01
        )

        # ✅ 余弦退火（适合15个epoch）
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.args.epochs,  # 15
            eta_min=1e-6
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch"
            }
        }
    
    # ---------------- 辅助 ----------------
    def _to_dev(self, x):
        if isinstance(x, (list, tuple)):
            return [self._to_dev(i) for i in x]
        if isinstance(x, dict):
            return {k: self._to_dev(v) for k, v in x.items()}
        return x.to(self.device) if torch.is_tensor(x) else x

    # 如果您想用手动 checkpoint 保存，可保留
    # def on_save_checkpoint(self, checkpoint):
    #     torch.save(self.model.state_dict(), 'best_pt.ckpt')