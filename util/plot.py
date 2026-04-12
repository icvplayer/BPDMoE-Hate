import os
import matplotlib.pyplot as plt

def plot_curves(epoch, train_losses, test_losses, test_accs, test_aucs, out_dir, device):
    """画四张图：训练损失、测试损失、ACC、AUC"""
    epochs = range(1, epoch + 2)

    # 1. 训练损失
    plt.figure()
    plt.plot(epochs,
             [l.cpu().item() if hasattr(l, 'cpu') else l for l in train_losses],
             'b')
    plt.title(f'Train Loss (Epoch {epoch + 1})')
    plt.xlabel('Epoch'); plt.ylabel('Loss')
    plt.savefig(os.path.join(out_dir, f'train_loss_curve_{device}.png'))
    plt.close()

    # 2. 测试损失
    plt.figure()
    plt.plot(epochs,
             [l.cpu().item() if hasattr(l, 'cpu') else l for l in test_losses],
             'r')
    plt.title(f'Test Loss (Epoch {epoch + 1})')
    plt.xlabel('Epoch'); plt.ylabel('Loss')
    plt.savefig(os.path.join(out_dir, f'test_loss_curve_{device}.png'))
    plt.close()

    # 3. ACC-AUC 曲线保持不变
    plt.figure()
    plt.plot(epochs,
             [a.cpu().item() if hasattr(a, 'cpu') else a for a in test_accs],
             'g', label='Test ACC')
    plt.plot(epochs,
             [auc.cpu().item() if hasattr(auc, 'cpu') else auc for auc in test_aucs],
             'm', label='Test AUC')
    plt.title(f'ACC & AUC (Epoch {epoch + 1})')
    plt.xlabel('Epoch'); plt.ylabel('Score'); plt.legend()
    plt.savefig(os.path.join(out_dir, f'acc_auc_curve_{device}.png'))
    plt.close()