import os, argparse, datetime, json
import pytorch_lightning as pl
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.callbacks import ModelCheckpoint, RichProgressBar, EarlyStopping
from vimoe_pl_module import ViMoE_Lightning
from train_vimoe import (DataManagement, collate_fn_english, Vimoe_V2,
                         BertTokenizer, RobertaTokenizer, CLIPProcessor, FlavaProcessor)
from transformers import AutoTokenizer, Blip2Processor
from functools import partial
import torch
from models.idmoe import Idmoe
import numpy as np
from scipy import stats

def run_experiment(args):

    import shutil
    for cache_dir in ["cache_distances", "cache_norm"]:
        if os.path.exists(cache_dir):
            shutil.rmtree(cache_dir)
        os.makedirs(cache_dir, exist_ok=True)    

    if 'roberta' in args.bert_path:
        token_uncased = RobertaTokenizer.from_pretrained(args.bert_path)
    elif 't5' in args.bert_path:
        token_uncased = AutoTokenizer.from_pretrained(args.bert_path)
    else:
        token_uncased = BertTokenizer.from_pretrained(args.bert_path)

    clip_processor   = CLIPProcessor.from_pretrained(args.clip_path, do_rescale=False, do_resize=False)
    if 'flava' in args.img_encoding_path:
        img_processor  = FlavaProcessor.from_pretrained(args.img_encoding_path, do_rescale=False)
    elif 'blip' in args.img_encoding_path:
        img_processor = Blip2Processor.from_pretrained(args.img_encoding_path, do_rescale=False)
    else:
        img_processor = None



    collate_fn = partial(collate_fn_english,
                         token_uncased=token_uncased,
                         word_token_length=197,
                         clip_processor=clip_processor,
                         flava_processor=img_processor)

    train_ds = DataManagement(is_train=True,  root_path=args.data_root,
                              dataset=args.train_dataset, image_size=args.img_size,
                              data_augment=True, duplicate_fake_times=args.duplicate_fake_times)
    val_ds   = DataManagement(is_train=False, root_path=args.data_root,
                              dataset=args.val_dataset,   image_size=args.img_size, use_validset='valid')
    test_ds  = DataManagement(is_train=False, root_path=args.data_root,
                              dataset=args.test_dataset,  image_size=args.img_size)

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=4, collate_fn=collate_fn, pin_memory=True, drop_last=True)
    val_loader   = torch.utils.data.DataLoader(
        val_ds,   batch_size=args.batch_size, shuffle=False,
        num_workers=4, collate_fn=collate_fn, pin_memory=True)
    test_loader  = torch.utils.data.DataLoader(
        test_ds,  batch_size=args.batch_size, shuffle=False,
        num_workers=4, collate_fn=collate_fn, pin_memory=True)

    pl.seed_everything(args.seed, workers=True)
    
    model = Idmoe(
        dataset=args.train_dataset,
        text_token_len=197,
        image_token_len=197,
        is_use_bce=args.is_use_bce,
        batch_size=args.batch_size,
        thresh=train_ds.thresh,
        agr_threshold=args.agr_threshold,
        sem_threshold=args.sem_threshold,
        text_model_path=args.bert_path,
        clip_path=args.clip_path,
        img_encoding_path=args.img_encoding_path,
    )

#######################

    # def show_named_modules(net, prefix=''):
    #     for name, module in net.named_children():
    #         full_name = f'{prefix}.{name}' if prefix else name
    #         print(full_name, type(module).__name__)
    #         show_named_modules(module, full_name)

    # print('=== image_model ===')
    # show_named_modules(model.image_model)
    # print('=== text_model  ===')
    # show_named_modules(model.text_model)

    # # # ✅ 冻结 image_model 和 text_model
    for param in model.image_model.parameters():
        param.requires_grad = False
    for param in model.text_model.parameters():
        param.requires_grad = False

    if 't5' in args.bert_path:
        for param in model.text_model.encoder.block[-2:].parameters():
            param.requires_grad = True
        for param in model.text_model.encoder.final_layer_norm.parameters():
            param.requires_grad = True
    else:
        for param in model.text_model.encoder.layer[-2:].parameters():
            param.requires_grad = True
        for param in model.text_model.pooler.parameters():
            param.requires_grad = True

#######################

    if args.checkpoint:
        model.load_state_dict(torch.load(args.checkpoint, map_location='cpu'))
        model = model.to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

    lightning_module = ViMoE_Lightning(model, args, train_loader, val_loader, test_loader)

    # ---------------- 回调函数 ----------------
    early_stop_cb = EarlyStopping(
        monitor='val_loss',
        patience=3,
        mode='min',
        verbose=True,
        check_finite=True,
        min_delta=1e-4  
        )

    checkpoint_dir = f'./checkpoints/{args.train_dataset}/seed_{args.seed}'
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # best_cb = ModelCheckpoint(
    #     dirpath=checkpoint_dir,
    #     filename='best',
    #     monitor='val_acc',
    #     mode='max',
    #     save_top_k=1,
    #     save_last=False,
    #     enable_version_counter=False,
    # )

    last_cb = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename='last_epoch',
        save_top_k=1,
        save_last=False,
        every_n_epochs=args.epochs
    )

    strategy = DDPStrategy(find_unused_parameters=True) if args.model_parallel else 'auto'
    # callbacks = [last_cb, best_cb, early_stop_cb]
    callbacks = [early_stop_cb]
    if args.seed == args.seeds[0]: 
        callbacks.insert(0, RichProgressBar())
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator='gpu',
        devices=args.gpus if args.model_parallel else args.device,
        num_nodes=args.num_nodes,
        precision=args.precision,
        strategy=strategy,
        callbacks=callbacks,
        default_root_dir=os.path.join(args.output_file, f'seed_{args.seed}'),
        log_every_n_steps=20,
        enable_progress_bar=args.seed == args.seeds[0], 
        enable_checkpointing=False,
    )


    trainer.fit(lightning_module, train_loader, val_loader)
    test_results = trainer.test(lightning_module, test_loader)[0]


    from util.norm_plot import plot_figure5_like, load_hyperbolic_distances
    import pickle
    plot_figure5_like(cache_dir="cache_norm",
                      save_path=os.path.join(args.output_file, "fig5_like.pdf"))

    dist_data = load_hyperbolic_distances("cache_distances", "test")
    

    root_dists = np.concatenate([
        d['root_dist'].reshape(-1) if d['root_dist'].ndim == 0 else d['root_dist'] 
        for d in dist_data
    ])
    edge_dists = np.concatenate([
        d['edge_dist'].reshape(-1) if d['edge_dist'].ndim == 0 else d['edge_dist'] 
        for d in dist_data
    ])
    

    root_mean = np.mean(root_dists)
    edge_mean = np.mean(edge_dists)
    

    t_stat, p_value = stats.ttest_rel(root_dists, edge_dists, alternative='less')
    

    result_dir = args.output_file
    
    return test_results

def main():
    parser = argparse.ArgumentParser()
    # 原有参数保持不变
    parser.add_argument("-output_file", type=str, default="./output/mami")
    parser.add_argument("-bert_path", type=str, default="../models/roberta-large")
    parser.add_argument("-img_encoding_path", type=str, default="/home/node41/models/blip2-opt-2.7b")
    parser.add_argument("-clip_path", type=str, default="/home/node41/models/clip-vit-base-patch16")
    parser.add_argument("-data_root", type=str, default="./dataset/mami")
    parser.add_argument("-train_dataset", type=str, default="intent")
    parser.add_argument("-test_dataset", type=str, default="intent")
    parser.add_argument("-val_dataset", type=str, default="intent")
    parser.add_argument("-checkpoint", type=str, default="")
    parser.add_argument("-device", type=int, nargs='*', default=[1])
    parser.add_argument("-finetune", type=int, default=0)
    parser.add_argument("-val", type=int, default=0)
    parser.add_argument("-duplicate_fake_times", type=int, default=0)
    parser.add_argument("-batch_size", type=int, default=48)
    parser.add_argument("-epochs", type=int, default=10)
    parser.add_argument("-hidden_dim", type=int, default=512)
    parser.add_argument("-embed_dim", type=int, default=32)
    parser.add_argument("-vocab_size", type=int, default=25)
    parser.add_argument("-img_size", type=int, default=224)
    parser.add_argument("-text_only", type=bool, default=False)
    parser.add_argument("-get_MLP_score", type=int, default=0)
    parser.add_argument("-int_lr", type=float, default=5e-6)
    parser.add_argument("-int_beta", type=float, default=0.1)
    parser.add_argument("-agr_threshold", type=float, default=0.3)
    parser.add_argument("-sem_threshold", type=float, default=0.3)
    parser.add_argument("-note", type=str, default="train")
    parser.add_argument("-model_parallel", type=bool, default=False)
    parser.add_argument("-is_use_bce", type=bool, default=False)
    parser.add_argument("-cl_weight", type=float, default=0)
    parser.add_argument("-precision", type=int, default=16)
    parser.add_argument("-num_nodes", type=int, default=1)
    parser.add_argument("-gpus", type=int, default=torch.cuda.device_count())
    
    # 新增参数：控制随机种子实验
    parser.add_argument("-seeds", type=int, nargs='+', default=[42], 
                      help="seed")

    args = parser.parse_args()


    all_results = []
    

    for seed in args.seeds:
        print(f"\n===== Run seed {seed} =====")
        args.seed = seed  
        result = run_experiment(args)
        all_results.append(result)
        print(f"seed {seed} results: {result}")


    aggregated = {}
    metrics = all_results[0].keys()  
    
    for metric in metrics:
        values = [r[metric] for r in all_results]
        mean = np.mean(values)
        std = np.std(values)
        # 计算95%置信区间
        ci = stats.t.interval(0.95, len(values)-1, loc=mean, scale=stats.sem(values))
        aggregated[metric] = {
            'values': values,
            'mean': mean,
            'std': std,
            'ci95': ci
        }


    log_dir = args.output_file
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    

    with open(os.path.join(log_dir, f'results_detailed_{timestamp}.json'), 'w') as f:
        json.dump(all_results, f, indent=2)
    

    with open(os.path.join(log_dir, f'results_aggregated_{timestamp}.log'), 'w') as f:
        f.write(f'==== Summary of the Experiment {timestamp} ====\n')
        f.write(f'seed: {args.seeds}\n')
        f.write(f'number of experiment: {len(args.seeds)}\n\n')
        
        for metric in aggregated:

            f.write(f"{metric}: {aggregated[metric]['mean']:.4f} ± {aggregated[metric]['std']:.4f} "
                   f"(95% CI: [{aggregated[metric]['ci95'][0]:.4f}, {aggregated[metric]['ci95'][1]:.4f}])\n")
        
        f.write(f'\nargs: {vars(args)}\n')

    print("\n===== Finish =====")
    print("Aggregated results:")
    for metric in aggregated:
        print(f"{metric}: {aggregated[metric]['mean']:.4f} ± {aggregated[metric]['std']:.4f}")

if __name__ == '__main__':
    main()
