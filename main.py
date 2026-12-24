import logging
logger = logging.getLogger(__name__)

import csv
import torch
import torch.optim as optim
import numpy as np
import random
import os
from robustbench.data import load_imagenetc, load_cifar10c, load_cifar100c
from robustbench.model_zoo.enums import ThreatModel
from robustbench.utils import load_model
from robustbench.utils import clean_accuracy as accuracy

import ours

from conf import cfg, load_cfg_fom_args

def save_stream_curves(model, out_dir="curves"):
    log = getattr(model, "stream_log", None)
    if not log:
        return
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "stream_metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0].keys()))
        writer.writeheader()
        writer.writerows(log)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    batch = [r["batch"] for r in log]
    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(batch, [r["memory_count"] for r in log], label="特征缓存条数")
    ax1.plot(batch, [r["cls_cache_count"] for r in log], label="类 prompt 条数")
    ax1.plot(batch, [r["domain_cache_count"] for r in log], label="域 prompt 条数")
    ax1.set_xlabel("batch")
    ax1.set_ylabel("缓存大小")
    ax2 = ax1.twinx()
    ax2.plot(batch, [r["cache_mb"] for r in log], color="black", linestyle="--", label="缓存内存 MB")
    ax2.set_ylabel("内存 (MB)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    ax1.set_title("缓存大小 / 内存随 batch 变化")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "cache_vs_batch.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(batch, [r["latency_ms"] for r in log])
    ax.set_xlabel("batch")
    ax.set_ylabel("延迟 (ms)")
    ax.set_title("每批延迟随 batch 变化")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "latency_vs_batch.png"), dpi=150)
    plt.close(fig)

    fig, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(batch, [r["coverage"] for r in log], label="特征缓存类覆盖率")
    ax1.plot(batch, [r["prompt_coverage"] for r in log], label="类 prompt 覆盖率")
    ax1.set_ylim(0, 1)
    ax1.set_xlabel("batch")
    ax1.set_ylabel("覆盖率")
    ax2 = ax1.twinx()
    ax2.plot(batch, [r["zero_classes"] for r in log], color="tab:red", label="计数为 0 的类")
    ax2.set_ylabel("未覆盖类数")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="best", fontsize=8)
    ax1.set_title("类覆盖率随流变化")
    fig.text(0.01, 0.01, "不保证覆盖。置信度不够的困难类不会进入缓存，计数可以一直为 0。", fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(out_dir, "class_coverage_vs_stream.png"), dpi=150)
    plt.close(fig)
    logger.info(f"saved stream curves to {out_dir}")


def _embed_2d(emb):
    n = emb.shape[0]
    idx = np.arange(n)
    if n > 8000:
        idx = np.sort(np.random.RandomState(42).choice(n, 8000, replace=False))
        emb = emb[idx]

    try:
        import sklearn.base as sklearn_base
        if not hasattr(sklearn_base, "ClassNamePrefixFeaturesOutMixin"):
            class ClassNamePrefixFeaturesOutMixin:
                def get_feature_names_out(self, input_features=None):
                    n_features = getattr(self, "n_components", None)
                    if n_features is None:
                        n_features = getattr(self, "_n_features_out", 2)
                    prefix = self.__class__.__name__.lower()
                    return np.asarray([f"{prefix}{i}" for i in range(n_features)], dtype=object)

            sklearn_base.ClassNamePrefixFeaturesOutMixin = ClassNamePrefixFeaturesOutMixin
        import sklearn.utils.validation as sklearn_validation
        _check_array = sklearn_validation.check_array

        def _check_array_compat(*args, **kwargs):
            if "ensure_all_finite" in kwargs:
                finite = kwargs.pop("ensure_all_finite")
                kwargs.setdefault("force_all_finite", finite)
            return _check_array(*args, **kwargs)

        sklearn_validation.check_array = _check_array_compat
        import umap
        if hasattr(umap.umap_, "check_array"):
            umap.umap_.check_array = _check_array_compat
        n_neighbors = min(15, emb.shape[0] - 1)
        xy = umap.UMAP(
            n_neighbors=n_neighbors, min_dist=0.1, metric="cosine", random_state=42
        ).fit_transform(emb)
        return xy, idx, "UMAP"
    except Exception as exc:
        logger.warning("UMAP failed (%s); using TSNE", exc)
        from sklearn.manifold import TSNE
        perplexity = min(30, max(5, (emb.shape[0] - 1) // 3))
        xy = TSNE(
            n_components=2, perplexity=perplexity, init="pca", random_state=42
        ).fit_transform(emb)
        return xy, idx, "TSNE"


def evaluate(description,a,b,c):
    print('!!!!!!!!!!')
    print('gentropy_loss='+str(a)+',memory_loss='+str(b)+',memory_mask5='+str(c))
    load_cfg_fom_args(description)
    # configure model
    base_model = load_model(cfg.MODEL.ARCH, cfg.CKPT_DIR,
                       cfg.CORRUPTION.DATASET, ThreatModel.corruptions)
    # base_model = torch.nn.DataParallel(base_model)
    if cfg.TEST.ckpt is not None:
        logger.info(f"loading checkpoint from {cfg.TEST.ckpt}")
        base_model = torch.nn.DataParallel(base_model)
        checkpoint = torch.load(cfg.TEST.ckpt)
        base_model.load_state_dict(checkpoint['model'], strict=False)
        # if you do not use DataParallel, if you want to use DataParallel, simple comment the line below
        base_model = base_model.module if isinstance(base_model, torch.nn.DataParallel) else base_model
        del checkpoint
    base_model = base_model.cuda()

    if cfg.MODEL.ADAPTATION == "ours":
        model = setup_ours(base_model)
    logger.info(f"test-time adaptation: {cfg.MODEL.ADAPTATION}")
    # evaluate on each severity and type of corruption in turn
    All_error = []
    Average_error = []
    corruption_map = {}
    all_err_save = {}
    for _, corruption_type in enumerate(cfg.CORRUPTION.TYPE):
        if corruption_type not in corruption_map:
            corruption_map[corruption_type] = 0
            all_err_save[corruption_type] = []

    for ii, severity in enumerate(cfg.CORRUPTION.SEVERITY):
        for i_x, corruption_type in enumerate(cfg.CORRUPTION.TYPE):

            ours._corruption_type = corruption_type

            if corruption_type == "reset":
                model = reset_model(model)
                ours._corruption_type = None
                continue
            if i_x == 0:
                model = reset_model(model)

            if len(All_error) == 15:
                avg = sum(All_error) / len(All_error)
                logger.info(f"average error {avg:.2%}")
                Average_error.append(avg)
                All_error = []
            
            if cfg.CORRUPTION.DATASET == 'imagenet':
                x_test, y_test = load_imagenetc(cfg.CORRUPTION.NUM_EX, severity, cfg.DATA_DIR, cfg.SHUFFLE, [corruption_type])
            elif cfg.CORRUPTION.DATASET == 'cifar10':
                x_test, y_test = load_cifar10c(cfg.CORRUPTION.NUM_EX, severity, cfg.DATA_DIR, cfg.SHUFFLE, [corruption_type])
            elif cfg.CORRUPTION.DATASET == 'cifar100':
                x_test, y_test = load_cifar100c(cfg.CORRUPTION.NUM_EX, severity, cfg.DATA_DIR, cfg.SHUFFLE, [corruption_type])
            else:
                raise NotImplementedError(f"Dataset {cfg.CORRUPTION.DATASET} not supported for corruption loading.")
       
            if cfg.CORRUPTION.DATASET == 'cifar10' or cfg.CORRUPTION.DATASET == 'cifar100':
                x_test = torch.nn.functional.interpolate(x_test, size=(384, 384), mode='bilinear', align_corners=False)
                mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
                std = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
                x_test = (x_test - mean) / std
            

            offset = 0
            n = 10 * cfg.TEST.BATCH_SIZE
            acc_num = 0.


            num = x_test.shape[0]
            emb_chunks = []
            label_chunks = []
            pred_chunks = []
            while offset + n <= num:
                x_test_ = x_test[offset:offset + n].cuda()
                y_test_ = y_test[offset:offset + n].cuda()
                acc, output_emb, pred = accuracy(model, x_test_, y_test_,i_x,a,b,c, cfg.TEST.BATCH_SIZE)
                emb_chunks.append(output_emb)
                label_chunks.append(y_test_.detach().cpu())
                pred_chunks.append(pred)
                offset += n
                acc_num += acc * n

            if offset < num:
                x_test_ = x_test[offset:num].cuda()
                y_test_ = y_test[offset:num].cuda()
                acc, output_emb, pred = accuracy(model, x_test_, y_test_,i_x,a,b,c, cfg.TEST.BATCH_SIZE)
                emb_chunks.append(output_emb)
                label_chunks.append(y_test_.detach().cpu())
                pred_chunks.append(pred)
                acc_num += acc * (num - offset)

            acc = acc_num / num

            err = 1. - acc
            All_error.append(err)
            logger.info(f"error % [{cfg.CORRUPTION.DATASET} {corruption_type}{severity}]: {err:.2%}")

            all_err_save[corruption_type].append(err)
            save_stream_curves(model, f"curves/{corruption_type}_s{severity}")
            # corruption_map[corruption_type] += cfg.CORRUPTION.NUM_EX
    
    for k, v in all_err_save.items():
        logger.info(f"error % [{k}]: {', '.join([f'{e:.2%}' for e in v])}")

    if len(Average_error) > 0:
        if len(All_error) > 0:
            avg = sum(All_error) / len(All_error)
            Average_error.append(avg)
            All_error = []
        avg_err_res = ', '.join([f"{e:.2%}" for e in Average_error])
        logger.info(f"AVG error: {avg_err_res}")
        logger.info(f"Mean of AVG error: {sum(Average_error) / len(Average_error):.2%}")
    elif len(All_error) > 0:
        avg = sum(All_error) / len(All_error)
        all_err_res = ', '.join([f"{e:.2%}" for e in All_error])
        logger.info(f"All error: {all_err_res}")
        logger.info(f"average error {avg:.2%}")
    save_stream_curves(model, "curves")
    print( 'gentropy_loss='+str(a)+',memory_loss='+str(b))


def reset_model(model):
    """Reset the model to its initial state, as well as the random seeds."""
    logger.info("resetting model")
    # reset random seeds
    np.random.seed(cfg.RNG_SEED)
    torch.manual_seed(cfg.RNG_SEED)
    random.seed(cfg.RNG_SEED)
    torch.cuda.manual_seed_all(cfg.RNG_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(cfg.RNG_SEED)
        torch.cuda.manual_seed_all(cfg.RNG_SEED)
    # reset model
    try:
        model.reset()
    except:
        logger.warning("exception in resetting model")
    return model


def setup_optimizer(params):
    """Set up optimizer for tent adaptation.

    Tent needs an optimizer for test-time entropy minimization.
    In principle, tent could make use of any gradient optimizer.
    In practice, we advise choosing Adam or SGD+momentum.
    For optimization settings, we advise to use the settings from the end of
    trainig, if known, or start with a low learning rate (like 0.001) if not.

    For best results, try tuning the learning rate and batch size.
    """
    if cfg.OPTIM.METHOD == 'Adam':
        return optim.Adam(params,
                    lr=cfg.OPTIM.LR,
                    betas=(cfg.OPTIM.BETA, 0.999),
                    weight_decay=cfg.OPTIM.WD)
    elif cfg.OPTIM.METHOD == 'SGD':
        return optim.SGD(params,
                   lr=cfg.OPTIM.LR,
                   momentum=cfg.OPTIM.MOMENTUM,
                   dampening=0,
                   weight_decay=cfg.OPTIM.WD,
                   nesterov=True)
    elif cfg.OPTIM.METHOD == 'AdamW':
        return optim.AdamW(params,
                    lr=cfg.OPTIM.LR,
                    betas=(cfg.OPTIM.BETA, 0.999),
                    weight_decay=cfg.OPTIM.WD)
    else:
        raise NotImplementedError

    
def setup_ours(model):
    model = ours.configure_model(model, cfg)
    ours._dataset_name = cfg.CORRUPTION.DATASET
    domain_prompts, class_prompts = ours.collect_params(model)
    optimizer = setup_optimizer(class_prompts)
    model = ours.Ours(model   = model,
                    optimizer = optimizer,
                    cfg       = cfg,
                    tau       = cfg.OPTIM.TAU,
                    ema_alpha = cfg.OPTIM.EMA_ALPHA,
                    E_OOD     = cfg.OPTIM.STEPS,)
    model.obtain_src_stat(data_path=cfg.SRC_DATA_DIR, num_samples=cfg.SRC_NUM_SAMPLES, 
                          train_info=cfg.OURS.TRAIN_INFO)
    return model

if __name__ == '__main__':
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    evaluate('Imagenet-C evaluation.', 0.35, 5, 0.7)
