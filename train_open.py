import argparse
import math
import numpy as np
import torch
import torch.nn as nn
from torch.optim import SGD, lr_scheduler
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.nn.functional as F

import random
from mdfgcd_data.augmentations import get_transform
from mdfgcd_data.get_datasets import get_datasets, get_class_splits

from util.general_utils import AverageMeter, init_experiment, compute_multidomain_nn
from util.cluster_and_log_utils import log_accs_from_preds
from config import exp_root
from model import DINOHead, info_nce_logits, nn_info_nce_logits, SupConLoss, DistillLoss, ContrastiveLearningViewGenerator, get_params_groups, PartAwareDINOModel, Encoder, AVAILABLE_FEATURE_EXTRACTORS



def orth_loss(num_parts: int, landmark_features: torch.Tensor, device) -> torch.Tensor:
    normed_feature = torch.nn.functional.normalize(landmark_features, dim=1)
    
    similarity = torch.matmul(normed_feature.permute(0, 2, 1), normed_feature)
    
    similarity = torch.sub(similarity, torch.eye(num_parts + 1).to(device))
    
    loss_orth = torch.mean(torch.square(similarity))
    return loss_orth

def compute_kl_loss(logits_p: torch.Tensor, logits_q: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    log_p = F.log_softmax(logits_p / temperature, dim=1)
    p = F.softmax(logits_p / temperature, dim=1)
    
    log_q = F.log_softmax(logits_q / temperature, dim=1)
    q = F.softmax(logits_q / temperature, dim=1)
    
    kl_p_to_q = F.kl_div(log_p, q.detach(), reduction='batchmean')
    kl_q_to_p = F.kl_div(log_q, p.detach(), reduction='batchmean')
    
    return (kl_p_to_q + kl_q_to_p) / 2.0

def train(student, train_loader, test_loader, unlabelled_train_loader, args):
    params_groups = get_params_groups(student)
    optimizer = SGD(params_groups, lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay)
    fp16_scaler = None
    if args.fp16:
        fp16_scaler = torch.cuda.amp.GradScaler()

    exp_lr_scheduler = lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
            eta_min=args.lr * 1e-3,
        )

    cluster_criterion = DistillLoss(
                        args.warmup_teacher_temp_epochs,
                        args.epochs,
                        args.n_views,
                        args.warmup_teacher_temp,
                        args.teacher_temp,
                    )

    for epoch in range(args.epochs):
        loss_record = AverageMeter()

        student.train()
        for batch_idx, batch in enumerate(train_loader):
            signals, nn_signals, nn_sims, class_labels, uq_idxs, mask_lab = batch
            mask_lab = mask_lab[:, 0]

            class_labels, mask_lab = class_labels.cuda(non_blocking=True), mask_lab.cuda(non_blocking=True).bool()
            
            signals = torch.cat(signals, dim=0).cuda(non_blocking=True)
            nn_signals = torch.cat(nn_signals, dim=0).cuda(non_blocking=True)
            
            nn_sims = nn_sims.cuda(non_blocking=True).float()
            nn_sims = torch.cat([nn_sims, nn_sims], dim=0)

            with torch.cuda.amp.autocast(fp16_scaler is not None):
                proj_orig, logits_orig, proj_refined, logits_refined, maps, part_vectors = student(signals)

                def compute_branch_loss(branch_proj, branch_logits):
                    teacher_out = branch_logits.detach()

                    sup_logits = torch.cat([f[mask_lab] for f in (branch_logits / 0.1).chunk(2)], dim=0)
                    sup_labels = torch.cat([class_labels[mask_lab] for _ in range(2)], dim=0)
                    cls_loss = nn.CrossEntropyLoss()(sup_logits, sup_labels)

                    cluster_loss = cluster_criterion(branch_logits, teacher_out, epoch)
                    avg_probs = (branch_logits / 0.1).softmax(dim=1).mean(dim=0)
                    me_max_loss = - torch.sum(torch.log(avg_probs**(-avg_probs))) + math.log(float(len(avg_probs)))
                    cluster_loss += args.memax_weight * me_max_loss

                    contrastive_logits, contrastive_labels = info_nce_logits(features=branch_proj)
                    contrastive_loss = nn.CrossEntropyLoss()(contrastive_logits, contrastive_labels)

                    branch_proj_chunked = torch.cat([f[mask_lab].unsqueeze(1) for f in branch_proj.chunk(2)], dim=1)
                    branch_proj_norm = nn.functional.normalize(branch_proj_chunked, dim=-1)
                    sup_con_labels = class_labels[mask_lab]
                    sup_con_loss = SupConLoss()(branch_proj_norm, labels=sup_con_labels)

                    branch_total_loss = 0
                    branch_total_loss += (1 - args.sup_weight) * cluster_loss + args.sup_weight * cls_loss
                    branch_total_loss += (1 - args.sup_weight) * contrastive_loss + args.sup_weight * sup_con_loss
                    
                    return branch_total_loss, cls_loss, cluster_loss, contrastive_loss, sup_con_loss

                loss_orig, cls_orig, clu_orig, con_orig, scon_orig = compute_branch_loss(proj_orig, logits_orig)
                loss_ref, cls_ref, clu_ref, con_ref, scon_ref = compute_branch_loss(proj_refined, logits_refined)
                
                num_parts = part_vectors.shape[-1] - 1 
                # Orthogonality keeps sampled patterns complementary.
                loss_orth = orth_loss(num_parts, part_vectors, device=signals.device)


                # High-confidence pattern predictions guide the global branch.
                unsup_logits_ref = torch.cat([f[~mask_lab] for f in (logits_refined / 0.1).chunk(2)], dim=0)
                pseudo_label = torch.softmax(unsup_logits_ref.detach(), dim=-1)

                max_probs, targets_u = torch.max(pseudo_label, dim=-1)

                conf_mask = max_probs.ge(args.threshold).float()

                unsup_logits_orig = torch.cat([f[~mask_lab] for f in (logits_orig / args.pseudo_temp).chunk(2)], dim=0)

                loss_hard_ce = (F.cross_entropy(unsup_logits_orig, targets_u, reduction='none') * conf_mask).mean()

                loss_nn_ce_orig = torch.tensor(0.0, device=signals.device)
                loss_nn_ce_ref = torch.tensor(0.0, device=signals.device)

                start_epoch = 0 
                warmup_duration = 100 

                progress = max(0.0, (epoch - start_epoch) / warmup_duration)
                lambda_nn_ce = args.nn_ce_max_weight * min(1.0, progress)

                loss_nn_con_orig = torch.tensor(0.0, device=signals.device)
                loss_nn_con_ref = torch.tensor(0.0, device=signals.device)

                if lambda_nn_ce > 0:
                    with torch.no_grad():
                        nn_proj_orig, nn_logits_orig, nn_proj_ref, nn_logits_refined, _, _ = student(nn_signals)

                    tau_sim = getattr(args, 'tau_sim', 0.5) 
                    
                    # Multi-domain similarity weights neighbor consistency.
                    nn_weights = torch.exp((nn_sims - 1.0) / tau_sim)

                    nn_soft_labels_orig = F.softmax(nn_logits_orig / 0.1, dim=1) 
                    loss_nn_ce_orig = F.cross_entropy(logits_orig / 0.1, nn_soft_labels_orig, reduction='none')
                    loss_nn_ce_orig = (loss_nn_ce_orig * nn_weights).mean()

                    nn_con_logits_orig, nn_con_labels_orig = nn_info_nce_logits(proj_orig, nn_proj_orig)
                    loss_nn_con_orig = F.cross_entropy(nn_con_logits_orig, nn_con_labels_orig, reduction='none')
                    loss_nn_con_orig = (loss_nn_con_orig * nn_weights).mean()

                    nn_soft_labels_ref = F.softmax(nn_logits_refined / 0.1, dim=1)
                    loss_nn_ce_ref = F.cross_entropy(logits_refined / 0.1, nn_soft_labels_ref, reduction='none')
                    loss_nn_ce_ref = (loss_nn_ce_ref * nn_weights).mean()
                    
                    nn_con_logits_ref, nn_con_labels_ref = nn_info_nce_logits(proj_refined, nn_proj_ref)
                    loss_nn_con_ref = F.cross_entropy(nn_con_logits_ref, nn_con_labels_ref, reduction='none')
                    loss_nn_con_ref = (loss_nn_con_ref * nn_weights).mean()
                
                # Joint training combines global, pattern, orthogonal, and guidance terms.
                loss = loss_orig + args.refined_weight * loss_ref + args.l_orth * loss_orth + args.guide_weight * loss_hard_ce
                
                loss += lambda_nn_ce * (loss_nn_ce_orig + args.refined_weight * loss_nn_ce_ref + loss_nn_con_orig + args.refined_weight * loss_nn_con_ref)

                pstr = ''
                pstr += f'cls(O/R): {cls_orig.item():.3f}/{cls_ref.item():.3f} '
                pstr += f'clu(O/R): {clu_orig.item():.3f}/{clu_ref.item():.3f} '
                pstr += f'scon(O/R): {scon_orig.item():.3f}/{scon_ref.item():.3f} '
                pstr += f'con(O/R): {con_orig.item():.3f}/{con_ref.item():.3f} '
                pstr += f'orth: {loss_orth.item():.3f} ' 
                pstr += f'guide: {loss_hard_ce.item():.3f} '
                pstr += f'NN_CE: {loss_nn_ce_orig.item():.3f}/{loss_nn_ce_ref.item():.3f} ' 
                pstr += f'NN_CON: {loss_nn_con_orig.item():.3f}/{loss_nn_con_ref.item():.3f} '
                
            loss_record.update(loss.item(), class_labels.size(0))
            optimizer.zero_grad()
            if fp16_scaler is None:
                loss.backward()
                optimizer.step()
            else:
                fp16_scaler.scale(loss).backward()
                fp16_scaler.step(optimizer)
                fp16_scaler.update()

            if batch_idx % args.print_freq == 0:
                args.logger.info('Epoch: [{}][{}/{}]\t loss {:.5f}\t {}'
                            .format(epoch, batch_idx, len(train_loader), loss.item(), pstr))

        args.logger.info('Train Epoch: {} Avg Loss: {:.4f} '.format(epoch, loss_record.avg))

        args.logger.info('Testing on unlabelled examples in the training data...')
        all_acc, old_acc, new_acc = test(student, unlabelled_train_loader, epoch=epoch, save_name='Train ACC Unlabelled', args=args)

        args.logger.info('Train Accuracies: All {:.4f} | Old {:.4f} | New {:.4f}'.format(all_acc, old_acc, new_acc))

        exp_lr_scheduler.step()

        save_dict = {
            'model': student.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch + 1,
        }

        torch.save(save_dict, args.model_path)
        args.logger.info("model saved to {}.".format(args.model_path))


def test(model, test_loader, epoch, save_name, args):

    model.eval()

    preds, targets = [], []
    mask = np.array([])
    for batch_idx, (signals, label, _) in enumerate(tqdm(test_loader)):
        signals = signals.cuda(non_blocking=True)
        with torch.no_grad():
            _, logits = model(signals)
            preds.append(logits.argmax(1).cpu().numpy())
            targets.append(label.cpu().numpy())
            mask = np.append(mask, np.array([True if x.item() in range(len(args.train_classes)) else False for x in label]))

    preds = np.concatenate(preds)
    targets = np.concatenate(targets)
    all_acc, old_acc, new_acc = log_accs_from_preds(y_true=targets, y_pred=preds, mask=mask,
                                                    T=epoch, eval_funcs=args.eval_funcs, save_name=save_name,
                                                    args=args)

    return all_acc, old_acc, new_acc


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='cluster', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--eval_funcs', nargs='+', help='Which eval functions to use', default=['v2', 'v2p'])

    parser.add_argument('--warmup_model_dir', type=str, default=None)
    parser.add_argument(
        '--dataset_name',
        type=str,
        default='ads',
        choices=('ads', 'ads_100', 'wifi', 'uav'),
        help='Signal dataset to train on',
    )
    parser.add_argument('--prop_train_labels', type=float, default=0.5)

    parser.add_argument('--grad_from_block', type=int, default=11)
    parser.add_argument('--lr', type=float, default=0.1)
    parser.add_argument('--gamma', type=float, default=0.1)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--epochs', default=200, type=int)
    parser.add_argument('--exp_root', type=str, default=exp_root)
    parser.add_argument('--transform', type=str, default='signal')
    parser.add_argument('--sup_weight', type=float, default=0.35)
    parser.add_argument('--n_views', default=2, type=int)
    
    parser.add_argument('--memax_weight', type=float, default=2)
    parser.add_argument('--warmup_teacher_temp', default=0.07, type=float, help='Initial value for the teacher temperature.')
    parser.add_argument('--teacher_temp', default=0.04, type=float, help='Final value (after linear warmup)of the teacher temperature.')
    parser.add_argument('--warmup_teacher_temp_epochs', default=30, type=int, help='Number of warmup epochs for the teacher temperature.')
    parser.add_argument('--data', type=str, default="${DATASET_DIR}/ADS-B_20/ADS-B_IQ_0dB_4800.mat", help='输入数据文件路径')

    parser.add_argument('--fp16', action='store_true', default=False)
    parser.add_argument('--print_freq', default=10, type=int)
    parser.add_argument('--exp_name', default=None, type=str)
    parser.add_argument('--pretrained_path', default='pre/ads_20_10db.tar', type=str)
    
    parser.add_argument('--seed', default=0, type=int, help='Random seed. 0 means random (but logged).')
    parser.add_argument('--snr', type=int, default=10)
    parser.add_argument('--mask', type=int, default=800)

    parser.add_argument('--num_parts', type=int, default=3)
    parser.add_argument('--feature_extractor', type=str, default='ms_complex_se',
                        choices=AVAILABLE_FEATURE_EXTRACTORS,
                        help='Backbone used before the shared MPSA and projection heads')
    parser.add_argument('--refined_weight', type=float, default=1.0, help='Weight for refined branch loss')
    parser.add_argument('--guide_weight', type=float, default=1, help='Weight for hard pseudo-label guidance loss')
    parser.add_argument('--nn_ce_max_weight', type=float, default=0.25, help='Max weight for nearest neighbor cross-entropy loss')
    parser.add_argument('--threshold', type=float, default=0.8, help='Confidence threshold for hard pseudo-labels')
    parser.add_argument('--pseudo_temp', type=float, default=0.1, help='Temperature coefficient for pseudo labels')
    parser.add_argument('--l_orth', type=float, default=1, help='Weight for orthogonality loss')
    parser.add_argument('--multi_domain_h5_path', default='../Data/ADS-B_20/know/know_ADS-B_IQ_10dB_4800.mat', type=str)

    args = parser.parse_args()
    
    if args.seed == 0:
        args.seed = random.randint(1, 100000)
        print(f"Seed is 0. Generated random seed for this run: {args.seed}")
    else:
        print(f"Using fixed seed: {args.seed}")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    
    device = torch.device('cuda:0')
    args = get_class_splits(args)

    args.num_labeled_classes = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)

    init_experiment(args, runner_name=['simgcd'])
    args.logger.info(f"Using evaluation function {args.eval_funcs[0]} to print results")
    args.logger.info("==================================================")
    args.logger.info(f"Start Training with SEED: {args.seed}")
    args.logger.info(f"Feature extractor: {args.feature_extractor}")
    args.logger.info("==================================================")
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    args.feat_dim = 1024
    args.num_mlp_layers = 3
    args.mlp_out_dim = args.num_labeled_classes + args.num_unlabeled_classes

    args.logger.info('model build')

    train_transform, test_transform = get_transform(args.transform, snr=args.snr)
    train_transform = ContrastiveLearningViewGenerator(base_transform=train_transform, n_views=args.n_views)
    train_dataset, test_dataset, unlabelled_train_examples_test, datasets = get_datasets(args.dataset_name,
                                                                                         train_transform,
                                                                                         test_transform,
                                                                                         args)
    label_len = len(train_dataset.labelled_dataset)
    unlabelled_len = len(train_dataset.unlabelled_dataset)
    # Neighbors are precomputed in the auxiliary multi-domain space.
    multi_domain_h5_path = args.multi_domain_h5_path
    nn_indices, nn_sims = compute_multidomain_nn(
        h5_path=multi_domain_h5_path, 
        train_dataset=train_dataset,
        device=device
    )
    
    train_dataset.nn_indices = nn_indices
    train_dataset.nn_sims = nn_sims
    sample_weights = [1 if i < label_len else label_len / unlabelled_len for i in range(len(train_dataset))]
    sample_weights = torch.DoubleTensor(sample_weights)
    sampler = torch.utils.data.WeightedRandomSampler(sample_weights, num_samples=len(train_dataset))

    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    g = torch.Generator()
    g.manual_seed(args.seed)

    train_loader = DataLoader(train_dataset, num_workers=args.num_workers, batch_size=args.batch_size, shuffle=False,
                            sampler=sampler, drop_last=True, pin_memory=True,
                            worker_init_fn=seed_worker, generator=g) 
    test_loader_unlabelled = DataLoader(unlabelled_train_examples_test, num_workers=args.num_workers,
                                        batch_size=256, shuffle=False, pin_memory=False)

    
    backbone = Encoder(args.num_parts, feature_extractor=args.feature_extractor)

    projector = DINOHead(in_dim=args.feat_dim, out_dim=args.mlp_out_dim, nlayers=args.num_mlp_layers)
    model = PartAwareDINOModel(backbone, projector).to(device)
    
    print("Initializing LazyLinear layers with dummy input...")
    dummy_input = torch.randn(2, 2, 4800).cuda() 
    
    with torch.no_grad():
        model(dummy_input)
    print("LazyLinear initialized.")

    train(model, train_loader, None, test_loader_unlabelled, args)

    args.logger.info("==================================================")
    args.logger.info(f"Run Completed. The SEED used was: {args.seed}")
    args.logger.info("==================================================")
