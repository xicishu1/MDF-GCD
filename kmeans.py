import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.cluster import KMeans
import random

from mdfgcd_data.augmentations import get_transform
from mdfgcd_data.get_datasets import get_datasets, get_class_splits
from util.cluster_and_log_utils import log_accs_from_preds

def extract_raw_data(dataloader):
    all_features = []
    all_labels = []
    
    for batch_idx, (signals, label, _) in enumerate(tqdm(dataloader, desc="Extracting raw data")):
        signals_flat = signals.view(signals.size(0), -1).numpy()
        
        all_features.append(signals_flat)
        all_labels.append(label.numpy())
            
    return np.concatenate(all_features), np.concatenate(all_labels)

def main():
    parser = argparse.ArgumentParser(description='Pure K-means Baseline (No Deep Learning Model)')
    parser.add_argument('--batch_size', default=128, type=int)
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--eval_funcs', nargs='+', help='Which eval functions to use', default=['v2'])
    parser.add_argument(
        '--dataset_name',
        type=str,
        default='ads',
        choices=('ads', 'ads_100', 'wifi', 'uav'),
        help='Signal dataset to cluster',
    )
    parser.add_argument('--prop_train_labels', type=float, default=0.5)
    parser.add_argument('--transform', type=str, default='signal')
    parser.add_argument('--seed', default=0, type=int, help='Random seed.')
    parser.add_argument('--data', type=str, default='../Data/ADS-B_20/ADS-B_IQ_10dB_4800.mat', help='输入数据文件路径')
    
    args = parser.parse_args()
    
    if args.seed == 0:
        args.seed = random.randint(1, 100000)
    print(f"Using seed: {args.seed}")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    args = get_class_splits(args)
    args.num_labeled_classes = len(args.train_classes)
    args.num_unlabeled_classes = len(args.unlabeled_classes)
    args.mlp_out_dim = args.num_labeled_classes + args.num_unlabeled_classes
    print("Loading dataset...")
    _, test_transform = get_transform(args.transform)
    
    _, test_dataset, unlabelled_train_examples_test, _ = get_datasets(
        args.dataset_name, test_transform, test_transform, args
    )

    test_loader_unlabelled = DataLoader(unlabelled_train_examples_test, num_workers=args.num_workers,
                                        batch_size=256, shuffle=False, pin_memory=False)

    print("Fetching and flattening raw data...")
    features, targets = extract_raw_data(test_loader_unlabelled)

    num_clusters = args.mlp_out_dim
    print(f"Running K-means with {num_clusters} clusters on {features.shape[0]} samples (Feature dim: {features.shape[1]})...")
    kmeans = KMeans(n_clusters=num_clusters, random_state=args.seed, verbose=1)
    preds = kmeans.fit_predict(features)
    
    print("\nEvaluating K-means performance...")
    mask = np.array([True if x in range(len(args.train_classes)) else False for x in targets])
    
    all_acc, old_acc, new_acc = log_accs_from_preds(
        y_true=targets, 
        y_pred=preds, 
        mask=mask,
        T=0, 
        eval_funcs=args.eval_funcs, 
        save_name='Pure KMeans ACC', 
        args=args
    )
    
    print("==================================================")
    print(f"Pure K-means Clustering Accuracy on [{args.dataset_name}]:")
    print(f"All Classes : {all_acc:.4f}")
    print(f"Old Classes : {old_acc:.4f}")
    print(f"New Classes : {new_acc:.4f}")
    print("==================================================")

if __name__ == "__main__":
    main()
