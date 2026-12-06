import numpy as np
import torch
from torch.utils.data import Dataset
from copy import deepcopy
from scipy.io import loadmat

def load_h5_2D(h5_path):
    import h5py

    print(f"Loading signal data from: {h5_path}")
    with h5py.File(h5_path, 'r') as hf:
        head = list(hf.keys())
        X = np.transpose(np.array(hf.get(head[0]), dtype=np.float32))
        Y = np.transpose(np.array(hf.get(head[1]), dtype=np.float32))
        
        if X.ndim == 3:
            X1 = X.swapaxes(1, 2)
            X1 = X1[:, :, np.newaxis, :]
            Y1 = Y.astype(np.float32)
        elif Y.ndim == 3:
            X1 = Y.swapaxes(1, 2)
            X1 = X1[:, :, np.newaxis, :]
            Y1 = X.astype(np.float32)
        else:
            raise RuntimeError(f"Dimension error. X: {X.shape}, Y: {Y.shape}")
            
        data = X1
        label = Y1
        
        if label.ndim > 1 and label.shape[1] > 1:
            label = np.argmax(label, axis=1)
        else:
            label = label.reshape(-1)
            
        print("Data loaded. Shape:", data.shape)
        print("Label shape:", label.shape)
        
    return data, label

def load_wifi_mat(mat_path):
    print(f"Loading WiFi MAT data from: {mat_path}")
    mat_data = loadmat(mat_path)
    
    X = mat_data['data']
    Y = mat_data['labels']
    
    X = np.transpose(X, (0, 2, 1)).astype(np.float32)
    
    Y = Y.reshape(-1).astype(np.int64)
    
    print("WiFi Data loaded. Shape:", X.shape)
    print("WiFi Label shape:", Y.shape)
    
    return X, Y

def load_uav_mat(mat_path):
    print(f"Loading UAV MAT data from: {mat_path}")
    mat_data = loadmat(mat_path)

    if 'X' in mat_data and 'y' in mat_data:
        X = mat_data['X']
        Y = mat_data['y']
    elif 'data' in mat_data and 'labels' in mat_data:
        X = mat_data['data']
        Y = mat_data['labels']
    else:
        available_keys = [key for key in mat_data.keys() if not key.startswith('__')]
        raise RuntimeError(
            f"UAV MAT file must contain X/y or data/labels arrays. Available keys: {available_keys}"
        )

    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y).reshape(-1).astype(np.int64)

    if X.ndim == 3:
        if X.shape[1] == 2:
            pass
        elif X.shape[2] == 2:
            X = np.transpose(X, (0, 2, 1))
        else:
            raise RuntimeError(f"Unsupported UAV data shape: {X.shape}")
    elif X.ndim == 2:
        if X.shape[0] != Y.shape[0]:
            raise RuntimeError(f"Signal rows and labels do not match: {X.shape} vs {Y.shape}")
        if X.shape[1] % 2 != 0:
            raise RuntimeError(f"Flattened signal length must be even, got {X.shape[1]}")
        X = X.reshape(X.shape[0], X.shape[1] // 2, 2)
        X = np.transpose(X, (0, 2, 1))
    else:
        raise RuntimeError(f"Unsupported UAV data shape: {X.shape}")

    if X.shape[0] != Y.shape[0]:
        raise RuntimeError(f"UAV data/label length mismatch: {X.shape} vs {Y.shape}")

    X = np.ascontiguousarray(X, dtype=np.float32)

    print("UAV Data loaded. Shape:", X.shape)
    print("UAV Label shape:", Y.shape)
    
    return X, Y

class SignalDataset(Dataset):
    def __init__(self, root, transform=None, target_transform=None, train=True, data=None, targets=None, is_wifi=False, is_uav=False):
        self.root = root
        self.transform = transform
        self.target_transform = target_transform
        self.train = train
        
        if data is not None:
            self.data = data
            self.targets = targets
        else:
            if is_uav:
                self.data, self.targets = load_uav_mat(root)
            elif is_wifi:
                self.data, self.targets = load_wifi_mat(root)
            else:
                self.data, self.targets = load_h5_2D(root)
            
        self.uq_idxs = np.array(range(len(self.data)))

    def __getitem__(self, index):
        sample = self.data[index]
        target = self.targets[index]
        
        if sample.ndim == 3 and sample.shape[1] == 1:
            sample = np.squeeze(sample, axis=1)
            
        sample = torch.from_numpy(sample).float()
        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            target = self.target_transform(target)
            
        return sample, int(target), self.uq_idxs[index]

    def __len__(self):
        return len(self.data)

def get_stratified_split_indices(targets, split_ratio=0.8, seed=0):
    np.random.seed(seed)
    targets = np.array(targets)
    unique_classes = np.unique(targets)
    
    train_idxs = []
    test_idxs = []
    
    for cls in unique_classes:
        cls_indices = np.where(targets == cls)[0]
        
        np.random.shuffle(cls_indices)
        
        split_point = int(len(cls_indices) * split_ratio)
        
        train_idxs.extend(cls_indices[:split_point])
        test_idxs.extend(cls_indices[split_point:])
    
    np.random.shuffle(train_idxs)
    np.random.shuffle(test_idxs)
    
    return train_idxs, test_idxs
def subsample_dataset(dataset, idxs):
    dataset.data = dataset.data[idxs]
    dataset.targets = dataset.targets[idxs]
    dataset.uq_idxs = dataset.uq_idxs[idxs]
    return dataset

def subsample_classes(dataset, include_classes):
    cls_idxs = [i for i, t in enumerate(dataset.targets) if t in include_classes]
    
    target_xform_dict = {k: i for i, k in enumerate(include_classes)}
    dataset = subsample_dataset(dataset, cls_idxs)
    
    return dataset

def get_signal_datasets(train_transform, test_transform, train_classes, prop_train_labels=0.8, 
                        split_train_val=False, seed=0, args=None, is_wifi=False, is_uav=False):
    
    np.random.seed(seed)
    data_path = args.data 
    
    whole_dataset = SignalDataset(root=data_path, transform=None, is_wifi=is_wifi, is_uav=is_uav)
    
    train_idxs, test_idxs = get_stratified_split_indices(whole_dataset.targets, split_ratio=1, seed=seed)
    
    train_dataset_raw = subsample_dataset(deepcopy(whole_dataset), train_idxs)
    test_dataset = subsample_dataset(deepcopy(whole_dataset), test_idxs)
    
    train_dataset_raw.transform = train_transform
    test_dataset.transform = test_transform
    
    train_dataset_labelled = subsample_classes(deepcopy(train_dataset_raw), include_classes=train_classes)
    
    lbl_targets = train_dataset_labelled.targets
    lbl_unique = np.unique(lbl_targets)
    balanced_lbl_idxs = []
    
    for cls in lbl_unique:
        cls_indices = np.where(lbl_targets == cls)[0]
        np.random.shuffle(cls_indices)
        
        n_sample = int(len(cls_indices) * prop_train_labels)
        if n_sample == 0 and len(cls_indices) > 0: n_sample = 1
        
        balanced_lbl_idxs.extend(cls_indices[:n_sample])
        
    train_dataset_labelled = subsample_dataset(train_dataset_labelled, balanced_lbl_idxs)
    
    unlabelled_indices_set = set(train_dataset_raw.uq_idxs) - set(train_dataset_labelled.uq_idxs)
    
    mask = np.isin(train_dataset_raw.uq_idxs, list(unlabelled_indices_set))
    train_dataset_unlabelled = deepcopy(train_dataset_raw)
    train_dataset_unlabelled.data = train_dataset_unlabelled.data[mask]
    train_dataset_unlabelled.targets = train_dataset_unlabelled.targets[mask]
    train_dataset_unlabelled.uq_idxs = train_dataset_unlabelled.uq_idxs[mask]
    
    print("-" * 40)
    print("Dataset Split Information:")
    print(f"Total whole dataset : {len(whole_dataset)} samples")
    print(f"Train Labelled      : {len(train_dataset_labelled)} samples")
    print(f"Train Unlabelled    : {len(train_dataset_unlabelled)} samples")
    print(f"Total Train         : {len(train_dataset_labelled) + len(train_dataset_unlabelled)} samples")
    print("-" * 40)

    all_datasets = {
        'train_labelled': train_dataset_labelled,
        'train_unlabelled': train_dataset_unlabelled,
        'val': None,
        'test': test_dataset,
    }
    
    return all_datasets
