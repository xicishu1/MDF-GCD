import numpy as np
from torch.utils.data import Dataset

def subsample_instances(dataset, prop_indices_to_subsample=0.8):

    np.random.seed(0)
    subsample_indices = np.random.choice(range(len(dataset)), replace=False,
                                         size=(int(prop_indices_to_subsample * len(dataset)),))

    return subsample_indices

class MergedDataset(Dataset):
    def __init__(self, labelled_dataset, unlabelled_dataset):
        self.labelled_dataset = labelled_dataset
        self.unlabelled_dataset = unlabelled_dataset
        
    def __len__(self):
        return len(self.labelled_dataset) + len(self.unlabelled_dataset)

    def __getitem__(self, item):
        if item < len(self.labelled_dataset):
            signal, label, uq_idx = self.labelled_dataset[item]
            mask = np.array([True])
        else:
            signal, label, uq_idx = self.unlabelled_dataset[item - len(self.labelled_dataset)]
            mask = np.array([False])

        if hasattr(self, 'nn_indices'):
            nn_item = int(self.nn_indices[item].item())
            
            # Return the offline multi-domain neighbor and its confidence.
            nn_sim = float(self.nn_sims[item].item()) 
            
            if nn_item < len(self.labelled_dataset):
                nn_signal, _, _ = self.labelled_dataset[nn_item]
            else:
                nn_signal, _, _ = self.unlabelled_dataset[nn_item - len(self.labelled_dataset)]
            
            return signal, nn_signal, nn_sim, label, uq_idx, mask

        return signal, label, 1.0, uq_idx, mask
