from copy import deepcopy

from mdfgcd_data.data_utils import MergedDataset
from mdfgcd_data.signal_dataset import get_signal_datasets


SIGNAL_DATASETS = ("ads", "ads_100", "wifi", "uav")


def get_datasets(dataset_name, train_transform, test_transform, args):
    if dataset_name not in SIGNAL_DATASETS:
        choices = ", ".join(SIGNAL_DATASETS)
        raise ValueError(f"Unknown signal dataset '{dataset_name}'. Choose one of: {choices}")

    datasets = get_signal_datasets(
        train_transform=train_transform,
        test_transform=test_transform,
        train_classes=args.train_classes,
        prop_train_labels=args.prop_train_labels,
        split_train_val=False,
        args=args,
        is_wifi=dataset_name == "wifi",
        is_uav=dataset_name == "uav",
    )

    target_transform_dict = {
        cls: index
        for index, cls in enumerate(
            list(args.train_classes) + list(args.unlabeled_classes)
        )
    }

    def target_transform(target):
        return target_transform_dict[target]

    for dataset in datasets.values():
        if dataset is not None:
            dataset.target_transform = target_transform

    train_dataset = MergedDataset(
        labelled_dataset=deepcopy(datasets["train_labelled"]),
        unlabelled_dataset=deepcopy(datasets["train_unlabelled"]),
    )
    test_dataset = datasets["test"]
    unlabelled_train_examples_test = deepcopy(datasets["train_unlabelled"])
    unlabelled_train_examples_test.transform = test_transform

    return train_dataset, test_dataset, unlabelled_train_examples_test, datasets


def get_class_splits(args):
    class_splits = {
        "ads": (10, 20),
        "ads_100": (50, 100),
        "wifi": (8, 16),
        "uav": (3, 7),
    }
    if args.dataset_name not in class_splits:
        choices = ", ".join(SIGNAL_DATASETS)
        raise ValueError(
            f"Unknown signal dataset '{args.dataset_name}'. Choose one of: {choices}"
        )

    known_count, total_count = class_splits[args.dataset_name]
    args.train_classes = range(known_count)
    args.unlabeled_classes = range(known_count, total_count)
    print(
        f"Using {args.dataset_name}: {known_count} known and "
        f"{total_count - known_count} novel classes."
    )
    return args
