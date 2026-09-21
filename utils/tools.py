import os
import json
import random

import numpy as np
import torch
import torch.utils.data as util_data
import torchvision.datasets as dsets

from torchvision import transforms
from PIL import Image
from tqdm import tqdm

def seed_worker(worker_id):

    worker_seed = torch.initial_seed() % (2 ** 32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)

def make_generator(seed):

    generator = torch.Generator()
    generator.manual_seed(int(seed))

    return generator

def build_dataloader(
        dataset,
        batch_size,
        shuffle,
        num_workers,
        seed,
        worker_init_fn=None
):

    if worker_init_fn is None:
        worker_init_fn = seed_worker

    generator = make_generator(seed)

    loader = util_data.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        worker_init_fn=worker_init_fn,
        generator=generator,
        persistent_workers=False
    )

    return loader


# ============================================================
# Dataset configuration
# ============================================================

def config_dataset(config):

    if "cifar" in config["dataset"]:
        config["topK"] = -1
        config["n_class"] = 10

    elif config["dataset"] in [
        "nuswide_21",
        "nuswide_21_m"
    ]:
        config["topK"] = 5000
        config["n_class"] = 21

    elif config["dataset"] == "nuswide_81_m":
        config["topK"] = 5000
        config["n_class"] = 81

    elif config["dataset"] == "coco":
        config["topK"] = 5000
        config["n_class"] = 80

    elif config["dataset"] == "imagenet":
        config["topK"] = 1000
        config["n_class"] = 100

    elif config["dataset"] == "mirflickr":
        config["topK"] = -1
        config["n_class"] = 38

    elif config["dataset"] == "flickr":
        config["topK"] = -1
        config["n_class"] = 38

    elif config["dataset"] == "voc2012":
        config["topK"] = -1
        config["n_class"] = 20

    # ========================================================
    # Dataset path
    # ========================================================

    config["data_path"] = (
        "/dataset/"
        + config["dataset"]
        + "/"
    )

    if config["dataset"] == "cifar10":
        config["data_path"] = (
            "./dataset/cifar-10-python/"
        )

    if config["dataset"] == "imagenet":
        config["data_path"] = (
            "./dataset/imagenet/"
        )

    if config["dataset"] == "mirflickr":
        config["data_path"] = (
            "./dataset/mirflickr/"
        )

    if config["dataset"] == "flickr":
        config["data_path"] = (
            "./dataset/mirflickr/"
        )

    if config["dataset"] == "nuswide_21":
        config["data_path"] = (
            "./dataset/nuswide_21/"
        )

    if config["dataset"] in [
        "nuswide_21_m",
        "nuswide_81_m"
    ]:
        config["data_path"] = (
            "./dataset/nus_wide_m/"
        )

    if config["dataset"] == "coco":
        config["data_path"] = (
            "./dataset/coco_DSFTH/"
        )

    if config["dataset"] == "voc2012":
        config["data_path"] = "/dataset/"

    # ========================================================
    # List files
    # ========================================================

    config["data"] = {

        "train_set": {
            "list_path":
                "./data/"
                + config["dataset"]
                + "/train.txt",

            "batch_size":
                config["batch_size"]
        },

        "database": {
            "list_path":
                "./data/"
                + config["dataset"]
                + "/database.txt",

            "batch_size":
                config["batch_size"]
        },

        "test": {
            "list_path":
                "./data/"
                + config["dataset"]
                + "/test.txt",

            "batch_size":
                config["batch_size"]
        }
    }

    return config


# ============================================================
# ImageList Dataset
# ============================================================

class ImageList(object):

    def __init__(
            self,
            data_path,
            image_list,
            transform
    ):

        self.imgs = [
            (
                data_path + val.split()[0],

                np.array([
                    int(la)
                    for la in val.split()[1:]
                ])
            )

            for val in image_list
        ]

        self.transform = transform

    def __getitem__(self, index):

        path, target = self.imgs[index]

        img = Image.open(
            path
        ).convert("RGB")

        img = self.transform(
            img
        )

        return img, target, index

    def __len__(self):

        return len(
            self.imgs
        )


# ============================================================
# Image augmentation
# ============================================================

def image_transform(
        resize_size,
        crop_size,
        data_set
):

    if data_set == "train_set":

        step = [
            transforms.RandomHorizontalFlip(),
            transforms.RandomCrop(crop_size)
        ]

    else:

        step = [
            transforms.CenterCrop(crop_size)
        ]

    return transforms.Compose(

        [
            transforms.Resize(
                resize_size
            )
        ]

        + step +

        [
            transforms.ToTensor(),

            transforms.Normalize(
                mean=[
                    0.485,
                    0.456,
                    0.406
                ],

                std=[
                    0.229,
                    0.224,
                    0.225
                ]
            )
        ]
    )


# ============================================================
# CIFAR
# ============================================================

class MyCIFAR10(
    dsets.CIFAR10
):

    def __getitem__(
            self,
            index
    ):

        img = self.data[index]

        target = (
            self.targets[index]
        )

        img = Image.fromarray(
            img
        )

        img = self.transform(
            img
        )

        target = np.eye(
            10,
            dtype=np.int8
        )[np.array(target)]

        return (
            img,
            target,
            index
        )


def cifar_dataset(config):

    batch_size = (
        config["batch_size"]
    )

    # ========================================================
    # 固定种子
    # ========================================================

    seed = int(
        config.get(
            "seed",
            2026
        )
    )

    worker_init_fn = (
        config.get(
            "worker_init_fn",
            None
        )
    )

    if worker_init_fn is None:
        worker_init_fn = seed_worker

    # 使用局部 RandomState
    # 避免依赖全局 np.random 状态
    rng = np.random.RandomState(
        seed
    )

    # ========================================================

    train_size = 500
    test_size = 100

    if (
        config["dataset"]
        ==
        "cifar10-2"
    ):

        train_size = 5000
        test_size = 1000

    transform = transforms.Compose(
        [
            transforms.Resize(
                config["crop_size"]
            ),

            transforms.ToTensor(),

            transforms.Normalize(
                [
                    0.485,
                    0.456,
                    0.406
                ],

                [
                    0.229,
                    0.224,
                    0.225
                ]
            )
        ]
    )

    cifar_dataset_root = (
        "./dataset/cifar10/"
    )

    # ========================================================
    # Dataset
    # ========================================================

    train_dataset = MyCIFAR10(
        root=cifar_dataset_root,
        train=True,
        transform=transform,
        download=True
    )

    test_dataset = MyCIFAR10(
        root=cifar_dataset_root,
        train=False,
        transform=transform
    )

    database_dataset = MyCIFAR10(
        root=cifar_dataset_root,
        train=False,
        transform=transform
    )

    # ========================================================
    # 合并数据
    # ========================================================

    X = np.concatenate(
        (
            train_dataset.data,
            test_dataset.data
        )
    )

    L = np.concatenate(
        (
            np.array(
                train_dataset.targets
            ),

            np.array(
                test_dataset.targets
            )
        )
    )


    first = True

    for label in range(10):

        index = np.where(
            L == label
        )[0]

        N = index.shape[0]

        perm = rng.permutation(
            N
        )

        index = index[perm]

        if first:

            test_index = (
                index[:test_size]
            )

            train_index = (
                index[
                    test_size:
                    train_size + test_size
                ]
            )

            database_index = (
                index[
                    train_size + test_size:
                ]
            )

        else:

            test_index = np.concatenate(
                (
                    test_index,
                    index[:test_size]
                )
            )

            train_index = np.concatenate(
                (
                    train_index,

                    index[
                        test_size:
                        train_size + test_size
                    ]
                )
            )

            database_index = np.concatenate(
                (
                    database_index,

                    index[
                        train_size + test_size:
                    ]
                )
            )

        first = False

    # ========================================================

    if config["dataset"] == "cifar10":

        # test: 1000
        # train: 5000
        # database: 54000
        pass

    elif (
        config["dataset"]
        ==
        "cifar10-1"
    ):

        # database 包含 train
        database_index = (
            np.concatenate(
                (
                    train_index,
                    database_index
                )
            )
        )

    elif (
        config["dataset"]
        ==
        "cifar10-2"
    ):

        database_index = (
            train_index
        )

    # ========================================================

    train_dataset.data = (
        X[train_index]
    )

    train_dataset.targets = (
        L[train_index]
    )

    test_dataset.data = (
        X[test_index]
    )

    test_dataset.targets = (
        L[test_index]
    )

    database_dataset.data = (
        X[database_index]
    )

    database_dataset.targets = (
        L[database_index]
    )

    print(
        "train_dataset",
        train_dataset.data.shape[0]
    )

    print(
        "test_dataset",
        test_dataset.data.shape[0]
    )

    print(
        "database_dataset",
        database_dataset.data.shape[0]
    )

    # ========================================================
    # 独立 DataLoader generator
    #
    # train     : seed
    # test      : seed + 1
    # database  : seed + 2
    # ========================================================

    train_loader = build_dataloader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        seed=seed,
        worker_init_fn=worker_init_fn
    )

    test_loader = build_dataloader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        seed=seed + 1,
        worker_init_fn=worker_init_fn
    )

    database_loader = build_dataloader(
        dataset=database_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        seed=seed + 2,
        worker_init_fn=worker_init_fn
    )

    return (
        train_loader,
        test_loader,
        database_loader,
        train_index.shape[0],
        test_index.shape[0],
        database_index.shape[0]
    )


# ============================================================
# Normal datasets
# ============================================================

def get_data(config):

    if "cifar" in config["dataset"]:

        return cifar_dataset(
            config
        )

    dsets_dict = {}
    dset_loaders = {}

    data_config = (
        config["data"]
    )

    # ========================================================
    # fix DataLoader random seed
    # ========================================================

    seed = int(
        config.get(
            "seed",
            2026
        )
    )

    worker_init_fn = (
        config.get(
            "worker_init_fn",
            None
        )
    )

    if worker_init_fn is None:

        worker_init_fn = (
            seed_worker
        )

    loader_seeds = {

        "train_set":
            seed,

        "test":
            seed + 1,

        "database":
            seed + 2
    }

    # ========================================================

    for data_set in [
        "train_set",
        "test",
        "database"
    ]:

        with open(
            data_config[
                data_set
            ]["list_path"],
            "r"
        ) as f:

            image_list = (
                f.readlines()
            )

        dsets_dict[
            data_set
        ] = ImageList(

            config[
                "data_path"
            ],

            image_list,

            transform=image_transform(
                config[
                    "resize_size"
                ],

                config[
                    "crop_size"
                ],

                data_set
            )
        )

        print(
            data_set,
            len(
                dsets_dict[
                    data_set
                ]
            )
        )


        dset_loaders[
            data_set
        ] = build_dataloader(

            dataset=(
                dsets_dict[
                    data_set
                ]
            ),

            batch_size=(
                data_config[
                    data_set
                ]["batch_size"]
            ),

            shuffle=(
                data_set
                ==
                "train_set"
            ),

            num_workers=4,

            seed=(
                loader_seeds[
                    data_set
                ]
            ),

            worker_init_fn=(
                worker_init_fn
            )
        )

    return (
        dset_loaders[
            "train_set"
        ],

        dset_loaders[
            "test"
        ],

        dset_loaders[
            "database"
        ],

        len(
            dsets_dict[
                "train_set"
            ]
        ),

        len(
            dsets_dict[
                "test"
            ]
        ),

        len(
            dsets_dict[
                "database"
            ]
        )
    )


# ============================================================
# Hash code computation
# ============================================================

def compute_result(
        dataloader,
        net,
        device
):

    bs = []
    clses = []

    net.eval()

    with torch.no_grad():

        for img, cls, _ in tqdm(
            dataloader
        ):

            clses.append(
                cls
            )

            bs.append(
                (
                    net(
                        img.to(
                            device
                        )
                    )
                ).data.cpu()
            )

        return (
            torch.cat(
                bs
            ).sign(),

            torch.cat(
                clses
            )
        )


# ============================================================
# Hamming distance
# ============================================================

def CalcHammingDist(
        B1,
        B2
):

    q = B2.shape[1]

    distH = (
        0.5
        *
        (
            q
            -
            np.dot(
                B1,
                B2.transpose()
            )
        )
    )

    return distH


# ============================================================
# mAP
# ============================================================

def CalcTopMap(
        rB,
        qB,
        retrievalL,
        queryL,
        topk
):

    num_query = (
        queryL.shape[0]
    )

    topkmap = 0

    for iter in tqdm(
        range(
            num_query
        )
    ):

        gnd = (
            np.dot(
                queryL[iter, :],
                retrievalL.transpose()
            )
            >
            0
        ).astype(
            np.float32
        )

        hamm = CalcHammingDist(
            qB[iter, :],
            rB
        )

        ind = np.argsort(
            hamm
        )

        gnd = gnd[ind]

        tgnd = gnd[
            0:topk
        ]

        tsum = (
            np.sum(
                tgnd
            )
            .astype(int)
        )

        if tsum == 0:
            continue

        count = np.linspace(
            1,
            tsum,
            tsum
        )

        tindex = (
            np.asarray(
                np.where(
                    tgnd == 1
                )
            )
            +
            1.0
        )

        topkmap_ = np.mean(
            count / tindex
        )

        topkmap += (
            topkmap_
        )

    topkmap = (
        topkmap
        /
        num_query
    )

    return topkmap


# ============================================================
# mAP + PR curve
# ============================================================

def CalcTopMapWithPR(
        qB,
        queryL,
        rB,
        retrievalL,
        topk
):

    num_query = (
        queryL.shape[0]
    )

    num_gallery = (
        retrievalL.shape[0]
    )

    topkmap = 0

    prec = np.zeros(
        (
            num_query,
            num_gallery
        )
    )

    recall = np.zeros(
        (
            num_query,
            num_gallery
        )
    )

    for iter in tqdm(
        range(
            num_query
        )
    ):

        gnd = (
            np.dot(
                queryL[iter, :],
                retrievalL.transpose()
            )
            >
            0
        ).astype(
            np.float32
        )

        hamm = CalcHammingDist(
            qB[iter, :],
            rB
        )

        ind = np.argsort(
            hamm
        )

        gnd = gnd[ind]

        tgnd = gnd[
            0:topk
        ]

        tsum = (
            np.sum(
                tgnd
            )
            .astype(int)
        )

        if tsum == 0:
            continue

        count = np.linspace(
            1,
            tsum,
            tsum
        )

        all_sim_num = (
            np.sum(
                gnd
            )
        )

        prec_sum = (
            np.cumsum(
                gnd
            )
        )

        return_images = np.arange(
            1,
            num_gallery + 1
        )

        prec[
            iter,
            :
        ] = (
            prec_sum
            /
            return_images
        )

        recall[
            iter,
            :
        ] = (
            prec_sum
            /
            all_sim_num
        )

        assert (
            recall[
                iter,
                -1
            ]
            ==
            1.0
        )

        assert (
            all_sim_num
            ==
            prec_sum[-1]
        )

        tindex = (
            np.asarray(
                np.where(
                    tgnd == 1
                )
            )
            +
            1.0
        )

        topkmap_ = np.mean(
            count / tindex
        )

        topkmap += (
            topkmap_
        )

    topkmap = (
        topkmap
        /
        num_query
    )

    index = np.argwhere(
        recall[:, -1]
        ==
        1.0
    )

    index = index.squeeze()

    prec = prec[index]
    recall = recall[index]

    cum_prec = np.mean(
        prec,
        0
    )

    cum_recall = np.mean(
        recall,
        0
    )

    return (
        topkmap,
        cum_prec,
        cum_recall
    )


# ============================================================
# P@N
# ============================================================

def CalcMultiPatN(
        qB,
        queryL,
        rB,
        retrievalL,
        N_list=(
            200,
            400,
            600,
            800,
            1000
        )
):

    num_query = (
        qB.shape[0]
    )

    N_list = np.asarray(
        N_list,
        dtype=np.int32
    )

    max_N = (
        N_list.max()
    )

    PatN_sum = np.zeros(
        len(
            N_list
        ),
        dtype=np.float64
    )

    for iter in tqdm(
        range(
            num_query
        ),
        desc=f"P@{N_list}"
    ):

        gnd = (
            np.dot(
                queryL[iter, :],
                retrievalL.T
            )
            >
            0
        ).astype(
            np.float32
        )

        hamm = CalcHammingDist(
            qB[iter, :],
            rB
        )

        ind = np.argsort(
            hamm
        )

        gnd = (
            gnd[ind][
                :max_N
            ]
        )

        prec_cum = (
            np.cumsum(
                gnd
            )
        )

        for i, N in enumerate(
            N_list
        ):

            PatN_sum[i] += (
                prec_cum[
                    N - 1
                ]
                /
                N
            )

    avg_PatN_dict = {

        N:
            PatN_sum[i]
            /
            num_query

        for i, N in enumerate(
            N_list
        )
    }

    return avg_PatN_dict


# ============================================================
# P@(H<=2)
# ============================================================

def CalcPatH_2(
        qB,
        queryL,
        rB,
        retrievalL
):

    num_q = (
        qB.shape[0]
    )

    ph2_sum = 0.0

    for i in tqdm(
        range(
            num_q
        ),
        desc="P@(H<=2)"
    ):

        gnd = (
            queryL[i]
            @
            retrievalL.T
            >
            0
        ).astype(
            np.float32
        )

        hamm = CalcHammingDist(
            qB[i],
            rB
        )

        mask = (
            hamm <= 2
        )

        if (
            mask.sum()
            ==
            0
        ):
            continue

        ph2_iter = (
            gnd[mask].sum()
            /
            mask.sum()
        )

        ph2_sum += (
            ph2_iter
        )

    avg_ph2 = (
        ph2_sum
        /
        num_q
    )

    return avg_ph2


# ============================================================
# Validation
# ============================================================

def validate(
        config,
        Best_mAP,
        test_loader,
        dataset_loader,
        net,
        bit,
        epoch,
        num_dataset
):

    device = (
        config["device"]
    )

    # ========================================================
    # Query binary codes
    # ========================================================

    tst_binary, tst_label = (
        compute_result(
            test_loader,
            net,
            device=device
        )
    )

    # ========================================================
    # Retrieval/database binary codes
    # ========================================================

    trn_binary, trn_label = (
        compute_result(
            dataset_loader,
            net,
            device=device
        )
    )

    if (
        "pr_curve_path"
        not in config
    ):

        mAP = CalcTopMap(
            trn_binary.numpy(),
            tst_binary.numpy(),
            trn_label.numpy(),
            tst_label.numpy(),
            config["topK"]
        )

    else:

        print(
            "tst_binary shape:",
            tst_binary.shape
        )

        print(
            "tst_label shape:",
            tst_label.shape
        )

        print(
            "dataset_binary shape:",
            trn_binary.shape
        )

        print(
            "dataset_label shape:",
            trn_label.shape
        )

        print(
            "num_test:",
            len(
                test_loader.dataset
            )
        )

        print(
            "num_database:",
            len(
                dataset_loader.dataset
            )
        )

        mAP, cum_prec, cum_recall = (
            CalcTopMapWithPR(
                tst_binary.numpy(),
                tst_label.numpy(),

                trn_binary.numpy(),
                trn_label.numpy(),

                config["topK"]
            )
        )

        index_range = (
            num_dataset
            //
            100
        )

        index = [
            i * 100 - 1
            for i in range(
                1,
                index_range + 1
            )
        ]

        max_index = max(
            index
        )

        overflow = (
            num_dataset
            -
            index_range * 100
        )

        index = (
            index
            +
            [
                max_index + i

                for i in range(
                    1,
                    overflow + 1
                )
            ]
        )

        c_prec = (
            cum_prec[index]
        )

        c_recall = (
            cum_recall[index]
        )

        pr_data = {

            "index":
                index,

            "P":
                c_prec.tolist(),

            "R":
                c_recall.tolist()
        }

        os.makedirs(
            os.path.dirname(
                config[
                    "pr_curve_path"
                ]
            ),
            exist_ok=True
        )

        with open(
            config[
                "pr_curve_path"
            ],
            "w"
        ) as f:

            f.write(
                json.dumps(
                    pr_data
                )
            )

        print(
            "pr curve save to ",
            config[
                "pr_curve_path"
            ]
        )

    # ========================================================
    # Best result
    # ========================================================

    if mAP > Best_mAP:

        Best_mAP = mAP

        # ====================================================
        # P@N
        # ====================================================

        avg_PatN_dict = CalcMultiPatN(

            tst_binary.numpy(),
            tst_label.numpy(),

            trn_binary.numpy(),
            trn_label.numpy()
        )

        Best_avg_PatN_dict = (
            avg_PatN_dict
        )

        print(
            "Best_avg_PatN_dict:",
            Best_avg_PatN_dict
        )

        save_path_PatN = os.path.join(

            config[
                "save_dir"
            ],

            config[
                "info"
            ],

            config[
                "net_print"
            ],

            config[
                "dataset"
            ],

            "PatN",

            (
                f'{config["dataset"]}_'
                f'{bit}bits_'
                f'{mAP}'
                f'PatN.json'
            )
        )

        os.makedirs(
            os.path.dirname(
                save_path_PatN
            ),
            exist_ok=True
        )

        Best_avg_PatN_dict = {

            int(k):
                float(v)

            for k, v in (
                Best_avg_PatN_dict.items()
            )
        }

        with open(
            save_path_PatN,
            "w",
            encoding="utf-8"
        ) as f:

            f.write(
                json.dumps(
                    Best_avg_PatN_dict
                )
            )

        print(
            "P@N save to ",
            save_path_PatN
        )

        # ====================================================
        # P@(H<=2)
        # ====================================================

        avg_ph2 = CalcPatH_2(

            tst_binary.numpy(),
            tst_label.numpy(),

            trn_binary.numpy(),
            trn_label.numpy()
        )

        Best_avg_ph2 = (
            avg_ph2
        )

        ph2_data = {

            "index":
                bit,

            "ph2":
                Best_avg_ph2
        }

        save_path_ph2 = os.path.join(

            config[
                "save_dir"
            ],

            config[
                "info"
            ],

            config[
                "net_print"
            ],

            config[
                "dataset"
            ],

            "ph2",

            (
                f'{config["dataset"]}_'
                f'{bit}bits_'
                f'{mAP}'
                f'ph2.json'
            )
        )

        os.makedirs(
            os.path.dirname(
                save_path_ph2
            ),
            exist_ok=True
        )

        with open(
            save_path_ph2,
            "w"
        ) as f:

            f.write(
                json.dumps(
                    ph2_data
                )
            )

        print(
            "P@(H<=2) save to ",
            save_path_ph2
        )

        print(
            f"P@(H<=2): "
            f"{Best_avg_ph2:.4f}"
        )

        from utils.my_visualization_module import (
            visualize_hash_codes_tsne
        )

        num_samples_to_visualize = min(
            1000,
            len(
                tst_binary
            )
        )

        # -----------------------------------------------
        # 独立、确定性 visualization RNG
        # -----------------------------------------------

        visualization_seed = (
            int(
                config.get(
                    "seed",
                    2026
                )
            )
            +
            int(epoch)
            +
            int(bit) * 1000
        )

        vis_rng = (
            np.random.default_rng(
                visualization_seed
            )
        )

        indices = vis_rng.choice(

            len(
                tst_binary
            ),

            num_samples_to_visualize,

            replace=False
        )

        hash_codes_sample = (
            tst_binary.numpy()[
                indices
            ]
        )

        labels_sample = (
            tst_label.numpy()[
                indices
            ]
        )

        save_dir_visual = os.path.join(

            config[
                "save_dir"
            ],

            config[
                "info"
            ],

            config[
                "net_print"
            ],

            config[
                "dataset"
            ],

            "visualizations"
        )

        os.makedirs(
            save_dir_visual,
            exist_ok=True
        )

        visualize_hash_codes_tsne(

            hash_codes=(
                hash_codes_sample
            ),

            labels=(
                labels_sample
            ),

            title=(
                "Hash Codes Visualization\n"
                f"Dataset: "
                f"{config['dataset']}, "
                f"Bit: {bit}"
            ),

            save_path=(
                f"{save_dir_visual}/"
                f"{config['dataset']}_"
                f"{bit}bit_"
                f"epoch{epoch + 1}_"
                f"mAP{mAP:.3f}.png"
            ),

            perplexity=30
        )

        # ====================================================
        # Save best model and codes
        # ====================================================

        if (
            "save_path"
            in config
        ):

            save_path = os.path.join(

                config[
                    "save_path"
                ],

                (
                    f'{config["dataset"]}_'
                    f'{bit}bits_'
                    f'{mAP}'
                )
            )

            os.makedirs(
                save_path,
                exist_ok=True
            )

            print(
                "save in ",
                save_path
            )

            np.save(
                os.path.join(
                    save_path,
                    "tst_label.npy"
                ),
                tst_label.numpy()
            )

            np.save(
                os.path.join(
                    save_path,
                    "tst_binary.npy"
                ),
                tst_binary.numpy()
            )

            np.save(
                os.path.join(
                    save_path,
                    "trn_binary.npy"
                ),
                trn_binary.numpy()
            )

            np.save(
                os.path.join(
                    save_path,
                    "trn_label.npy"
                ),
                trn_label.numpy()
            )

            torch.save(
                net.state_dict(),

                os.path.join(
                    save_path,
                    "model.pt"
                )
            )

    print(
        f"{config['info']} "
        f"epoch:{epoch + 1} "
        f"bit:{bit} "
        f"dataset:{config['dataset']} "
        f"MAP:{mAP} "
        f"Best MAP: {Best_mAP}"
    )

    print(
        config
    )

    return (
        Best_mAP,
        mAP
    )
