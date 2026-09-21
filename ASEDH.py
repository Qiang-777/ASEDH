from utils.tools import *
import os
import torch
import torch.optim as optim
import time
import numpy as np
from scipy.linalg import hadamard  # direct import  hadamrd matrix from scipy
import random
import torch.nn.functional as F



torch.multiprocessing.set_sharing_strategy('file_system')

# ============================================================
# random seed setting
# ============================================================

def set_random_seed(seed: int = 2026, deterministic: bool = True) -> None:

    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(
            True,
            warn_only=True
        )
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def seed_worker(worker_id: int) -> None:

    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

from TransformerModel.dfformer_lasm import dfformers18

def get_config():
    config = {
        "seed": 2026,
        "deterministic": True,
        "alpha": 1.5,
        "beta": 0.1,
        "lambda": 0.0001,
        "optimizer": {"type": optim.RMSprop, "optim_params": {"lr": 1e-5, "weight_decay": 10 ** -5}},
        "info": "[ASEDH]",
        "resize_size": 256,
        "crop_size": 224,
        "batch_size": 64,
        "net": dfformers18,
        "net_print":"dfformers18",

        # "dataset": "coco",
        "dataset": "mirflickr",
        # "dataset": "nuswide_21_m",
        "epoch": 100,
        "test_map": 10,
        "save_dir":"./save",
        # "device":torch.device("cpu"),
        "device": torch.device("cuda:1"),
        "bit_list": [16],
    }
    config = config_dataset(config)
    return config

class ASEDH_Loss(torch.nn.Module):
    def __init__(self, config, bit):
        super(ASEDH_Loss, self).__init__()

        self.is_single_label = config["dataset"] not in {"nuswide_21", "nuswide_21_m", "coco", "mirflickr","flickr"}

        self.hash_targets = self.get_hash_targets(config["n_class"], bit).to(config["device"])

        self.multi_label_random_center = torch.randint(2, (bit,)).float().to(config["device"])

        self.criterion = torch.nn.BCELoss().to(config["device"])

        # Initialize self.U to store the training hash codes (for likelihood_loss calculation)
        # Initialize self.Y to store the label matrix (for likelihood_loss calculation)
        self.U = torch.zeros(config["num_train"], bit).float().to(config["device"])  # Training hash codes
        self.Y = torch.zeros(config["num_train"], config["n_class"]).float().to(config["device"])

    def forward(self, u, y, ind, config):
        u = u.tanh()
        hash_center = self.label2center(y)
        center_loss = self.criterion(0.5 * (u + 1), 0.5 * (hash_center + 1))
        Q_loss = (u.abs() - 1).pow(2).mean()

        self.U[ind, :] = u.data
        self.Y[ind, :] = y.float()

        S = (y @ y.t() > 0).float()
        sigmoid_alpha = config["alpha"]
        dot_product = sigmoid_alpha * u @ u.t()
        mask_positive = S > 0
        mask_negative = (1 - S).bool()

        neg_log_probe = dot_product + torch.log(1 + torch.exp(-dot_product)) - S * dot_product
        S1 = torch.sum(mask_positive.float())
        S0 = torch.sum(mask_negative.float())
        S = S0 + S1

        neg_log_probe[mask_positive] = neg_log_probe[mask_positive] * S / S1
        neg_log_probe[mask_negative] = neg_log_probe[mask_negative] * S / S0

        loss = torch.sum(neg_log_probe) / S

        return center_loss + config["lambda"] * Q_loss + config["alpha"] * loss
        # return center_loss + config["lambda"] * Q_loss

    def label2center(self, y):
        if self.is_single_label:
            hash_center = self.hash_targets[y.argmax(axis=1)]
        else:
            # to get sign no need to use mean, use sum here
            center_sum = y @ self.hash_targets
            random_center = self.multi_label_random_center.repeat(center_sum.shape[0], 1)
            center_sum[center_sum == 0] = random_center[center_sum == 0]
            hash_center = 2 * (center_sum > 0).float() - 1
        return hash_center

    # use algorithm 1 to generate hash centers
    def get_hash_targets(self, n_class, bit):
        H_K = hadamard(bit)
        H_2K = np.concatenate((H_K, -H_K), 0)
        hash_targets = torch.from_numpy(H_2K[:n_class]).float()

        if H_2K.shape[0] < n_class:
            hash_targets.resize_(n_class, bit)
            for k in range(20):
                for index in range(H_2K.shape[0], n_class):
                    ones = torch.ones(bit)
                    # Bernouli distribution
                    sa = random.sample(list(range(bit)), bit // 2)
                    ones[sa] = -1
                    hash_targets[index] = ones
                # to find average/min  pairwise distance
                c = []
                for i in range(n_class):
                    for j in range(n_class):
                        if i < j:
                            TF = sum(hash_targets[i] != hash_targets[j])
                            c.append(TF)
                c = np.array(c)

                # choose min(c) in the range of K/4 to K/3
                # see in https://github.com/yuanli2333/Hadamard-Matrix-for-hashing/issues/1
                # but it is hard when bit is  small
                if c.min() > bit / 4 and c.mean() >= bit / 2:
                    print(c.min(), c.mean())
                    break
        return hash_targets

# 评估推理速度
def evaluate_inference_speed(model, test_loader, device):
    model.eval()  # 设置为评估模式
    total_time = 0
    total_samples = 0

    with torch.no_grad():  # 禁止梯度计算，节省内存
        for images, labels, _ in test_loader:
            images = images.to(device)

            start_time = time.time()  # 记录开始时间
            outputs = model(images)  # 执行推理
            end_time = time.time()  # 记录结束时间

            total_time += end_time - start_time  # 累加时间
            total_samples += images.size(0)  # 累加样本数量

    # 计算每个样本的平均推理时间
    avg_inference_time = total_time / total_samples
    # 计算吞吐量（每秒处理的样本数）
    throughput = total_samples / total_time

    return avg_inference_time, throughput

# ========== EncodingTime ==========
def calculate_encoding_total_time(model, test_loader, device):

    model.eval()

    all_codes = []

    torch.cuda.synchronize()
    start = time.time()

    with torch.no_grad():

        for images, _, _ in test_loader:

            images = images.to(device)

            feats = model(images)

            hash_codes = torch.sign(feats)

            hash_codes = hash_codes.cpu().numpy()

            all_codes.append(hash_codes)

    all_codes = np.concatenate(all_codes, axis=0)

    torch.cuda.synchronize()
    end = time.time()

    total_encoding_time = end - start

    avg_encoding_time = total_encoding_time / len(test_loader.dataset)

    return total_encoding_time, avg_encoding_time

def train_val(config, bit):

    seed = int(config.get("seed", 2026))
    deterministic = bool(
        config.get("deterministic", True)
    )

    set_random_seed(
        seed=seed,
        deterministic=deterministic,
    )

    data_loader_generator = torch.Generator()
    data_loader_generator.manual_seed(seed)

    config["worker_init_fn"] = seed_worker
    config["data_loader_generator"] = (
        data_loader_generator
    )

    print(
        f"Random seed: {seed}, "
        f"deterministic: {deterministic}"
    )

    device = config["device"]
    train_loader, test_loader, dataset_loader, num_train, num_test, num_dataset = get_data(config)
    config["num_train"] = num_train
    net = config["net"](hash_bit=bit).to(device)

    optimizer = config["optimizer"]["type"](net.parameters(), **(config["optimizer"]["optim_params"]))

    criterion = ASEDH_Loss(config, bit)

    Best_mAP = 0

    map_idx = [i * 10 for i in range(1, 16)]
    loss_idx = [i + 1 for i in range(config["epoch"])]
    map_rec = []
    los_rec = []
    time_rec = []

    total_train_time = 0

    for epoch in range(config["epoch"]):

        current_time = time.strftime('%H:%M:%S', time.localtime(time.time()))

        print("%s[%2d/%2d][%s] bit:%d, dataset:%s, training...." % (
            config["info"], epoch + 1, config["epoch"], current_time, bit, config["dataset"]), end="")

        net.train()

        train_loss = 0
        epoch_train_time = 0
        for image, label, ind in train_loader:
            image = image.to(device)
            label = label.to(device)

            # torch.cuda.synchronize()
            start = time.time()

            optimizer.zero_grad()
            u = net(image)

            loss = criterion(u, label.float(), ind, config)

            loss.backward()
            optimizer.step()

            # torch.cuda.synchronize()
            end = time.time()
            epoch_train_time += end - start

            train_loss += loss.item()

        cos_time = epoch_train_time
        total_train_time += epoch_train_time

        train_loss = train_loss / len(train_loader)


        print("time cost: %.3f" % (cos_time))
        time_rec.append(cos_time)

        allocated_memory = torch.cuda.memory_allocated(device) / 1024 ** 2  # 单位 MB
        cached_memory = torch.cuda.memory_reserved(device) / 1024 ** 2  # 单位 MB
        print(f"Allocated memory: {allocated_memory:.2f} MB")
        print(f"Cached memory: {cached_memory:.2f} MB")

        avg_inference_time, throughput = evaluate_inference_speed(net, test_loader, device)
        print(f"Average inference time: {avg_inference_time:.4f} seconds per sample")
        print(f"Throughput: {throughput:.2f} samples per second")

        # if (epoch == config["epoch"] - 1):
        time_data = {
            "index": loss_idx,
            "loss": time_rec
        }
        os.makedirs(os.path.dirname(config["time_path"]), exist_ok=True)
        with open(config["time_path"], 'w') as f:
            f.write(json.dumps(time_data))

        los_rec = los_rec + [train_loss]

        loss_data = {
            "index": loss_idx,
            "loss": los_rec
        }
        print("loss_path:", config["loss_path"])
        os.makedirs(os.path.dirname(config["loss_path"]), exist_ok=True)
        with open(config["loss_path"], 'w') as f:
            f.write(json.dumps(loss_data))

        if (epoch + 1) % config["test_map"] == 0:
            Best_mAP,mAP = validate(config, Best_mAP, test_loader, dataset_loader, net, bit, epoch, num_dataset)
            print(f'第{epoch + 1}轮训练，mAP:{mAP:.3f}')
            map_rec = map_rec + [mAP]
            map_data = {
                "index": map_idx,
                "mAP": map_rec
            }
            print("map_path:", config["map_path"])
            os.makedirs(os.path.dirname(config["map_path"]), exist_ok=True)
            with open(config["map_path"], 'w') as f:
                f.write(json.dumps(map_data))


    print("total_train_time: %.3f s" % (total_train_time))
    total_encoding_time, avg_encoding_time = calculate_encoding_total_time(net, dataset_loader, device)
    print("total_encoding_time: %.3f s" % (total_encoding_time))
    print("avg_encoding_time: %.3f s" % (avg_encoding_time))

    time_result = {
        "bit": bit,
        "TrainingTime": total_train_time,
        "EncodingTime": total_encoding_time
    }
    time_save_path = f"save/{config['info']}/{config['net_print']}/{config['dataset']}/time_result_bit{bit}.json"
    os.makedirs(os.path.dirname(time_save_path), exist_ok=True)
    with open(time_save_path, "w") as f:
        json.dump(time_result, f, indent=4)

if __name__ == "__main__":
    config = get_config()
    print(config)
    for bit in config["bit_list"]:
        config["pr_curve_path"] = f"save/{config['info']}/{config['net_print']}/{config['dataset']}/pr_{config['info']}/pr_{config['dataset']}_{bit}.json"
        config["time_path"] = f"save/{config['info']}/{config['net_print']}/{config['dataset']}/time_{config['info']}/time_{config['dataset']}_{bit}.json"
        config["loss_path"] = f"save/{config['info']}/{config['net_print']}/{config['dataset']}/loss_{config['info']}/loss_{config['dataset']}_{bit}.json"
        config["map_path"] = f"save/{config['info']}/{config['net_print']}/{config['dataset']}/map_{config['info']}/map_{config['dataset']}_{bit}.json"
        config["save_path"] = f"save/{config['info']}/{config['net_print']}/{config['dataset']}/ckp_{config['info']}/"

        train_val(config, bit)