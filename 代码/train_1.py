import argparse
import math
import time
import random
import torch
import torch.nn as nn
from test_model.FEWT_BIMamba import Model
import importlib
from Save_result import show_pred
from util import *
from trainer import Optim
import pandas as pd
from metrics import *
from net import gtnet
import os
from get_config import get_config
from Save_result_multipredict import show_pred_final
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use('Agg')
import warnings

warnings.filterwarnings("ignore")

# 添加安全全局变量支持
torch.serialization.add_safe_globals([Model])

test_model_name = ('fewtbimamba')
config = get_config(test_model_name)
pred_length = config.pred_len
seq_len = config.seq_len
save_name = f'{test_model_name}_{pred_length}_{seq_len}'

# 创建输出目录
path1 = f'./output/{save_name}/result/'
if not os.path.exists(path1):
    os.makedirs(path1)

path2 = f'./output/{save_name}/model/'
if not os.path.exists(path2):
    os.makedirs(path2)

path3 = f'./output/{save_name}/assets/'
if not os.path.exists(path3):
    os.makedirs(path3)


def evaluate_detailed(data, X, Y, model, evaluateL2, evaluateL1, batch_size, load_names=None):
    """详细评估函数，分别计算每种负荷的指标"""
    if load_names is None:
        load_names = ['冷负荷', '热负荷', '电负荷']

    model.eval()
    predict = None
    test = None

    for X_batch, Y_batch in data.get_batches(X, Y, batch_size, False):
        X_batch = torch.unsqueeze(X_batch, dim=1)
        X_batch = X_batch.transpose(2, 3)
        with torch.no_grad():
            output = model(X_batch)
        output = torch.squeeze(output)

        if len(output.shape) == 1:
            output = output.unsqueeze(dim=0)
        if predict is None:
            predict = output
            test = Y_batch
        else:
            predict = torch.cat((predict, output))
            test = torch.cat((test, Y_batch))

    scale = data.scale.expand(predict.size(0), predict.size(1), 3).cpu().numpy()
    predict_np = predict.data.cpu().numpy() * scale
    test_np = test.data.cpu().numpy() * scale

    # 计算总体指标
    overall_mape = MAPE(predict_np, test_np)
    overall_mae = MAE(predict_np, test_np)
    overall_rmse = RMSE(predict_np, test_np)

    # 计算总体相关系数
    sigma_p = predict_np.std(axis=0)
    sigma_g = test_np.std(axis=0)
    mean_p = predict_np.mean(axis=0)
    mean_g = test_np.mean(axis=0)
    index = (sigma_g != 0)
    overall_correlation = ((predict_np - mean_p) * (test_np - mean_g)).mean(axis=0) / (sigma_p * sigma_g)
    overall_correlation = (overall_correlation[index]).mean()

    overall_metrics = {
        'mae': overall_mae,
        'mape': overall_mape,
        'rmse': overall_rmse,
        'correlation': overall_correlation
    }

    # 计算分负荷指标
    detailed_metrics = {}
    num_loads = min(3, predict_np.shape[2])

    for i in range(num_loads):
        load_name = load_names[i] if i < len(load_names) else f'负荷_{i + 1}'

        pred_single = predict_np[:, :, i]
        true_single = test_np[:, :, i]

        mae_single = MAE(pred_single, true_single)
        mape_single = MAPE(pred_single, true_single)
        rmse_single = RMSE(pred_single, true_single)

        sigma_p_single = pred_single.std()
        sigma_g_single = true_single.std()
        if sigma_g_single != 0:
            corr_single = ((pred_single - pred_single.mean()) * (true_single - true_single.mean())).mean() / (
                        sigma_p_single * sigma_g_single)
        else:
            corr_single = 0.0

        ss_res = np.sum((true_single - pred_single) ** 2)
        ss_tot = np.sum((true_single - true_single.mean()) ** 2)
        r2_single = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

        detailed_metrics[load_name] = {
            'mae': mae_single,
            'mape': mape_single,
            'rmse': rmse_single,
            'correlation': corr_single,
            'r2': r2_single
        }

    return overall_metrics, detailed_metrics


def evaluate(data, X, Y, model, evaluateL2, evaluateL1, batch_size):
    """原始评估函数"""
    model.eval()
    predict = None
    test = None

    for X, Y in data.get_batches(X, Y, batch_size, False):
        X = torch.unsqueeze(X, dim=1)
        X = X.transpose(2, 3)
        with torch.no_grad():
            output = model(X)
        output = torch.squeeze(output)
        if len(output.shape) == 1:
            output = output.unsqueeze(dim=0)
        if predict is None:
            predict = output
            test = Y
        else:
            predict = torch.cat((predict, output))
            test = torch.cat((test, Y))

    scale = data.scale.expand(predict.size(0), predict.size(1), 3).cpu().numpy()
    predict = predict.data.cpu().numpy()
    Ytest = test.data.cpu().numpy()
    mape = MAPE(predict * scale, Ytest * scale)
    mae = MAE(predict * scale, Ytest * scale)
    rmse = RMSE(predict * scale, Ytest * scale)

    sigma_p = (predict).std(axis=0)
    sigma_g = (Ytest).std(axis=0)
    mean_p = predict.mean(axis=0)
    mean_g = Ytest.mean(axis=0)
    index = (sigma_g != 0)
    correlation = ((predict - mean_p) * (Ytest - mean_g)).mean(axis=0) / (sigma_p * sigma_g)
    correlation = (correlation[index]).mean()
    return mae, mape, correlation, rmse


def train(data, X, Y, model, criterion, optim, batch_size):
    """训练函数"""
    model.train()
    total_loss = 0
    total_mae_loss = 0
    iter = 0

    for X, Y in data.get_batches(X, Y, batch_size, True):
        model.zero_grad()
        tx = X
        ty = Y
        tx = torch.squeeze(tx).transpose(1, 2)

        output = model(tx)
        output = torch.squeeze(output)
        scale = data.scale.expand(output.size(0), output.size(1), 3)

        loss = mape_loss(ty * scale, output * scale)
        loss_mae = MAE((ty * scale).cpu().detach().numpy(), (output * scale).cpu().detach().numpy())

        loss.backward()
        total_loss += loss.item()
        total_mae_loss += loss_mae.item()
        grad_norm = optim.step()
        iter += 1

    return total_loss / iter, total_mae_loss / iter


def count_parameters(model, only_trainable=False):
    """参数统计函数"""
    if only_trainable:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    else:
        _dict = {}
        for _, param in enumerate(model.named_parameters()):
            total_params = param[1].numel()
            k = param[0].split('.')[0]
            if k in _dict.keys():
                _dict[k] += total_params
            else:
                _dict[k] = 0
                _dict[k] += total_params

        total_param = sum(p.numel() for p in model.parameters())
        bytes_per_param = 1
        total_bytes = total_param * bytes_per_param
        total_megabytes = total_bytes / (1024 * 1024)
        return total_param, total_megabytes, _dict


def print_detailed_results(overall_metrics, detailed_metrics, epoch=None, phase="test"):
    """打印详细结果"""
    if epoch is not None:
        print(f"\n=== Epoch {epoch} {phase.upper()} Results ===")
    else:
        print(f"\n=== Final {phase.upper()} Results ===")

    print(f"Overall - MAE: {overall_metrics['mae']:.4f}, MAPE: {overall_metrics['mape']:.4f}, "
          f"RMSE: {overall_metrics['rmse']:.4f}, Correlation: {overall_metrics['correlation']:.4f}")

    print("\nDetailed Results by Load Type:")
    print("-" * 70)
    print(f"{'Load Type':<12} {'MAE':<8} {'MAPE':<8} {'RMSE':<8} {'Corr':<8} {'R²':<8}")
    print("-" * 70)

    for load_name, metrics in detailed_metrics.items():
        print(f"{load_name:<12} {metrics['mae']:<8.4f} {metrics['mape']:<8.4f} "
              f"{metrics['rmse']:<8.4f} {metrics['correlation']:<8.4f} {metrics['r2']:<8.4f}")

    print("-" * 70)


def save_detailed_results_to_file(filepath, overall_metrics, detailed_metrics, epoch=None, phase="test"):
    """保存详细结果到文件"""
    with open(filepath, 'a', encoding='utf-8') as f:
        if epoch is not None:
            f.write(f"\n=== Epoch {epoch} {phase.upper()} Results ===\n")
        else:
            f.write(f"\n=== Final {phase.upper()} Results ===\n")

        f.write(f"Overall - MAE: {overall_metrics['mae']:.4f}, MAPE: {overall_metrics['mape']:.4f}, "
                f"RMSE: {overall_metrics['rmse']:.4f}, Correlation: {overall_metrics['correlation']:.4f}\n")

        f.write("\nDetailed Results by Load Type:\n")
        f.write("-" * 70 + "\n")
        f.write(f"{'Load Type':<12} {'MAE':<8} {'MAPE':<8} {'RMSE':<8} {'Corr':<8} {'R²':<8}\n")
        f.write("-" * 70 + "\n")

        for load_name, metrics in detailed_metrics.items():
            f.write(f"{load_name:<12} {metrics['mae']:<8.4f} {metrics['mape']:<8.4f} "
                    f"{metrics['rmse']:<8.4f} {metrics['correlation']:<8.4f} {metrics['r2']:<8.4f}\n")

        f.write("-" * 70 + "\n")


# 参数设置
parser = argparse.ArgumentParser(description='PyTorch Time series forecasting')
parser.add_argument('--data', type=str, default='./data/dataset_input_jiuzheng.csv',
                    help='location of the data file')
parser.add_argument('--save', type=str, default=f'./output/{save_name}/model/model_lnn.pt',
                    help='path to save the final model')
parser.add_argument('--optim', type=str, default='adam')
parser.add_argument('--L1Loss', type=bool, default=True)
parser.add_argument('--normalize', type=int, default=2)
parser.add_argument('--device', type=str, default='cuda:0', help='')
parser.add_argument('--seq_in_len', type=int, default=config.seq_len, help='input sequence length')
parser.add_argument('--seq_out_len', type=int, default=config.pred_len, help='output sequence length')
parser.add_argument('--horizon', type=int, default=config.pred_len)
parser.add_argument('--batch_size', type=int, default=config.batchsize, help='batch size')
parser.add_argument('--lr', type=float, default=config.lr, help='learning rate')
parser.add_argument('--weight_decay', type=float, default=0.00001, help='weight decay rate')
parser.add_argument('--clip', type=int, default=5, help='clip')
parser.add_argument('--epochs', type=int, default=config.epochs, help='')

args = parser.parse_args()
device = torch.device(args.device)
torch.set_num_threads(3)


def fix_seed(seed):
    """固定随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


def plow(data, X, Y, model, batch_size):
    """获取所有预测结果"""
    model.eval()
    all_predict_value = 0
    all_y_true = 0
    num = 0

    for X, Y in data.get_batches(X, Y, batch_size, False):
        X = torch.unsqueeze(X, dim=1)
        X = X.transpose(2, 3)
        with torch.no_grad():
            output = model(X)
        output = torch.squeeze(output)
        scale = data.scale.expand(output.size(0), output.size(1), 3)
        y_true = Y * scale
        predict_value = output * scale

        if num == 0:
            all_predict_value = predict_value
            all_y_true = y_true
        else:
            all_predict_value = torch.cat([all_predict_value, predict_value], dim=0)
            all_y_true = torch.cat([all_y_true, y_true], dim=0)
        num = num + 1

    return all_y_true, all_predict_value


def main():
    seed = 20
    fix_seed(seed)
    test_mae_history = []
    load_names = ['冷负荷', '热负荷', '电负荷']

    # 数据加载
    fin = open(args.data)
    rawdat = np.loadtxt(fin, delimiter=',', skiprows=1)
    print(f"Raw data shape: {rawdat.shape}")

    Data = DataLoaderS(args.data, 0.8, 0.1, device, args.horizon, args.seq_in_len, args.normalize)

    # 模型创建
    model = Model(config)
    model = model.to(device)

    # FLOPs计算
    # try:
    #     from ptflops import get_model_complexity_info
    #     flops, params = get_model_complexity_info(
    #         model, (12, config.seq_len), as_strings=True,
    #         print_per_layer_stat=False, verbose=False)
    #     print(f'FLOPs: {flops}, Parameters: {params}')
    # except Exception as e:
    #     print(f"FLOPs calculation failed: {e}")
    #     total_params = sum(p.numel() for p in model.parameters())
    #     params = f"{total_params:,}"
    #     flops = "计算失败"
    #     print(f'Total parameters: {params}')

    # 参数统计
    total_param, total_megabytes, _dict = count_parameters(model)
    print(f"Total megabytes: {total_megabytes:.2f}M")
    print(f"Total parameters: {total_param:,}")

    # 损失函数
    if args.L1Loss:
        criterion = nn.L1Loss(size_average=False).to(device)
    else:
        criterion = nn.MSELoss(size_average=False).to(device)
    evaluateL2 = nn.MSELoss(size_average=False).to(device)
    evaluateL1 = nn.L1Loss(size_average=False).to(device)

    # 优化器
    best_val = 10000000
    optim = Optim(
        model.parameters(), args.optim, config.lr, args.clip, 'min',
        config.weightdecay, config.decaypatience, lr_decay=args.weight_decay)

    # 训练循环
    try:
        print('Begin training...')
        for epoch in range(1, args.epochs + 1):
            epoch_start_time = time.time()

            # 训练
            train_loss, train_mae_loss = train(Data, Data.train[0], Data.train[1][:, :, :3],
                                               model, criterion, optim, args.batch_size)

            # 验证评估
            val_overall, val_detailed = evaluate_detailed(Data, Data.valid[0], Data.valid[1][:, :, :3],
                                                          model, evaluateL2, evaluateL1,
                                                          args.batch_size, load_names)
            optim.lronplateau(val_overall['mape'])

            # 输出训练信息
            print(f'| end of epoch {epoch:3d} | time: {(time.time() - epoch_start_time):5.2f}s | '
                  f'train_mape_loss {train_loss:5.4f} | train_mae_loss {train_mae_loss:5.4f} | '
                  f'valid mae {val_overall["mae"]:5.4f} | valid mape {val_overall["mape"]:5.4f} | '
                  f'valid corr {val_overall["correlation"]:5.4f} | learning rate {optim.optimizer.param_groups[0]["lr"]:f}')

            # 保存模型
            try:
                torch.save(model.state_dict(), args.save.replace('.pt', '_state_dict.pt'))
                torch.save(model, args.save, _use_new_zipfile_serialization=False)
            except Exception as e:
                print(f"Model saving warning: {e}")
                torch.save({'model_state_dict': model.state_dict(), 'config': config},
                           args.save.replace('.pt', '_backup.pt'))

            best_val = val_overall['mape']

            # 测试评估（每个epoch）
            if epoch % 1 == 0:
                test_overall, test_detailed = evaluate_detailed(Data, Data.test[0], Data.test[1][:, :, :3],
                                                                model, evaluateL2, evaluateL1,
                                                                args.batch_size, load_names)
                test_mae_history.append(test_overall['mae'])

                print(f"test mae {test_overall['mae']:5.4f} | test mape {test_overall['mape']:5.4f} | "
                      f"test corr {test_overall['correlation']:5.4f} | test rmse {test_overall['rmse']:5.4f}")

                # 每10个epoch详细输出一次
                if epoch % 10 == 0:
                    print_detailed_results(test_overall, test_detailed, epoch, "test")
                    save_detailed_results_to_file(f'./output/{save_name}/result/detailed_results.txt',
                                                  test_overall, test_detailed, epoch, "test")

    except KeyboardInterrupt:
        print('-' * 89)
        print('Exiting from training early')

    # 加载最佳模型
    try:
        with open(args.save, 'rb') as f:
            model = torch.load(f, weights_only=False)
    except Exception as e:
        print(f"Loading with torch.load failed: {e}")
        try:
            state_dict_path = args.save.replace('.pt', '_state_dict.pt')
            if os.path.exists(state_dict_path):
                model = Model(config).to(device)
                model.load_state_dict(torch.load(state_dict_path, weights_only=True))
                print("Loaded model from state_dict")
        except Exception as e2:
            print(f"State dict loading also failed: {e2}")
            print("Using current model for final evaluation")

    # 最终详细评估
    final_overall, final_detailed = evaluate_detailed(Data, Data.test[0], Data.test[1][:, :, :3],
                                                      model, evaluateL2, evaluateL1,
                                                      args.batch_size, load_names)

    print_detailed_results(final_overall, final_detailed, None, "final test")
    save_detailed_results_to_file(f'./output/{save_name}/result/detailed_results.txt',
                                  final_overall, final_detailed, None, "final test")

    # 保存预测结果
    try:
        all_y_true, all_predict_value = plow(Data, Data.test[0], Data.test[1][:, :, :3], model, args.batch_size)

        torch.save(all_y_true, f'./output/{save_name}/result/all_y_true.pt')
        torch.save(all_predict_value, f'./output/{save_name}/result/all_predict_value.pt')

        all_y_true_np = all_y_true.cpu().numpy()
        all_predict_value_np = all_predict_value.cpu().numpy()

        np.save(f'./output/{save_name}/result/all_y_true.npy', all_y_true_np)
        np.save(f'./output/{save_name}/result/all_predict_value.npy', all_predict_value_np)

        show_pred(all_y_true_np, all_predict_value_np, config.pred_len, save_name)
        print('=' * 50 + 'final result' + '=' * 50)
        show_pred_final(all_y_true_np, all_predict_value_np, config.pred_len, save_name)

    except Exception as e:
        print(f"Result processing failed: {e}")

    # 绘制训练曲线
    try:
        plt.figure(figsize=(10, 6))
        plt.plot(range(1, len(test_mae_history) + 1), test_mae_history, label='Test MAE')
        plt.xlabel('Epoch')
        plt.ylabel('Test MAE')
        plt.title('Test MAE per Epoch')
        plt.legend()
        plt.grid(True)
        plt.savefig(f'{path3}/test_mae_curve.png')
        plt.close()
    except Exception as e:
        print(f"Plot saving failed: {e}")

    return final_overall['mae'], final_overall['mape'], final_overall['correlation']


if __name__ == "__main__":
    main()