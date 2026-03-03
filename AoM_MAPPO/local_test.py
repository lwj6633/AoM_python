import argparse
import random
import numpy as np
from drill.local import BPLocalRunner

# Set seeds for reproducibility
random.seed(42)
np.random.seed(42)
try:
    import tensorflow as tf
    tf.random.set_seed(42)
except ImportError:
    pass

from configs.training_config import builder, algo

parser = argparse.ArgumentParser()
parser.add_argument("--mode", "-m", help="'debug' or 'inference'", default="debug", type=str)

if __name__ == '__main__':
    args = parser.parse_args()
    # 创建本地前向推理实例
    runner = BPLocalRunner(builder, algorithm=algo)
    # runner = BPLocalRunner(builder, model_info_dict={"AoM_model":
    #                                                      {"model_file": "./models/f4v1_model/f4v1_model_55100.npz",
    #                                                       }, })

    # debug模式用于测试态势数据格式以及神经网络结构；inference模式用于本地前向推理
    if args.mode == "debug":
        stats = runner.debug(return_stats=True)
        print(stats)
    elif args.mode == "inference":
        # 通过设置一个很大的step_num来实现前向多局episode
        runner.evaluate(max_step_num=10000)
        # runner.evaluate(max_step_num=10000, is_batch_inference=False)
