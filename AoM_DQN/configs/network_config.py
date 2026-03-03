from drill.feature import VectorFeature, PlainFeature, OnehotFeature, RangedFeature
from drill.feature import CommonFeatureSet, EntityFeatureSet
from drill.model.tf.network.encoder import EntityEncoder, CommonEncoder, encoder_pooling
from drill.model.tf.network.aggregator import GRUAggregator, DenseAggregator, LSTMAggregator
from drill.model.tf.network.decoder import CategoricalDecoder, SingleSelectiveDecoder, UnorderedMultiSelectiveDecoder, \
    OrderedMultipleSelectiveDecoder, GaussianDecoder
from drill.model.tf.network.layer import ValueApproximator
from dqn_net import DQNNetwork
from lib.algo.dqn.dqn_model import DQNModel
from AoM_env.env_def import *

# feature 配置
# 每个ES的私有态势，包括三个队列，长度可变
queue_UL_feature_set = EntityFeatureSet(
    name='queue_ul',
    max_length = 1,
    feature_dict={
        'machine_index': PlainFeature(),
        'model_index': PlainFeature(),
        'data_full': PlainFeature(),
    },
)
queue_DL_feature_set = EntityFeatureSet(
    name='queue_dl',
    max_length = 1,
    feature_dict={
        'machine_index': PlainFeature(),
        'model_index': PlainFeature(),
        'data_lora': PlainFeature(),
    },
)
queue_FT_feature_set = EntityFeatureSet(
    name='queue_ft',
    max_length = 1,
    feature_dict={
        'machine_index': PlainFeature(),
        'model_index': PlainFeature(),
        'data_samples': PlainFeature(),
    },
)

# 公共的态势，当前的模型状态
target_feature_set = CommonFeatureSet(
    name='machines_info',
    feature_dict={
        'models_state': VectorFeature(NUM_MACHINES * NUM_MODELS),  # 所有设备中模型状态
    }
)

# feature输入
encoders = {
    queue_DL_feature_set.name: {
        "class": EntityEncoder,
        "params": {
            "hidden_layer_sizes": [64, 128],  # 隐藏层参数
            "transformer": None,  # transformer参数
            "pooling": encoder_pooling.Max(),  # 池化方法，可选 Max() 或 Attention(num_query, num_head, head_size)
        },
        "inputs": queue_DL_feature_set  # 输入特征配置
    },
    queue_UL_feature_set.name: {
        "class": EntityEncoder,
        "params": {
            "hidden_layer_sizes": [64, 128],
            "transformer": None,
            "pooling": encoder_pooling.Max(),
        },
        "inputs": queue_UL_feature_set
    },
    queue_FT_feature_set.name: {
        "class": EntityEncoder,
        "params": {
            "hidden_layer_sizes": [64, 128],
            "transformer": None,
            "pooling": encoder_pooling.Max(),
        },
        "inputs": queue_FT_feature_set
    },
    target_feature_set.name: {
        "class": CommonEncoder,
        "params": {
            "hidden_layer_sizes": [64, 128],
        },
        "inputs": target_feature_set
    }
}


# action输出
decoders = {
    "choose_ft": {
        "class": CategoricalDecoder,
        "params": {
            "n": NUM_MACHINES * NUM_MODELS,
            "hidden_layer_sizes": [256, 128],
        },
    },
    "power_k": {
        "class": GaussianDecoder,
        "params": {
            "n": 1,
            "hidden_layer_sizes": [256, 128],
        },
    },
    "power_n": {
        "class": GaussianDecoder,
        "params": {
            "n": 1,
            "hidden_layer_sizes": [256, 128],
        },
    },
}



# network 配置，将定义好的编码器、聚合器、解码器、价值评估网络进行组合
network = {
    "class": DQNNetwork,
    "params": {
        "action_num": NUM_MACHINES * NUM_MODELS + 2,
    }
}

# model 配置
model_config = {
    "AoM_model": {
        "class": DQNModel,  # 选用最佳实践推荐的模型，基于ppo的CommanderModel
        "params": {
            "network": network,  # 神经网络结构
            "target_network": network,  # 目标网络结构
            # "sync": False,            # 2152：是否开启同步模式，默认为False，即异步训练；True则为同步训练
            # "sync_interval": 10,      # 2152：若选择同步训练模式，则需设定模型同步间隔，默认为10次权重更新-同步模型1次（清空buffer）
            "optimizer_config": {"class_name": 'Adam', "config": {"learning_rate": 2e-4}},  # 学习率
            # "clip_param": 0.3,  # 为了训练稳定，限制新旧 policy network 的差距
            # "vf_clip_param": 10.,  # 为了训练稳定，限制 value network 的差距
            # "vf_loss_coef": 1.,  # value loss 的 scale factor（影响因子）, 为 1 则不 scale
            # "entropy_coef": 0.1,  # entropy loss 的 scale factor（影响因子）, 为 1 则不 scale
        },
        # 模型存储参数
        "save": {
            "interval": 1000,  # 模型存储间隔，即网络更新多少次存储一次模型
        },
        # 模型加载参数，不设置则默认不进行预训练模型加载
        # "load": {
        #     "model_file": "models/f4v1x_model/f4v1x_model_200.npz",   # 预训练模型存储路径
        # }
    },

}