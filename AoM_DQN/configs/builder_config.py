from lib.algo.dqn.dqn_builder import DQNBuilder
from env_interface import AoMEnv
from drill.pipeline.agent_pipeline import AgentPipeline, HandlerSpecies
from drill.pipeline import GlobalPipeline
from pipeline import feature_handler, reward_handler, action_handler
from configs.network_config import queue_UL_feature_set, queue_DL_feature_set, queue_FT_feature_set, target_feature_set
from configs.network_config import model_config


# env 配置，如果需要对环境进行配置，可以通过params传递相应参数，并在env创建时使用
env = {"class": AoMEnv, "params": {}}

# 智能体名称
AGENT_NAMES = ['ES0', 'ES1', 'ES2', 'ES3', 'ES4']

# pipeline 配置
pipeline = {
    # 根据pipeline中实现的feature_handler，action_handler，reward_handler等函数配置智能体训练pipeline
    "AoM_pipeline": {
        "class": AgentPipeline,
        "params": {
            "handler_dict": {
                HandlerSpecies.FEATURE: (feature_handler, [
                    queue_UL_feature_set,
                    queue_DL_feature_set,
                    queue_FT_feature_set,
                    target_feature_set,
                ]),
                HandlerSpecies.REWARD: reward_handler,
                HandlerSpecies.ACTION: action_handler,
            },
            "batch_config": {
                "gamma": 0.99,
                "lamb": 0.95,
            }
        },
    },
}

# 智能体与神经网络模型映射关系，支持多智能体
agents = {
    'ES0': {
        "model": "AoM_model",          # 选择智能体对应网络模型
        "pipeline": "AoM_pipeline"     # 选择对应pipeline配置
    },
    'ES1': {
        "model": "AoM_model",
        "pipeline": "AoM_pipeline"
    },
    'ES2': {
        "model": "AoM_model",
        "pipeline": "AoM_pipeline"
    },
    'ES3': {
        "model": "AoM_model",
        "pipeline": "AoM_pipeline"
    },
    'ES4': {
        "model": "AoM_model",
        "pipeline": "AoM_pipeline"
    }
}

builder = DQNBuilder(agents, model_config, env, pipeline)