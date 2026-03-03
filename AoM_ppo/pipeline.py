from drill.pipeline.interface import ObsData, ActionData, History


def reward_handler(data: ObsData, history: History):
    """
    实现奖励函数，并根据态势数据计算当前奖励

    :param data: 原始态势信息
    :param history: 历史信息
    :return: 智能体当前获得奖励
    """
    # 在f4v1样例中，环境返回值包括了原始奖励，则在奖励计算时，可以直接使用环境奖励
    extra_info_dict = data.extra_info_dict
    if (extra_info_dict is None) or ('reward' not in extra_info_dict) or (not extra_info_dict):
        return {'reward': 0}
    else:
        return {'reward': extra_info_dict['reward']}


def feature_handler(data: ObsData, history: History):
    """
    o2s，实现态势信息到神经网络输入信息的数据转换

    :param data: 原始态势信息
    :param history: 历史信息
    :return: 神经网络输入数据
    """
    # 对于单智能体，直接使用所有的观测数据
    ul_info = []
    dl_info = []
    ft_info = []
    machines_info = {}

    # 处理所有队列信息
    if 'queue_ul' in data.obs and data.obs['queue_ul']:
        for item in data.obs['queue_ul']:
            # 确保所有值都是标量数字类型
            ul_info.append({
                'machine_index': float(item['machine_index']) if hasattr(item['machine_index'], '__len__') and len(item['machine_index']) == 1 else 
                                item['machine_index'].item() if hasattr(item['machine_index'], 'item') else item['machine_index'],
                'model_index': float(item['model_index']) if hasattr(item['model_index'], '__len__') and len(item['model_index']) == 1 else 
                              item['model_index'].item() if hasattr(item['model_index'], 'item') else item['model_index'],
                'data_full': float(item['data_full']) if hasattr(item['data_full'], '__len__') and len(item['data_full']) == 1 else 
                            item['data_full'].item() if hasattr(item['data_full'], 'item') else item['data_full']
            })

    if 'queue_dl' in data.obs and data.obs['queue_dl']:
        for item in data.obs['queue_dl']:
            dl_info.append({
                'machine_index': float(item['machine_index']) if hasattr(item['machine_index'], '__len__') and len(item['machine_index']) == 1 else 
                                item['machine_index'].item() if hasattr(item['machine_index'], 'item') else item['machine_index'],
                'model_index': float(item['model_index']) if hasattr(item['model_index'], '__len__') and len(item['model_index']) == 1 else 
                              item['model_index'].item() if hasattr(item['model_index'], 'item') else item['model_index'],
                'data_lora': float(item['data_lora']) if hasattr(item['data_lora'], '__len__') and len(item['data_lora']) == 1 else 
                            item['data_lora'].item() if hasattr(item['data_lora'], 'item') else item['data_lora']
            })

    if 'queue_ft' in data.obs and data.obs['queue_ft']:
        for item in data.obs['queue_ft']:
            ft_info.append({
                'machine_index': float(item['machine_index']) if hasattr(item['machine_index'], '__len__') and len(item['machine_index']) == 1 else 
                                item['machine_index'].item() if hasattr(item['machine_index'], 'item') else item['machine_index'],
                'model_index': float(item['model_index']) if hasattr(item['model_index'], '__len__') and len(item['model_index']) == 1 else 
                              item['model_index'].item() if hasattr(item['model_index'], 'item') else item['model_index'],
                'data_samples': float(item['data_samples']) if hasattr(item['data_samples'], '__len__') and len(item['data_samples']) == 1 else 
                               item['data_samples'].item() if hasattr(item['data_samples'], 'item') else item['data_samples']
            })

    # 处理机器信息
    if 'machines_info' in data.obs:
        machines_info = {
            'models_state': data.obs['machines_info']['models_state'],
        }

    name2feature = {
        'queue_ul': ul_info,
        'queue_dl': dl_info,
        'queue_ft': ft_info,
        'machines_info': machines_info,
        # 'x_mask': {"x_mask_inputs": [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]}, # mask信息也要通过feature_handler统一传输
    }
    # print("name2feature", name2feature)
    # history.agents_history[data.agent_name] = name2feature # 如果想将obs数据传到action_handler中，可通过该方式实现
    return name2feature


def action_handler(data: ActionData, history: History) -> ActionData:
    """
    a2c，实现网络输出到智能体动作的转换
    注：data.action会用于训练，目前版本不建议a2c在该模块实现，后续版本会对该部分进行修正

    :param data: 原始神经网络输出
    :param history: 历史信息
    :return: 解析后的动作
    """
    # print("data", data)
    # f4v1样例中，环境可以直接接受神经网络输出值，则不需要做动作映射处理
    # data.action.pop('action_x')   # 如果想令某个动作头不参与训练，即valid_action为false，则可以通过该方式实现
    return data