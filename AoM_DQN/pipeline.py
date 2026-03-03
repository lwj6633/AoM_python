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
    ul_info, dl_info, ft_info, machines_info = [], [], [], []
    for k, v in data.obs.items():
        if k == 'machines_info':
            machines_info = {
                'models_state': v['models_state'],
            }
            continue
        if k[-1] == data.agent_name[-1]:
            if k =='queue_ul':
                ul_info = {
                    'machine_index': v['machine_index'],
                    'model_index': v['model_index'],
                    'data_full': v['data_full'],
                }
                dl_info = {
                    'machine_index': v['machine_index'],
                    'model_index': v['model_index'],
                    'data_lora': v['data_lora'],
                }
                ft_info = {
                    'machine_index': v['machine_index'],
                    'model_index': v['model_index'],
                    'data_samples': v['data_samples'],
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
    # 输出NUM_MACHINES * NUM_MODELS + 2个值，前NUM_MACHINES * NUM_MODELS为choose_ft，后一个为power_k，再后一个为power_n
    
    # 解析网络输出的动作
    action_dict = {}
    if 'choose_ft' in data.action and 'power_k' in data.action and 'power_n' in data.action:
        # DQN输出的是动作索引或值
        action_dict['choose_ft'] = data.action['choose_ft'].numpy()[0] if hasattr(data.action['choose_ft'], 'numpy') else data.action['choose_ft']
        action_dict['power_k'] = data.action['power_k'].numpy()[0] if hasattr(data.action['power_k'], 'numpy') else data.action['power_k']
        action_dict['power_n'] = data.action['power_n'].numpy()[0] if hasattr(data.action['power_n'], 'numpy') else data.action['power_n']
    else:
        # 如果没有正确解析的动作，使用默认值
        action_dict['choose_ft'] = 0
        action_dict['power_k'] = 1.0
        action_dict['power_n'] = 1.0
    
    # 重新组织动作结构以匹配环境期望的格式
    data.action = action_dict
    return data