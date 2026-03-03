from drill.env import Env
from AoM_env.AoM_env import make_env_AoM
from typing import Any, DefaultDict, Dict, List, Tuple
from drill.pipeline.interface import ObsData
from drill import summary


class AoMEnv(Env):

    def __init__(self, env_id: int, extra_info: dict):
        self.env_id = env_id
        self._env = make_env_AoM()
        self.extra_info = extra_info
        from configs.builder_config import AGENT_NAMES
        self.agent_names = AGENT_NAMES
        # self.reset()
        print("Environment is ready!")

    def reset(self) -> Any:
        """重置 Env

        Returns
        -------
        Any
            环境的初始状态
        """

        obs = self._reset_env()
        # 将所有ES的观测合并为一个整体状态
        merged_obs = self._merge_obs(obs)
        obs_dict = {agent_name: ObsData(obs=merged_obs) for agent_name in self.agent_names}
        # print("obs_dict", obs_dict)
        return obs_dict

    def step(self, command_dict: Dict[str, Any]) -> Tuple[Dict[str, ObsData], bool]:
        """所有参与者依次执行 command

        Parameters
        ----------
        command_dict : Dict[str, Any]
            包含所有参与者的动作

        Returns
        -------
        Tuple[Dict[str, Any], bool, Dict[str, Any]]
            obs_dict, done, reward_dict
        """

        # 向仿真端发送命令
        # try:
        actions = []
        from configs.builder_config import AGENT_NAMES
        # 构建完整的动作列表，包含所有ES的动作
        for agent_name in ['ES0', 'ES1', 'ES2', 'ES3', 'ES4']:  # 使用所有ES的名字
            if agent_name in command_dict:
                actions.append([command_dict.get(agent_name, None)])
            else:
                # 如果该agent没有提供动作，则添加None
                actions.append([None])
                
        self.raw_obs, self._reward, self.done, self.ob_info, self.ave_aom = self._env.step(actions)
        
        # 将所有ES的观测合并为一个整体状态
        merged_obs = self._merge_obs(self.raw_obs)
        obs_dict = {agent_name: ObsData(merged_obs,
                                        {"reward": sum(self._reward)},  # 总奖励
                                        agent_name)
                    for agent_name in self.agent_names}
        # print("actions:", actions)

        if self.done:
            for i, reward in enumerate(self._reward):
                # 记录每个ES的奖励
                summary.average(f"ES{i}_reward_" + self.extra_info['index'], reward)
            summary.average("total_step_" + self.extra_info['index'], self.ob_info['eplen'])
            summary.average("ave_AoM_" + self.extra_info['index'], self.ave_aom)
            summary.average(name="episode_reward(time)_" + self.extra_info['index'], value=self.ob_info['eprew'])
            # 如果需要以learn_step作为横轴记录数据，则需要传递-指定模型学习步数-作为横轴参数
            summary.average(name="episode_reward(learn_step)_" + self.extra_info['index'], value=self.ob_info['eprew'],
                            x_axis="AoM_model_learn_step")
            # print(f'Env {self.env_id}: The total number of steps in the current episode: {self._env.step_cum}')

        # print("action:", actions)
        # print("obs_dict", obs_dict)
        return obs_dict, self.done

    def _reset_env(self):
        # 重置为初始状态
        self.raw_obs = self._env.reset()
        self.done = False
        self._reward = [0, 0, 0, 0, 0]  # 5个ES的奖励
        self.ob_info = {'eprew': 0, 'eplen': 0}
        return self.raw_obs
        
    def _merge_obs(self, obs):
        """将所有ES的观测合并为一个整体状态"""
        merged_queue_ul = []
        merged_queue_dl = []
        merged_queue_ft = []
        
        # 合并所有ES的队列信息
        for i in range(5):  # NUM_ESS = 5
            es_key = f'ES{i}'
            if es_key in obs:
                # 合并上行队列
                if 'queue_ul' in obs[es_key] and obs[es_key]['queue_ul']:
                    merged_queue_ul.extend(obs[es_key]['queue_ul'])
                    
                # 合并下行队列
                if 'queue_dl' in obs[es_key] and obs[es_key]['queue_dl']:
                    merged_queue_dl.extend(obs[es_key]['queue_dl'])
                    
                # 合并微调队列
                if 'queue_ft' in obs[es_key] and obs[es_key]['queue_ft']:
                    merged_queue_ft.extend(obs[es_key]['queue_ft'])
        
        # 机器信息是共享的，只需要取其中一个
        machines_info = obs['ES0']['machines_info'] if 'ES0' in obs and 'machines_info' in obs['ES0'] else {}
        
        # 返回合并后的观测
        return {
            'queue_ul': merged_queue_ul,
            'queue_dl': merged_queue_dl,
            'queue_ft': merged_queue_ft,
            'machines_info': machines_info
        }