import random
from AoM_env.env_def import *
import numpy as np
import math

class Env(object):
    def __init__(self):
        self.max_tasks = NUM_MODELS * NUM_MACHINES * 2
        self.min_tasks = NUM_MACHINES
        self.total_tasks_num = 0
        self.total_AoM = 0

        self.com_power_ES = [80, 85, 90, 95, 100]
        self.model_size = [10, 20, 30, 40, 50]
        self.ft_data = [100, 200, 300, 400, 500]
        self.lora_model_size = [1, 2, 3, 4, 5]

        self.ob_info = {'eprew': 0, 'eplen': 0}
        self.done = False

        self.step_cum = 0
        self.rew = [0, 0, 0, 0, 0]

        self.power_k = None
        self.power_n = None
        self.queue_ul = None
        self.queue_dl = None
        self.queue_ft = None
        self.position_ESs = None
        self.position_machines = None
        self.h = None
        self.machines_models_state = None



    def reset(self):
        random.seed(42)
        np.random.seed(42)
        self.total_tasks_num = 0
        self.total_AoM = 0
        self.ob_info = {'eprew': 0, 'eplen': 0}
        self.done = False
        self.step_cum = 0
        self.rew = [0, 0, 0, 0, 0]

        self.power_k = [0, 0, 0, 0, 0]
        self.power_n = [0, 0, 0, 0, 0]
        self.queue_ul = [[] for _ in range(NUM_ESS)]
        self.queue_dl = [[] for _ in range(NUM_ESS)]
        self.queue_ft = [[] for _ in range(NUM_ESS)]

        self.position_ESs = np.random.uniform(0, AREA_SIZE[0], (NUM_ESS, 2))
        self.position_machines = np.random.uniform(0, AREA_SIZE[1], (NUM_MACHINES, 2))

        self.h = np.zeros((NUM_ESS, NUM_MACHINES))
        for k_ in range(NUM_ESS):
            for n_ in range(NUM_MACHINES):
                d = np.round(math.sqrt((self.position_ESs[k_, 0] - self.position_machines[n_, 0]) ** 2 +
                                       (self.position_ESs[k_, 1] - self.position_machines[n_, 1]) ** 2), 2)
                if d == 0:
                    d = 0.1
                self.h[k_, n_] = 10 ** (-(140.7 + 36.7 * math.log10(d)) / 10)

        self.machines_models_state = []
        model_state = []
        for i in range(NUM_MACHINES):
            for j in range(NUM_MODELS):
                time_change = - random.randint(1, 30)
                model_state.append(time_change)
        self.machines_models_state={
            'models_state': model_state,
        }
        env_obs = {'ES0': dict(), 'ES1': dict(), 'ES2': dict(), 'ES3': dict(), 'ES4': dict()}
        for i in range(NUM_ESS):
            env_obs['ES'+str(i)] = {
                'queue_ul': self.queue_ul[i],
                'queue_dl': self.queue_dl[i],
                'queue_ft': self.queue_ft[i],
                'machines_info': self.machines_models_state,
            }
        return env_obs


    def step(self, choose_action):
        self.ob_info['eplen'] = self.ob_info['eplen'] + 1
        if self.ob_info['eplen'] >= 1000:
            self.done = True
        self.step_cum = self.step_cum + 1
        self.rew = [0, 0, 0, 0, 0]

        # 随机产生任务，包括任务来自于哪个设备，需要什么模型
        current_tasks = self.generate_task()

        # 根据任务和设备的状态，计算AoM，并计算奖励
        self.calculate_AoM(current_tasks)

        # 根据动作计算传输速率，改变上行传输队列，取出队列中的第一个元素，如果传输完成则移除并添加到ft队列(等计算阶段结束再添加)，因此需要把微调任务输出，task中，如果data_full=0，则表示没有要添加的任务
        add_ft_task = self.upload_process(choose_action)

        # 根据 ES 的算力，更改 ES 中微调模型队列，并把下行传输任务输出
        add_dl_task = self.ft_process(add_ft_task)

        # 根据 download 传输速率，改变下行传输队列
        self.download_process(add_dl_task)

        env_obs = {'ES0': dict (), 'ES1': dict(), 'ES2': dict(), 'ES3': dict(), 'ES4': dict()}
        for i in range(NUM_ESS):
            env_obs['ES'+str(i)] = {
                'queue_ul': self.queue_ul[i],
                'queue_dl': self.queue_dl[i],
                'queue_ft': self.queue_ft[i],
                'machines_info': self.machines_models_state,
            }
        for i in range(len(self.rew)):
            self.ob_info["eprew"] += self.rew[i]

        if self.total_tasks_num > 0:
            ave_AoM = self.total_AoM / self.total_tasks_num
        else:
            ave_AoM = 0


        return env_obs, self.rew, self.done, self.ob_info, ave_AoM


    def generate_task(self):
        num_tasks = random.randint(self.min_tasks, self.max_tasks)
        tasks = []
        self.total_tasks_num += num_tasks

        for _ in range(num_tasks):
            machine_w = [1.0 / (i + 1) for i in range(NUM_MACHINES)]
            machine_id = random.choices(range(NUM_MACHINES), weights=machine_w)[0]

            model_w = [1.0 / (i + 1) for i in range(NUM_MODELS)]
            model_id = random.choices(range(NUM_MODELS), weights=model_w)[0]
            tasks.append([machine_id, model_id])

        return tasks

    def calculate_AoM(self, current_tasks):
        total_AoM = 0.0

        for task in current_tasks:
            machine_id = task[0]
            model_id = task[1]
            model_index = machine_id * NUM_MODELS + model_id
            last_update_time = self.machines_models_state['models_state'][model_index]
            AoM = self.step_cum - last_update_time
            total_AoM = total_AoM + AoM

        self.total_AoM += total_AoM

        if len(current_tasks) > 0:
            avg_AoM = total_AoM / len(current_tasks)
        else:
            avg_AoM = 0
        
        # Clip AoM to prevent exploding negative rewards
        avg_AoM_clipped = min(avg_AoM, MAX_CLIP_AoM)

        for i in range(len(self.rew)):
            # Positive reward if AoM < TARGET, Negative if > TARGET
            self.rew[i] += (TARGET_AoM - avg_AoM_clipped) * REWD_RATE_AoM

    def upload_process(self, choose_action):
        choose_ft_machine = [[] for _ in range(NUM_ESS)]
        choose_ft_model = [[] for _ in range(NUM_ESS)]
        ft_task_dict = [[] for _ in range(NUM_ESS)]

        # 将ft动作解析出来
        for i in range(NUM_ESS):
            # 检查动作是否存在且不为None
            if choose_action[i] is not None and choose_action[i][0] is not None:
                choose_ft = choose_action[i][0]['choose_ft']
                choose_ft_machine[i].append(choose_ft // NUM_MODELS)
                choose_ft_model[i].append(choose_ft % NUM_MODELS)

                if choose_action[i][0]['power_k'] > MAX_POWER_K:
                    self.power_k[i] = MAX_POWER_K
                    self.rew[i] -= PENA_POWER
                elif choose_action[i][0]['power_k'] < MIN_POWER_K:
                    self.power_k[i] = MIN_POWER_K
                    self.rew[i] -= PENA_POWER
                else:
                    self.power_k[i] = choose_action[i][0]['power_k']

                if choose_action[i][0]['power_n'] > MAX_POWER_N:
                    self.power_n[i] = MAX_POWER_N
                    self.rew[i] -= PENA_POWER
                elif choose_action[i][0]['power_n'] < MIN_POWER_N:
                    self.power_n[i] = MIN_POWER_N
                    self.rew[i] -= PENA_POWER
                else:
                    self.power_n[i] = choose_action[i][0]['power_n']
            else:
                # 如果没有提供动作，使用默认值
                choose_ft_machine[i].append(0)
                choose_ft_model[i].append(0)
                self.power_k[i] = MIN_POWER_K
                self.power_n[i] = MIN_POWER_N

        # 计算传输速率
        trans_rate = self.calculate_machine_rate(self.power_n)

        # 根据解析动作，将任务添加进队列中，如果队满则不添加，并给与惩罚
        for i in range(NUM_ESS):
            # 取出队头中的传输任务
            if self.queue_ul[i]:
                task = self.queue_ul[i][0]
                task_machine_id = task['machine_index']
                task_model_id = task['model_index']
                task_model_size = task['data_full']
                # 计算传输数据量，如果大于数据量，就将任务移除，如果小于数据量就减去
                if task_model_size <= trans_rate[i] * TIME_SLOT_LENGTH:
                    self.queue_ul[i].remove(task)
                    ft_task = {
                        'machine_index': task_machine_id,
                        'model_index': task_model_id,
                        'data_samples': self.ft_data[task_model_id]
                    }
                    ft_task_dict[i].append(ft_task)
                else:
                    self.queue_ul[i][0]['data_full'] = task_model_size - trans_rate[i] * TIME_SLOT_LENGTH
                    ft_task = {
                        'machine_index': 0,
                        'model_index': 0,
                        'data_samples': 0,
                    }
                    ft_task_dict[i].append(ft_task)
            else:
                ft_task = {
                    'machine_index': 0,
                    'model_index': 0,
                    'data_samples': 0,
                }
                ft_task_dict[i].append(ft_task)
            # 将ul任务添加进队列中
            if choose_ft_machine[i][0] < NUM_MACHINES and choose_ft_model[i][0] < NUM_MODELS:
                if len(self.queue_ul[i]) >= MAX_QUEUE_FT_LENGTH:
                    self.rew[i] -= PENA_QUEUE_FT
                else:
                    ul_task = {
                        'machine_index': choose_ft_machine[i][0],
                        'model_index': choose_ft_model[i][0],
                        'data_full': self.model_size[choose_ft_model[i][0]],
                    }
                    self.queue_ul[i].append(ul_task)

        return ft_task_dict

    def calculate_machine_rate(self, power):
        rate_arry = []
        sinr = self.noise(power)
        for i in range(NUM_ESS):
            rate = (BANDWIDTH_UP / NUM_MACHINES) * np.log2(1 + sinr[i])
            rate_arry.append(rate)
        return rate_arry

    def noise(self, power):
        noise = NOISE_POWER
        sinr_arry = []
        for i in range(NUM_ESS):
            for j in range(NUM_ESS):
                if i != j:
                    noise += (10 ** (power[i] / 10)) * self.h[i, j]
                else:
                    self_noise = (10 ** (power[i] / 10)) * self.h[i, j]
            sinr = self_noise / noise
            sinr_arry.append(sinr)

        return sinr_arry

    def ft_process(self, ft_task):
        add_dl_dict = [[] for i in range(NUM_ESS)]

        for i in range(NUM_ESS):
            if self.queue_ft[i]:
                task = self.queue_ft[i][0]
                task_machine_id = task['machine_index']
                task_model_id = task['model_index']
                task_model_size = task['data_samples']
                if task_model_size <= self.com_power_ES[i] * TIME_SLOT_LENGTH:
                    self.queue_ft[i].remove(task)
                    add_dl = {
                        'machine_index': task_machine_id,
                        'model_index': task_model_id,
                        'data_lora': self.lora_model_size[task_model_id]
                    }
                    add_dl_dict[i].append(add_dl)
                else:
                    self.queue_ft[i][0]['data_samples'] = task_model_size - self.com_power_ES[i] * TIME_SLOT_LENGTH
                    add_dl = {
                        'machine_index': 0,
                        'model_index': 0,
                        'data_lora': 0,
                    }
                    add_dl_dict[i].append(add_dl)
            else:
                add_dl = {
                    'machine_index': 0,
                    'model_index': 0,
                    'data_lora': 0,
                }
                add_dl_dict[i].append(add_dl)
            if ft_task[i][0]['data_samples'] > 0:
                if len(self.queue_ft[i]) >= MAX_QUEUE_FT_LENGTH:
                    self.rew[i] -= PENA_QUEUE_FT
                else:
                    self.queue_ft[i].append(ft_task[i][0])
        return add_dl_dict

    def download_process(self, dl_task):
        trans_rate = self.calculate_machine_rate(self.power_k)

        for i in range(NUM_ESS):
            if self.queue_dl[i]:
                task = self.queue_dl[i][0]
                task_machine_id = task['machine_index']
                task_model_id = task['model_index']
                task_model_size = task['data_lora']
                if task_model_size <= trans_rate[i] * TIME_SLOT_LENGTH:
                    self.queue_dl[i].remove(task)
                    # 更新模型
                    self.machines_models_state['models_state'][
                        task_machine_id * NUM_MODELS + task_model_id] = self.step_cum

                else:
                    self.queue_dl[i][0]['data_lora'] = task_model_size - trans_rate[i] * TIME_SLOT_LENGTH
            if dl_task[i][0]['data_lora'] > 0:
                if len(self.queue_dl[i]) >= MAX_QUEUE_DL_LENGTH:
                    self.rew[i] -= PENA_QUEUE_DL
                else:
                    self.queue_dl[i].append(dl_task[i][0])


def make_env_AoM():
    return Env()