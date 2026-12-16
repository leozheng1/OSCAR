# PATH
# DAM_solution
# if you want to call your model ,the path setting is

# NN_MODEL = "/home/team/"$YOUR TEAM NAME"/submit/results/nn_model_ep_18200.ckpt" # model path settings

from simulator.video_player import Player
import copy
import sys, os

sys.path.append('./simulator/')
import argparse
import random
import numpy as np
import math
from simulator import train_controller as env
from simulator.controller import PLAYER_NUM
import load_trace
import logging
# import multiprocess as mp
import tensorflow as tf
import PDAS

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)
__all__ = [tf]

import time
import our_ppo_ma as rl

config = tf.ConfigProto()
config.gpu_options.allow_growth = True
config.gpu_options.per_process_gpu_memory_fraction = 0.5
os.environ['CUDA_VISIBLE_DEVICES'] = "-1"

SUMMARY_DIR = 'train_incendio_logs/'
LOG_FILE = SUMMARY_DIR + 'train_log'

# For training multi action ppo
ENTROPY_WEIGHT = 0.1
NUM_WORKERS = 4
NUM_AGENTS = 1
PLAYER_NUM = 5
S_INFO = 8
S_LEN = 6
VIDEO_BIT_RATE = [750, 1200, 1850]  # Kbps
Q_LEN = len(VIDEO_BIT_RATE)  # number of Quality type
BUFFER_ACTION = range(6)  # 5 video + sleep
B_LEN = len(BUFFER_ACTION)
A_DIM = [B_LEN, Q_LEN]

ACTOR_LR_RATE = 0.0001
CRITIC_LR_RATE = 0.001
MODEL_SAVE_INTERVAL = 100

NN_MODEL = None
NN_MODEL = './train_incendio_logs/nn_model_ep_14000.ckpt'

TRAIN_SEQ_LEN = 512
DEFAULT_ID = 1
DEFAULT_BITRATE = 1
DEFAULT_ACTION = [DEFAULT_ID, DEFAULT_BITRATE]  # for playing video quality 1
DEFAULT_SLEEP = 0
NORMAL_FACTOR = 5.0
# For simulate queueing state
WAIT = 0
PLAY = 1

b_IN_B = 8
b_IN_kb = 1000.0
kb_IN_mb = 1000.0
ms_IN_s = 1000.0

# Random seeds settings
RANDOM_SEED = 42  # the random seed for user retention


def harmonic_mean(data):  # 计算调和平均数
    total = 0
    cnt = 0
    for i in data:
        if i > 0:
            total += 1 / i
            cnt += 1
    if total == 0:
        return 1
    else:
        return cnt / total

class Algorithm:
    def __init__(self):
        tf.reset_default_graph()
        # fill your self params,Initial the first step
        self.action = DEFAULT_ACTION
        self.download_video_id = DEFAULT_ID
        self.download_index = DEFAULT_ID
        self.bit_rate = DEFAULT_BITRATE
        self.last_bitrate = [DEFAULT_BITRATE] * PLAYER_NUM
        self.lastlast_bitrate = [DEFAULT_BITRATE] * PLAYER_NUM
        self.bmin = [0] * PLAYER_NUM
        self.next_chunk_ratio = [0] * PLAYER_NUM
        self.condition_prob = [0] * PLAYER_NUM
        self.buffer_size = [0] * PLAYER_NUM
        self.sleep_time = DEFAULT_SLEEP
        self.last_sleep_time = DEFAULT_SLEEP
        self.download_chunk_num = 0
        self.total_chunk_num = 2
        self.bandwidth = 0.0
        self.harmonic_bandwodth = 0.0
        self.bandwidth_list = np.zeros(PLAYER_NUM)

        self.sess = tf.Session(config=config)  # 恢复所有变量信息
        self.agent = rl.Agent(self.sess,
                              s_dim=[S_INFO, S_LEN],
                              a_dim=A_DIM,
                              a_lr=ACTOR_LR_RATE,
                              c_lr=CRITIC_LR_RATE,
                              default_action=DEFAULT_ACTION,
                              action_list=[],
                              name='multi_action',
                              id=-1)
        self.sess.run(tf.global_variables_initializer())
        self.saver = tf.train.Saver(max_to_keep=5)  # save neural net parameters

        # restore neural net parameters
        if NN_MODEL is not None:  # NN_MODEL is the path to file
            self.saver.restore(self.sess, NN_MODEL)
            print("Testing model restored.")

        # self.log_file = open('./test_logs/Incendio/high10/log/' + str(time.time()) + '.txt', 'w')
        # self.log_file.write(("%-8s\t%-8s\t%-8s\t"
        #                      "%-8s\t%-10s\t%-10s\t"
        #                      "%-20s\t%-30s\t%-30s\t" %
        #                      (str('delay'), str('rebuf'), str('play_video_id'),
        #                       str('down_video_id'), str('bitrate'), str('sleep_tim'),
        #                       str('download_chunk_num'), str('play_chunk_num'), str('total_chunk_num'),
        #                       )))
        # self.log_file.write('\n')
        # self.log_file.flush()

    # Intial
    def Initialize(self):
        # Initialize your session or something
        print('----------------------------------Initialize-------------------------------------')
        pass

    def delete(self):
        self.sess.close()
        tf.reset_default_graph()

    # Define your algorithm
    # The args you can get are as follows:
    # 1. delay: the time cost of your last operation
    # 2. rebuf: the length of rebufferment
    # 3. video_size: the size of the last downloaded chunk
    # 4. end_of_video: if the last video was ended
    # 5. play_video_id: the id of the current video
    # 6. Players: the video data of a RECOMMEND QUEUE of 5 (see specific definitions in readme)
    # 7. first_step: is this your first step?
    def run(self, delay, rebuf, video_size, end_of_video, play_video_id, Players, first_step=False):
        # if first_step:
        #     self.sleep_time = 0.0
        #     # self.U = float("-inf")
        #     return 0, 2, self.sleep_time

        # unit conversion
        delay = delay / ms_IN_s  # in s
        video_size = video_size * b_IN_B / b_IN_kb / kb_IN_mb  # in mb

        # # Use '+' to separate videos
        # buffer_list = ''
        # for i in range(len(Players)):
        #     buffer_list = buffer_list + '+' + str(int(Players[i].get_buffer_size()))
        self.last_sleep_time = self.sleep_time

        # update state
        if self.last_sleep_time == 0 and delay > 0:
            self.bandwidth = video_size / delay  # in mbps
            self.bandwidth_list = np.roll(self.bandwidth_list, -1)
            self.bandwidth_list[-1] = self.bandwidth
            self.harmonic_bandwodth = harmonic_mean(self.bandwidth_list)

        for i in range(min(len(Players), PLAYER_NUM)):
            remain_chunk_num = Players[i].get_remain_video_num()
            if remain_chunk_num > 0:
                next_chunk_size = Players[i].get_undownloaded_video_size(1)
                assert len(next_chunk_size) == Q_LEN
                ratio = 0
                for j in range(Q_LEN):
                    next_chunk_size[j] = next_chunk_size[j][0] * b_IN_B / b_IN_kb / 1000.0 * NORMAL_FACTOR
                    ratio += next_chunk_size[j] / VIDEO_BIT_RATE[j]
                ratio /= Q_LEN
                # print(next_chunk_size)
            else:
                next_chunk_size = [0] * Q_LEN
                ratio = 1
            self.next_chunk_ratio[i] = ratio
            self.download_chunk_num = Players[i].get_chunk_counter()
            play_chunk_num = Players[i].get_play_chunk()
            usr_time, usr_retent_rate = Players[i].get_user_model()
            self.condition_prob[i] = float(usr_retent_rate[int(self.download_chunk_num)]) / \
                                     float(usr_retent_rate[int(play_chunk_num)])
            self.buffer_size[i] = Players[i].get_buffer_size() / ms_IN_s
            downloaded = Players[i].get_downloaded_bitrate()
            if len(downloaded) > 0:
                self.last_bitrate[i] = downloaded[-1]
                if len(downloaded) > 1:
                    self.lastlast_bitrate[i] = downloaded[-2] - downloaded[-1]
                else:
                    self.lastlast_bitrate[i] = 0
            self.bmin[i] = math.exp(- 2 * self.harmonic_bandwodth - i)
        assert (len(self.next_chunk_ratio) == PLAYER_NUM)
        assert (len(self.condition_prob) == PLAYER_NUM)
        assert (len(self.buffer_size) == PLAYER_NUM)
        assert (len(self.last_bitrate) == PLAYER_NUM)

        if self.last_sleep_time == 0:
            new_state = [[self.bandwidth], \
                         self.bmin, \
                         self.condition_prob, \
                         self.buffer_size, \
                         self.next_chunk_ratio, \
                         [rebuf], \
                         self.last_bitrate,
                         self.lastlast_bitrate]
        else:
            new_state = [[], \
                         self.bmin, \
                         self.condition_prob, \
                         self.buffer_size, \
                         self.next_chunk_ratio, \
                         [rebuf], \
                         self.last_bitrate,
                         self.lastlast_bitrate]
        for i in new_state:
            for j in i:
                if np.isnan(j):
                    print("input nan！")
                    sys.exit(0)
        self.agent.update_state(new_state)

        # 增加masks
        masks = [True] * 6
        self.download_chunk_num = Players[0].get_chunk_counter()
        self.total_chunk_num = Players[0].get_chunk_sum()
        if (self.buffer_size[0] > 0.5 or self.download_chunk_num == self.total_chunk_num):
            masks[5] = False
        for i in range(min(len(Players), PLAYER_NUM)):
            self.download_chunk_num = Players[i].get_chunk_counter()
            self.total_chunk_num = Players[i].get_chunk_sum()
            if self.download_chunk_num < self.total_chunk_num and self.buffer_size[i] < 3:
                masks[i] = False

        self.agent.predict(mode='test', masks=masks)
        # print('self.agent.state1111:%s \n'% self.agent.state )


        for i in self.agent.action_prob:
            if np.isnan(i).any():
                print("action nan:", self.agent.action_prob)
                print(self.agent.state)
                sys.exit(0)

        self.action = self.agent.cur_action
        for a in self.action:
            if np.isnan(a):
                print("NaN!!!!!!!!!!!!!!!!!!!!!")
                print(self.action)
                sys.exit(0)

        self.download_index = 0
        self.bit_rate = 0
        self.sleep_time = 0

        if self.action[0] == PLAYER_NUM:
            self.sleep_time = 250
        else:
            # if exp_sleep == 0:
            self.download_index = int(self.action[0])
            # download_index = exp_id
            self.agent.state[2, 0] = self.agent.state[2, -1 - self.download_index].copy()
            self.agent.state[3, 0] = self.agent.state[3, -1 - self.download_index].copy()
            self.agent.state[4, 0] = self.agent.state[4, -1 - self.download_index].copy()
            self.agent.state[5, 0] = self.agent.state[5, -1 - self.download_index].copy()
            self.agent.state[6, 0] = self.agent.state[6, -1 - self.download_index].copy()
            self.agent.state[7, 0] = self.agent.state[7, -1 - self.download_index].copy()
            # if self.last_bitrate[self.download_index] == 2:
            #     self.agent.predict(mode='test', masks=masks)
            # else:
            #     self.agent.predict(mode='train', masks=masks)
            self.agent.predict(mode='test', masks=masks)
            # print(self.agent.action_prob)
            # print('self.agent.state2222:%s \n' % self.agent.state)
            self.action = self.agent.cur_action
            for a in self.action:
                if np.isnan(a):
                    print("NaN!!!!!!!!!!!!!!!!!!!!!")
                    print(self.action)
                    sys.exit(0)
            self.bit_rate = int(self.action[1])

        self.download_video_id = play_video_id + self.download_index
        # if self.last_sleep_time == 0 and (len(self.agent.r_batch) < TRAIN_SEQ_LEN or (not scroll)):
        #     self.agent.update_batch()
        # # sleep_time = copy.deepcopy(exp_sleep)

        self.download_chunk_num = Players[self.download_index].get_chunk_counter()
        self.total_chunk_num = Players[self.download_index].get_chunk_sum()
        if self.download_chunk_num == self.total_chunk_num:
            self.sleep_time = 200
            self.agent.cur_action[0] = PLAYER_NUM

        # record log
        # print(self.action)
        download_chunk_num_print = []
        play_chunk_num_print = []
        total_chunk_num_print = []
        for i in range(len(Players)):
            download_chunk_num_print.append(Players[i].video_chunk_counter)
            play_chunk_num_print.append(Players[i].get_play_chunk())
            total_chunk_num_print.append(Players[i].get_chunk_sum())
            # record log
        # self.log_file.write(("%-8.4f\t%-8.4f\t%-8d\t"
        #                      "%-8d\t%-10d\t%-10d\t"
        #                      "%-20s\t%-30s\t%-30s\t" %
        #                      (delay, rebuf, play_video_id,
        #                       self.download_video_id, self.bit_rate, self.sleep_time,
        #                       str(download_chunk_num_print), str(play_chunk_num_print), str(total_chunk_num_print)
        #                       )))
        # self.log_file.write('\n')
        # self.log_file.flush()

        return self.download_video_id, self.bit_rate, self.sleep_time


def main():
    pass


if __name__ == '__main__':
    main()

