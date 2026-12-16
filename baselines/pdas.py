# PATH
# if you want to call your model ,the path setting is

# NN_MODEL = "/home/team/"$YOUR TEAM NAME"/submit/results/nn_model_ep_18200.ckpt" # model path settings

import numpy as np
import sys
import math
import time
import math

sys.path.append("..")
from simulator.video_player import BITRATE_LEVELS
from simulator import robust_mpc_module  # 根据PDAS的robust_mpc模块

MPC_FUTURE_CHUNK_COUNT = 5  # MPC
PAST_BW_LEN = 5
# If there is no need to download, sleep for TAU time.
TAU = 250.0  # ms/0.05s
# max length of PLAYER_NUM
PLAYER_NUM = 5
# fixed preload chunk num
PRELOAD_CHUNK_NUM = 4
MILLISECONDS_IN_SECOND = 1000.0

# 计算the max buffer参数
epsilon = 3.5
lambda1 = 0.3
lambda2 = 0.15


def main():
    pass


class Algorithm:
    def __init__(self):
        # fill your self params
        self.buffer_size = 0
        self.past_bandwidth = []  # 过去带宽
        self.bw_log = []
        self.past_bandwidth_ests = []  # 过去调和带宽
        self.past_errors = []
        self.sleep_time = 0
        self.max_U = float("-inf")
        # self.log_file = open('./test_logs/PDAS/fcc10/log/' + str(time.time()) + '.txt', 'w')
        # self.log_file.write(("%-8s\t%-8s\t%-8s\t"
        #                      "%-8s\t%-10s\t%-10s\t"
        #                      "%-20s\t%-30s\t%-30s\t"
        #                      "%-50s\t%-50s\t%-50s\t"
        #                      "%-50s\t%-50s\t%-50s\t%-50s\t%-50s" %
        #                      (str('delay'), str('rebuf'), str('play_video_id'),
        #                       str('down_video_id'), str('bitrate'), str('sleep_tim'),
        #                       str('download_chunk_num'), str('play_chunk_num'), str('total_chunk_num'),
        #                       str('past_bandwidth'), str('max_buffer_list'), str('buffer_size_list'),
        #                       str('max_reward_Num'), str('max_reward_Qua'), str('max_reward_Reb'),
        #                       str('max_reward_Smo'), str('max_reward_Cos')
        #                       )))
        # self.log_file.write('\n')
        # self.log_file.flush()

    # Intial
    def Initialize(self):
        # past bandwidth record
        self.past_bandwidth = np.zeros(PAST_BW_LEN)

    # Update extimated_bw
    def estimate_bw(self, P):
        # record the newest error
        curr_error = 0  # default assumes that this is the first request so error is 0 since we have never predicted bandwidth
        if (len(self.past_bandwidth_ests) > 0) and self.past_bandwidth[-1] != 0:
            curr_error = abs(self.past_bandwidth_ests[-1] - self.past_bandwidth[-1]) / float(self.past_bandwidth[-1])
        self.past_errors.append(curr_error)
        # first get harmonic mean of last 5 bandwidths
        # past_bandwidths = self.past_bandwidth[-5:]
        past_bandwidth = self.past_bandwidth[:]
        while past_bandwidth[0] == 0.0:
            past_bandwidth = past_bandwidth[1:]
        bandwidth_sum = 0
        for past_val in past_bandwidth:
            bandwidth_sum += (1 / float(past_val))
        harmonic_bandwidth = 1.0 / (bandwidth_sum / len(past_bandwidth))

        # future bandwidth prediction
        # divide by 1 + max of last 5 (or up to 5) errors
        max_error = 0
        error_pos = -5
        if (len(self.past_errors) < 5):
            error_pos = -len(self.past_errors)
        max_error = float(max(self.past_errors[error_pos:]))
        future_bandwidth = harmonic_bandwidth / (1 + max_error)  # robustMPC here
        self.past_bandwidth_ests.append(harmonic_bandwidth)
        # self.past_bandwidth = np.roll(self.past_bandwidth, -1)
        # self.past_bandwidth[-1] = future_bandwidth
        return future_bandwidth

    # Update retention possibility
    # input:用户从视频i的第mc(current_chunk)个chunk观看到第m(end_chunk)个视频
    def get_retention_possibility(self, Players, seq, current_chunk, end_chunk):
        _, user_retent_rate = Players[seq].get_user_model()
        if end_chunk > current_chunk:  # m>mc
            cond_p = float(user_retent_rate[end_chunk]) / float(
                user_retent_rate[current_chunk])
        else:
            cond_p = 1
        return cond_p

    # Update max_buffer
    # input:i-ic视频序号差(video_seq),视频i，m chunk[self.video_chunk_counter,当前下载的chunk
    def get_max_buffer(self, Players, seq, cond_p, estimate_bw):
        index = -lambda1 * estimate_bw - lambda2 * seq
        b_th = MILLISECONDS_IN_SECOND*epsilon * math.exp(index)
        T_m_max = MILLISECONDS_IN_SECOND * (Players[seq].get_video_size(2) / 1000000.0) / estimate_bw
        # # this is MB/MB/s --> seconds--->ms
        max_buffer = max(cond_p * T_m_max, b_th)
        return max_buffer
        # ms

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
        # Initial bitrate和max_U
        self.max_U = float("-inf")
        DEFAULT_QUALITY = 0
        bit_rate = 0
        # If it is the first step, you have no information of past steps.
        # So we return specific download_video_id & bit_rate & sleep_time.
        if first_step:
            self.sleep_time = 0.0
            # self.U = float("-inf")
            return 0, 2, self.sleep_time
            # 第一步直接让下最高的码率

            # download a chunk, record the bitrate and update the network
        if self.sleep_time == 0:
            bw = (float(video_size) / 1000000.0) / (float(delay) / 1000.0)  # 实际带宽 MB/s
            self.past_bandwidth = np.roll(self.past_bandwidth, -1)
            self.past_bandwidth[-1] = (float(video_size) / 1000000.0) / (float(delay) / 1000.0)  # MB / s
            self.bw_log.append(bw)  # ⬅️ 新增：记录每一次实际带宽
        P = []
        all_future_chunks_size = []
        future_chunks_highest_size = []
        for i in range(min(len(Players), PLAYER_NUM)):
            if Players[i].get_remain_video_num() == 0:  # download over
                P.append(0)
                all_future_chunks_size.append([0])
                future_chunks_highest_size.append([0])
                continue

            P.append(min(MPC_FUTURE_CHUNK_COUNT, Players[i].get_remain_video_num()))
            all_future_chunks_size.append(Players[i].get_undownloaded_video_size(P[-1]))
            future_chunks_highest_size.append(all_future_chunks_size[-1][BITRATE_LEVELS - 1])

        # decide download video id
        # use mpc模块判断 download video id和bitrate
        download_video_id = -1
        # max_buffer_list = {} #第一列是每个视频的max_buffer,第二列是每个视频的bi
        # cnt_list = np.zeros(min(len(Players), PLAYER_NUM)) #判断bi是否大于bi_m_max
        # record log_parameters
        # max_reward_Num = [0 for i in range(len(Players))]
        # max_reward_Qua = [0 for i in range(len(Players))]
        # max_reward_Reb = [0 for i in range(len(Players))]
        # max_reward_Smo = [0 for i in range(len(Players))]
        # max_reward_Cos = [0 for i in range(len(Players))]
        # max_buffer_list = [0 for i in range(len(Players))]
        # buffer_size_list = [0 for i in range(len(Players))]
        # 保证了i>=ic
        for seq in range(min(len(Players), PLAYER_NUM)):
            if Players[seq].get_remain_video_num() != 0:
                # 此时下载i=ic+seq
                # 仅做记录的下载id
                download_video_record_id = play_video_id + seq
                # 获得估计带宽C
                estimate_bw = self.estimate_bw(P[seq])
                # 当前视频i观看进度第mc个chunk
                current_chunk = int(Players[seq].get_play_chunk())
                # 当前视频i下载第m个chunk
                end_chunk = Players[seq].get_chunk_counter()
                # 返回当前视频i从第mc个chunk看到第m个chunk的概率
                cond_p = self.get_retention_possibility(Players, seq, current_chunk, end_chunk)
                # 得到当前视频i的最大缓冲区,
                # i-ic就是seq
                # b(i_m_max)
                max_buffer = self.get_max_buffer(Players, seq, cond_p, estimate_bw)
                # max_buffer_list[seq] = round(max_buffer, 3)
                # max_buffer_list[seq][0]=max_buffer
                # b_i
                buffer_size = Players[seq].get_buffer_size()  # ms
                # buffer_size_list[seq] = round(buffer_size, 3)
                # max_buffer_list[seq][1] = buffer_size

                if buffer_size <= max_buffer:  #
                    video_chunk_remain = Players[seq].get_remain_video_num()
                    chunk_sum = Players[seq].get_chunk_sum()
                    download_chunk_bitrate = Players[seq].get_downloaded_bitrate()
                    last_quality = DEFAULT_QUALITY
                    if len(download_chunk_bitrate) > 0:
                        last_quality = download_chunk_bitrate[-1]
                    # print("choosing bitrate for: ", download_video_id, ", chunk: ", Players[download_video_seq].get_chunk_counter())
                    # print("past_bandwidths:", self.past_bandwidth[-5:], "past_ests:", self.past_bandwidth_ests[-5:])
                    bit_rate, U_i, max_reward_Quality, max_reward_Rebuffer, max_reward_Smooth, max_reward_cost = robust_mpc_module.bitrate_adaptor(
                        self.past_bandwidth, self.past_bandwidth_ests,
                        self.past_errors,
                        all_future_chunks_size[seq],
                        P[seq],
                        buffer_size, chunk_sum, video_chunk_remain,
                        last_quality,
                        seq, play_video_id, Players)
                    # record
                    # max_reward_Num[seq] = round(U_i, 3)
                    # max_reward_Qua[seq] = round(max_reward_Quality, 3)
                    # max_reward_Reb[seq] = round(max_reward_Rebuffer, 3)
                    # max_reward_Smo[seq] = round(max_reward_Smooth, 3)
                    # max_reward_Cos[seq] = round(max_reward_cost, 3)
                    # 判断选择哪个download_video_id
                    if U_i >= self.max_U:
                        self.max_U = U_i
                        bit_rate = bit_rate
                        download_video_id = play_video_id + seq  # 真正选出的下载id

        # 判断是否sleep time
        if download_video_id == -1:  # no need to download
            self.sleep_time = TAU
            bit_rate = 0
            download_video_id = play_video_id

        if self.max_U != float("-inf"):
            self.sleep_time = 0.0
            # return download_video_id, bit_rate, self.sleep_time
        # if (cnt_list == 1).all() == True:#都大于对应的max_buffer
        #     self.sleep_time = TAU
        #     bit_rate = 0
        else:  # 包括没进去的情况:buffer_size > max_buffer或者self.max_U = float("-inf")/download_video_id == -1(没进去）
            self.sleep_time = TAU
            bit_rate = 0
            download_video_id = play_video_id

        # download_chunk_bitrate = []
        # download_chunk_num = []
        # play_chunk_num = []
        # total_chunk_num = []
        # for i in range(len(Players)):
        #     download_chunk_num.append(Players[i].video_chunk_counter)
        #     play_chunk_num.append(Players[i].get_play_chunk())
        #     total_chunk_num.append(Players[i].get_chunk_sum())

        # # record log
        # self.log_file.write(("%-8.4f\t%-8.4f\t%-8d\t"
        #                      "%-8d\t%-10d\t%-10d\t"
        #                      "%-20s\t%-30s\t%-30s\t"
        #                      "%-50s\t%-50s\t%-50s\t"
        #                      "%-50s\t%-50s\t%-50s\t%-50s\t%-50s" %
        #                      (delay, rebuf, play_video_id,
        #                       download_video_id, bit_rate, self.sleep_time,
        #                       str(download_chunk_num), str(play_chunk_num), str(total_chunk_num),
        #                       str(self.past_bandwidth * 8), str(max_buffer_list), str(buffer_size_list),
        #                       str(max_reward_Num), str(max_reward_Qua), str(max_reward_Reb), str(max_reward_Smo),
        #                       str(max_reward_Cos)
        #                       )))
        # self.log_file.write('\n')
        # self.log_file.flush()

        return download_video_id, bit_rate, self.sleep_time
    def save_bw_log(self, filename="bw_log.txt"):
        with open(filename, 'w') as f:
            for bw in self.bw_log:
                f.write("{:.4f}\n".format(bw))    

if __name__ == '__main__':
    main()
    algo.save_bw_log()