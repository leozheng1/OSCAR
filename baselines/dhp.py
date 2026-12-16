# Comparison Algorithm: No saving approach
# No saving algorithm downloads the current playing video first.
# When the current playing video download ends, it preloads the videos in the following players periodically, with 800KB for each video.

import numpy as np
try:
    from . import robust_mpc_dhp as RubustMpc
except ImportError:
    import robust_mpc_dhp as RubustMpc
import math

BITRATE_LEVELS = 3
MPC_FUTURE_CHUNK_COUNT = 5     # MPC 
PAST_BW_LEN = 5
TAU = 290.0  # ms
PLAYER_NUM = 5  
PROLOAD_SIZE = 800000.0   # B
VIDEO_BIT_RATE = [750,1200,1850]  # Kbps
Buffer_max=2
# user retention threshold
RETENTION_THRESHOLD = 0.65
# fixed preload chunk num
PRELOAD_CHUNK_NUM = 3
class Algorithm:
    def __init__(self):
        # fill your self params
        self.buffer_size = 0
        self.past_bandwidth = []
        self.past_bandwidth_ests = []
        self.past_errors = []
        self.sleep_time = 0
        self.rebufferment = 0

    # Intial
    def Initialize(self):
        # Initialize your session or something
        # past bandwidth record
        self.past_bandwidth = np.zeros(PAST_BW_LEN)

    def estimate_bw(self, P):
        # first get harmonic mean of last 5 bandwidths
        past_bandwidth = self.past_bandwidth[:]
        while past_bandwidth[0] == 0.0:
            past_bandwidth = past_bandwidth[1:]
        bandwidth_sum = 0
        bandwidth_five = 0
        for past_val in past_bandwidth:
            bandwidth_sum += (1/float(past_val))
            bandwidth_five += float(past_val)
        bandwith_average = bandwidth_five/len(past_bandwidth)
        return bandwith_average

    # Define your algorithm
    def run(self, delay, rebuf, video_size, end_of_video, play_video_id, Players, first_step):
        DEFAULT_QUALITY = 0
        self.rebufferment += rebuf
        if end_of_video==True:
            #print("all_rebuf=",self.rebufferment)
            self.rebufferment=0
        #print("rebufferment",self.rebufferment)
        #print("delay=",delay)
        if first_step:   # 第一步没有任何信息
            self.sleep_time = 0
            return 0, 0, self.sleep_time

        # download a chunk, record the bitrate and update the network 
        if self.sleep_time == 0:
            self.past_bandwidth = np.roll(self.past_bandwidth, -1)
            self.past_bandwidth[-1] = (float(video_size)/1000000.0) /(float(delay) / 1000.0)  # MB / s
        
        P = []
        all_future_chunks_size = []
        future_chunks_highest_size = []
        for i in range(min(len(Players), PLAYER_NUM)):
            if Players[i].get_remain_video_num() == 0:      # download over
                P.append(0)
                all_future_chunks_size.append([0])
                future_chunks_highest_size.append([0])
                continue
            
            P.append(min(MPC_FUTURE_CHUNK_COUNT, Players[i].get_remain_video_num()))
            all_future_chunks_size.append(Players[i].get_undownloaded_video_size(P[-1]))
            future_chunks_highest_size.append(all_future_chunks_size[-1][BITRATE_LEVELS-1])

        download_video_id = -1

        differ = float(Players[0].get_chunk_counter() - (Players[0].get_play_chunk()))
        _, user_retent_rate = Players[0].get_user_model()
        p = float(user_retent_rate[Players[0].get_chunk_counter()])
        s = max( Players[0].get_chunk_counter()/( Players[0].get_chunk_counter()+ Players[0].get_remain_video_num()),0.5)

        download_bitrate = Players[0].get_downloaded_bitrate()
        last_quality = 0
        if len(download_bitrate) > 0:
            last_quality = download_bitrate[-1]
        m = float(1000 * video_size / (VIDEO_BIT_RATE[last_quality] * 1000000 / 8))
        # print(m)
        x = (math.exp(p)) * (1 + rebuf / 1000 - self.sleep_time / 1000 + m / 1000)
        # * ( math.exp(1/b))
        y = 1 + delay / 1000
        # z = (math.exp(-s)) *(1 + rebuf/1000 - self.sleep_time/1000 + m/1000)
        Buffermax = max(x, y)


        if Players[0].get_remain_video_num() > 0 and differ <= Buffermax:
            # downloading of the current playing video hasn't finished yet
            download_video_id = play_video_id
        else:
            # preload videos in PLAYER_NUM one by one
            for seq in range(1, min(len(Players), PLAYER_NUM)):
                start_chunk = int(Players[seq].get_play_chunk())
                end_chunk = int(Players[seq].get_chunk_sum())
                _, user_retent_rate = Players[seq].get_user_model()
                cond_p = float(user_retent_rate[Players[seq].get_chunk_counter()]) / float(
                    user_retent_rate[start_chunk])
                max_p = -100
                yuzhi = 1
                for i in range(1, end_chunk):
                    p_cha = (float(user_retent_rate[i - 1]) - float(user_retent_rate[i])) / float(
                        user_retent_rate[i - 1])
                    if p_cha > max_p:
                        max_p = p_cha
                        yuzhi = float(user_retent_rate[i])
                # print("yuzhi=", yuzhi)

                if Players[seq].get_chunk_counter() < Buffermax and Players[seq].get_remain_video_num() > 0:
                    # Buffermax = max(Buffermax, 2)
                # if Players[seq].get_remain_video_num() > 0:
                    if cond_p > yuzhi:
                        download_video_id = play_video_id + seq
                        break

        if download_video_id == -1:  # no need to download
            # print('========'+str(self.sleep_time))
            #Players[play_video_id].video_download(1000)
            # self.sleep_time = max(0, max(Players[0].get_buffer_size() - 1000, 0) + 1000 - Buffermax * 1000) + 1
            self.sleep_time = delay
            bit_rate = 0
            download_video_id = play_video_id
        else:
            download_video_seq = download_video_id - play_video_id
            # update past_errors and past_bandwidth_ests
            buffer_size = Players[download_video_seq].get_buffer_size()  # ms
            buffer_play = Players[0].get_buffer_size()# ms
            self.sleep_time = 0.0
            # print("no_save:::", buffer_size)
            video_chunk_remain = Players[download_video_seq].get_remain_video_num()
            chunk_sum = Players[download_video_seq].get_chunk_sum()
            download_chunk_bitrate = Players[download_video_seq].get_downloaded_bitrate()
            last_quality = DEFAULT_QUALITY
            if len(download_chunk_bitrate) > 0:
                last_quality = download_chunk_bitrate[-1]
            # print("choosing bitrate for: ", download_video_id, ", chunk: ", Players[download_video_seq].get_chunk_counter())
            # print("past_bandwidths:", self.past_bandwidth[-5:], "past_ests:", self.past_bandwidth_ests[-5:])
            maxBuffer = Buffermax
            bit_rate = RubustMpc.mpc(self.past_bandwidth, self.past_bandwidth_ests,
                    self.past_errors, all_future_chunks_size[download_video_seq],
                    P[download_video_seq], buffer_size, chunk_sum, video_chunk_remain,
                    last_quality,rebuf,download_video_id,play_video_id,maxBuffer,buffer_play,video_size)
            #print("id=",download_video_id,"chunk=",Players[download_video_id - play_video_id].get_chunk_counter() + 1,"bitrate=",bit_rate)

        return download_video_id, bit_rate, self.sleep_time
