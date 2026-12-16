# import numpy as np
# import fixed_env as env
# import load_trace
# import matplotlib.pyplot as plt
import itertools
import math
try:
    from .video_player import VIDEO_CHUNCK_LEN
    from . import controller
except ImportError:
    from video_player import VIDEO_CHUNCK_LEN
    import controller
import numpy as np
import copy

VIDEO_BIT_RATE = [750, 1200, 1850]  # Kbps
BITS_IN_BYTE = 8
REBUF_PENALTY = 1.85  # 1 sec rebuffering -> 3 Mbps
SMOOTH_PENALTY = 1
theta = 0.5
MILLISECONDS_IN_SECOND = 1000.0
VIDEO_CHUNCK_LEN = 1000.0
PLAYER_NUM = 5


# Update retention possibility[Players]
# input:用户从视频seq的第mc(current_chunk)个chunk观看到第m(end_chunk)个视频
def get_retention_possibility(Players, seq, current_chunk, end_chunk):
    _, user_retent_rate = Players[seq].get_user_model()
    if end_chunk > current_chunk:  # m>mc
        if current_chunk >= len(user_retent_rate) - 1:
            current_chunk = -2
        if end_chunk >= len(user_retent_rate) - 1:
            end_chunk = -2
        cond_p = float(user_retent_rate[end_chunk]) / float(
            user_retent_rate[current_chunk])
    else:
        cond_p = 1
    return cond_p

# Update retention possibility[Players]
# input:用户从视频seq的第mc(current_chunk)个chunk观看到第m(end_chunk)个视频
def virtual_get_retention_possibility(Virtual_Players, seq, current_chunk, end_chunk):
    user_retent_rate = Virtual_Players['user_retent_rate'][seq]
    if end_chunk > current_chunk:  # m>mc
        if current_chunk >= len(user_retent_rate) - 1:
            current_chunk = -2
        if end_chunk >= len(user_retent_rate) - 1:
            end_chunk = -2
        cond_p = float(user_retent_rate[end_chunk]) / float(
            user_retent_rate[current_chunk])
    else:
        cond_p = 1
    return cond_p


def play_videos(Virtual_Players, download_time, seq):
    # the timeline of the current video before this play step
    Virtual_Players['play_timeline'][0] += np.minimum(Virtual_Players['buffer_size'][0],
                                                      download_time)  # play_chunk_conuter
    Virtual_Players['buffer_size'][0] = np.maximum(Virtual_Players['buffer_size'][0] - download_time, 0.0)
    Virtual_Players['buffer_size'][seq] = Virtual_Players['buffer_size'][seq] + download_time
    return Virtual_Players

def get_play_chunk(Virtual_Players,seq):

    return Virtual_Players['play_timeline'][seq] / VIDEO_CHUNCK_LEN


def bitrate_adaptor(past_bandwidth, past_bandwidth_ests, past_errors, all_future_chunks_size, P, buffer_size, chunk_sum,
                    video_chunk_remain, last_quality, seq, play_video_id, Players):
    # print("MPC:::", buffer_size, "\n")

    CHUNK_COMBO_OPTIONS = []

    # make chunk combination options
    for combo in itertools.product([0, 1, 2], repeat=P):  # 3种码率，P为表示chunk，3^P
        CHUNK_COMBO_OPTIONS.append(combo)

    # ================== MPC =========================
    # shouldn't change the value of past_bandwidth_ests and past_errors in MPC
    copy_past_bandwidth_ests = past_bandwidth_ests
    # print("past bandwidth ests: ", copy_past_bandwidth_ests)
    copy_past_errors = past_errors
    # print("past_errs: ", copy_past_errors)

    # defualt assumes that this is the first request so error is 0 since we have never predicted bandwidth
    curr_error = 0
    if (len(copy_past_bandwidth_ests) > 0):
        curr_error = abs(copy_past_bandwidth_ests[-1] - past_bandwidth[-1]) / float(past_bandwidth[-1])
    copy_past_errors.append(curr_error)

    # pick bitrate according to MPC
    # first get harmonic mean of last 5 bandwidths
    past_bandwidths = past_bandwidth[-5:]
    while past_bandwidths[0] == 0.0:
        past_bandwidths = past_bandwidths[1:]
    # if ( len(state) < 5 ):
    #    past_bandwidths = state[3,-len(state):]
    # else:
    #    past_bandwidths = state[3,-5:]
    bandwidth_sum = 0
    for past_val in past_bandwidths:
        bandwidth_sum += (1 / float(past_val))
    harmonic_bandwidth = 1.0 / (bandwidth_sum / len(past_bandwidths))
    # print("harmonic_bandwidth:", harmonic_bandwidth)

    # future bandwidth prediction
    # divide by 1 + max of last 5 (or up to 5) errors
    max_error = 0
    error_pos = -5
    if (len(copy_past_errors) < 5):
        error_pos = -len(copy_past_errors)
    max_error = float(max(copy_past_errors[error_pos:]))
    future_bandwidth = harmonic_bandwidth / (1 + max_error)  # robustMPC here
    # print("future_bd:", future_bandwidth)
    copy_past_bandwidth_ests.append(harmonic_bandwidth)

    # future chunks length (try 4 if that many remaining)
    # last_index = int(chunk_sum - video_chunk_remain)

    # if ( chunk_sum - last_index < 5 ):
    # future_chunk_length = chunk_sum - last_index

    # all possible combinations of 5 chunk bitrates (9^5 options)
    # iterate over list and for each, compute reward and store max reward combination
    # record max_reward,Q,R,S,C
    max_reward = float('-inf')
    best_combo = ()
    start_buffer = buffer_size
    max_reward_Quality = 0.0  # Mbps
    max_reward_Rebuffer = 0.0  # s
    max_reward_Smooth = 0.0  # Mbps
    max_reward_cost = 0.0  # Mbps
    # print("start_buffer:", start_buffer)

    # start = time.time()
    for combo in CHUNK_COMBO_OPTIONS:  # 每一种都是chunk的排列组合，3^5
        # 每次chunk，维护一个虚拟Players
        Virtual_Players = {'play_timeline': [0 for i in range(len(Players))],
                           'buffer_size': [0 for i in range(len(Players))],
                           'user_time': [0 for i in range(len(Players))],
                           'user_retent_rate': [0 for i in range(len(Players))]}
        for k in range(0, len(Players)):
            Virtual_Players['play_timeline'][k] = copy.copy(Players[k].play_timeline)
            Virtual_Players['buffer_size'][k] = copy.copy(Players[k].buffer_size)
            Virtual_Players['user_time'][k] = copy.copy(Players[k].user_time)
            Virtual_Players['user_retent_rate'][k] = copy.copy(Players[k].user_retent_rate)

        # combo = full_combo[0:future_chunk_length]
        # calculate total rebuffer time for this combination (start with start_buffer and subtract
        # each download time and add 2 seconds in that order)
        curr_rebuffer_time_j = 0  # 在视频i,rebuffer_j的卡顿时间
        curr_rebuffer_time = 0  # rebuffer_i
        # curr_buffer = start_buffer  # ms
        bitrate_sum = 0
        smoothness_diffs = 0
        waste_bandwidth_cost = 0
        # last_quality = int( bit_rate )
        # print(combo)
        for position in range(0, len(combo)):  # (0,5),表示chunk大小
            chunk_quality = combo[position]
            # print(len(all_future_chunks_size[0]))
            # print(chunk_quality)
            # print(position)
            # index = last_index + position + 1 # e.g., if last chunk is 3, then first iter is 3+0+1=4
            # download_time;this is MB/MB/s --> seconds--->ms
            download_time = MILLISECONDS_IN_SECOND * (all_future_chunks_size[chunk_quality][position] / 1000000.) / (
                future_bandwidth)
            k = math.ceil(download_time / VIDEO_CHUNCK_LEN)
            # play videos
            Virtual_Players = play_videos(Virtual_Players, download_time, seq)
            # print("download time:", MILLISECONDS_IN_SECOND, "*",  (all_future_chunks_size[chunk_quality][position]/1000000.), "/", future_bandwidth)

            # calculate rebuffer
            cond_p_j_zk_list = [0 for i in range(min(len(Players), PLAYER_NUM))]
            for count in range(min(len(Players), PLAYER_NUM)):
                if count == 0:
                    # 当前视频i观看进度第mc个chunk
                    current_chunk = int(get_play_chunk(Virtual_Players,count))
                    cond_p_j_zk_list[0] = get_retention_possibility(Players, 0, current_chunk,
                                                                    current_chunk + k)
                else:
                    cond_p_j_zk_list[count] = get_retention_possibility(Players, count, 0, k)

            for count in range(min(len(Players), PLAYER_NUM)):
                # count对应的player就是play_video_id，j=ic
                curr_buffer_j = Virtual_Players['buffer_size'][count]  # bj
                inter_vari = max(download_time - curr_buffer_j, 0)
                if count == 0:
                    cond_p_j_zk = cond_p_j_zk_list[0]
                    cond_p_ic_j = 1
                else:  # j>ic
                    cond_p_j_zk = cond_p_j_zk_list[count]
                    c = 1.0
                    for a in range(0, count):
                        b = 1 - cond_p_j_zk_list[a]
                        c *= b
                    cond_p_ic_j = c
                curr_rebuffer_time_j = cond_p_j_zk * inter_vari  ## rebuffer,ms
                curr_rebuffer_time += cond_p_ic_j * curr_rebuffer_time_j

            current_chunk_mpc = int(get_play_chunk(Virtual_Players,seq))
            cond_p = virtual_get_retention_possibility(Virtual_Players, seq, current_chunk_mpc, current_chunk_mpc + position)
            bitrate_sum += cond_p * VIDEO_BIT_RATE[chunk_quality]  # bitrate_sum,cond_p得改
            smoothness_diffs += cond_p * abs(VIDEO_BIT_RATE[chunk_quality] - VIDEO_BIT_RATE[last_quality])  # smooth
            waste_bandwidth_cost += all_future_chunks_size[chunk_quality][position]
            # bitrate_sum += BITRATE_REWARD[chunk_quality]
            # smoothness_diffs += abs(BITRATE_REWARD[chunk_quality] - BITRATE_REWARD[last_quality])
            last_quality = chunk_quality
        # compute reward for this combination (one reward per 5-chunk combo)
        # bitrates are in Mbits/s, rebuffer in seconds, and smoothness_diffs in Mbits/s

        # calculate reward
        reward = (bitrate_sum / 1000.) - (REBUF_PENALTY * curr_rebuffer_time / 1000.) - (smoothness_diffs / 1000.) - (
                theta * waste_bandwidth_cost * 8 / 1000000.)
        # reward = bitrate_sum - (8*curr_rebuffer_time) - (smoothness_diffs)
        if (reward >= max_reward):
            if (best_combo != ()) and best_combo[0] < combo[0]:
                best_combo = combo
            else:
                best_combo = combo
            max_reward = reward
            max_reward_Quality = bitrate_sum / 1000.  # Mbps
            max_reward_Rebuffer = REBUF_PENALTY * curr_rebuffer_time / 1000.  # s
            max_reward_Smooth = smoothness_diffs / 1000.  # Mbps
            max_reward_cost = theta * waste_bandwidth_cost * 8 / 1000000.  # Mbps

            # send data to html side (first chunk of best combo)
            send_data = 0  # no combo had reward better than -1000000 (ERROR) so send 0
            if (best_combo != ()):  # some combo was good
                send_data = best_combo[0]

    bit_rate = send_data
    return bit_rate, max_reward, max_reward_Quality, max_reward_Rebuffer, max_reward_Smooth, max_reward_cost

