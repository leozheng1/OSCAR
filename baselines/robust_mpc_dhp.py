# import numpy as np
# import fixed_env as env
# import load_trace
# import matplotlib.pyplot as plt
import itertools
# from video_player import VIDEO_CHUNCK_LEN
import math

VIDEO_BIT_RATE = [750,1200,1850]  # Kbps
BITS_IN_BYTE = 8
REBUF_PENALTY = 1.85  # 1 sec rebuffering -> 3 Mbps
SMOOTH_PENALTY = 1
MILLISECONDS_IN_SECOND = 1000.0
VIDEO_CHUNCK_LEN = 1000


###########################################
def mpc(past_bandwidth, past_bandwidth_ests, past_errors, all_future_chunks_size, P, buffer_size, chunk_sum, video_chunk_remain, last_quality,rebuf,download_video_id,play_video_id,maxBuffer,buffer_play,video_size):
    # print("MPC:::", buffer_size, "\n")
    #print ("rebuf",rebufferment)
    CHUNK_COMBO_OPTIONS = []

    # make chunk combination options制作块选择组
    for combo in itertools.product([0,1,2], repeat=P):#repeat 是关键字参数，指重复生成序列的次数
        CHUNK_COMBO_OPTIONS.append(combo)#产生未来P个块的所有比特率选择组合，例(2, 1, 1, 0, 0)，每个元素是一个元组，共有3^^P个

    # ================== MPC =========================
    # shouldn't change the value of past_bandwidth_ests and past_errors in MPC
    copy_past_bandwidth_ests = past_bandwidth_ests#过去的带宽估计
    past_bandwidths = past_bandwidth[-5:]
    bandwidth_sum = 0
    while past_bandwidths[0] == 0.0:
        past_bandwidths = past_bandwidths[1:]
    for past_val in past_bandwidths:
        bandwidth_sum += (1/float(past_val))
    #print("bandwith_average=",bandwith_average)
    harmonic_bandwidth = 1.0/(bandwidth_sum/len(past_bandwidths))#调和平均带宽
    copy_past_bandwidth_ests.append(harmonic_bandwidth)#？？？？？，将调和平均带宽加入到过去带宽的预测值中
    max_reward = float('-inf')
    max_score = float('-inf')
    best_combo = ()
    start_buffer = buffer_size
    for combo in CHUNK_COMBO_OPTIONS:
        curr_rebuffer_time = rebuf
        curr_buffer = start_buffer  # ms
        bitrate_sum = last_quality
        smoothness_diffs = 0
        usage = video_size
        score = -10000000
        bufferset = rebuf
        bandwidth_sum = 0
        bandwidth_five = 0
        bandwidth_fangcha = 0
        bandwidth_biaozhuncha = 0

        for past_val in past_bandwidths:
            bandwidth_five += float(past_val)
        bandwith_average = bandwidth_five/len(past_bandwidths)
        #print("bandwith_average=",bandwith_average)
        for past_val in past_bandwidths:
            bandwidth_fangcha += (float(past_val)-bandwith_average)**2
        bandwidth_fangcha = bandwidth_fangcha/len(past_bandwidths)
        bandwidth_biaozhuncha = bandwidth_fangcha ** 0.5
        #print("bandwidth:", bandwidth_fangcha)
        p = bandwidth_biaozhuncha
        future_bandwidth = harmonic_bandwidth/(1 + p)
        level = bandwith_average /0.1
        rou = bandwith_average + (1 + bandwith_average- bandwith_average)* buffer_size/(maxBuffer*1000)
        future_bandwidth = rou * future_bandwidth
        for position in range(0, len(combo)):
            chunk_quality = combo[position]
            download_time = MILLISECONDS_IN_SECOND * (all_future_chunks_size[chunk_quality][position]/1000000.)/(future_bandwidth) # this is MB/MB/s --> seconds
            if ( curr_buffer < download_time ):
                curr_rebuffer_time += (download_time - curr_buffer)
                curr_buffer = 0
            else:
                curr_buffer -= download_time
            curr_buffer += VIDEO_CHUNCK_LEN

            bitrate_sum += VIDEO_BIT_RATE[chunk_quality]#记录范围内的比特率总和
            smoothness_diffs += abs(VIDEO_BIT_RATE[chunk_quality] - VIDEO_BIT_RATE[last_quality])#记录比特率切换的绝对值，其中这个last_quality是一个输入
            usage += all_future_chunks_size[chunk_quality][position]
            last_quality = chunk_quality
        a = 1/(1+math.exp(-level))
        b = 5/level
        c =  math.exp(-level)
        # d = math.log(1/max((level-1),1) , 2) +0.7
        d = math.exp(-((level-1.3)**2))
        d = max(d,0)
        d = min(d, 1)



        # print("level", level,  "a=",a,   "b=",b , "c=",c ,  "d=",d)
        reward = a*(bitrate_sum/1000.) - b*(smoothness_diffs/1000.) - c*curr_rebuffer_time/1000.   #1*bufferset/1000.
        score = reward - d*usage*8/1000000

        # d = max(math.sin((1 / 53) * 45 * (1 / level)) * 2 - 0.3, 0)

        if score > max_score :
            best_combo = combo
            max_score = score
        if ( best_combo != () ): # some combo was good- 1.85*curr_rebuffer_time/1000.
            send_data = best_combo[0]
    bit_rate = send_data#输出比特率选择
    return bit_rate



