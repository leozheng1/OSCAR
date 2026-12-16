# multi-video play
import numpy as np
import math
import os
import logging
from pathlib import Path
BITRATE_LEVELS = 3
VIDEO_BIT_RATE = [750,1200,1850]  # Kbps
VIDEO_CHUNCK_LEN = 1000.0
MILLISECONDS_IN_SECOND = 1000.0
_DATA_ROOT = Path(__file__).resolve().parents[1] / 'data'
VIDEO_SIZE_FILE = str(_DATA_ROOT / 'short_video_size') + os.sep
VIDEO_SIZE_SCALE = 1.0  # chunk size
USER_RET = str(_DATA_ROOT / 'user_ret') + os.sep

DISTINCT_VIDEO_NUM = 7

class Player:
    # initialize each new video and player buffer
    def __init__(self, video_num):  
        # initialize each new video
        self.video_size = {}  # in bytes
        videos = []
        for root, dirs, files in os.walk(VIDEO_SIZE_FILE):
            videos = dirs
            videos.sort()
            break
        video_name = videos[video_num%DISTINCT_VIDEO_NUM]
        for bitrate in range(BITRATE_LEVELS):
            self.video_size[bitrate] = []
            file_name = VIDEO_SIZE_FILE + video_name + '/video_size_' + str(bitrate)
            with open(file_name) as f:
                for line in f:
                    self.video_size[bitrate].append(int(line.split()[0])/VIDEO_SIZE_SCALE)
        
        # num and len of the video, all chunks are counted instead of -1 chunk
        self.chunk_num = len(self.video_size[0])
        self.video_len = self.chunk_num * VIDEO_CHUNCK_LEN  # ms
        
        # download chunk counter
        self.video_chunk_counter = 0
        self.video_chunk_remain = self.chunk_num - self.video_chunk_counter
        
        self.download_chunk_bitrate = []
        
        # play chunk counter
        self.video_play_counter = 0
        
        # play timeline of this video
        self.play_timeline = 0.0
        
        # initialize the buffer
        self.buffer_size = 0  # ms
        
        # initialize preload size
        self.preload_size = 0 # B

        # initialize corresponding user watch time
        self.user_time = []  # user_model which players have access to!!
        self.user_retent_rate = []
        with open(USER_RET + video_name) as file:
            for line in file:
                self.user_time.append(float(line.split()[0]) * MILLISECONDS_IN_SECOND)
                self.user_retent_rate.append(line.split()[1])

    def get_user_model(self):
        return self.user_time, self.user_retent_rate
    
    def get_video_len(self):
        return self.video_len

    def get_video_size(self, quality):
        if self.video_chunk_counter >= self.chunk_num:
            # Return None or a specific value to indicate out-of-range
            return None
        video_chunk_size = self.video_size[quality][self.video_chunk_counter]
        return video_chunk_size

    def get_video_quality(self, chunk_id):
        if chunk_id >= len(self.download_chunk_bitrate):
            return -1  # means no video downloaded
        return self.download_chunk_bitrate[chunk_id]

    # get size of all preloaded chunks
    def get_preload_size(self):
        return self.preload_size
    
    def get_undownloaded_video_size(self, P):  # the undownloaded video size
        chunk_playing = self.get_chunk_counter()
        future_videosize = []
        for i in range(BITRATE_LEVELS):
            size_in_level = []
            for k in range(P):
                size_in_level.append(self.video_size[i][int(chunk_playing+k)])
            future_videosize.append(size_in_level)
        return future_videosize

    def get_future_video_size(self, P):  # the unplayed video size
        interval = 1
        chunk_playing = self.get_play_chunk()
        if chunk_playing % 1 == 0:  # Check whether it is an integer
            interval = 0

        future_videosize = []
        for i in range(BITRATE_LEVELS):
            size_in_level = []
            for k in range(P):
                size_in_level.append(self.video_size[i][int(chunk_playing + interval + k)])
            future_videosize.append(size_in_level)
        return future_videosize
    def get_weighted_future_video_size(self):  
        WEIGHTS = [0.7, 0.2, 0.1]
        future_video_sizes = []
        
        # 获取当前正在播放的视频块的索引
        chunk_playing = int(self.get_play_chunk())
        
        # 遍历每个比特率
        for bitrate in range(BITRATE_LEVELS):
            weighted_size = 0
            # 计算加权大小
            for i in range(3):
                # 如果当前块加上未来的索引超出了视频大小数组的长度，
                # 我们假设超出的部分大小与最后一个块相同
                next_chunk_index = min(chunk_playing + i, self.chunk_num - 1)
                weighted_size += self.video_size[bitrate][next_chunk_index] * WEIGHTS[i]
            future_video_sizes.append(weighted_size)
        
        return future_video_sizes
    def get_weighted_future_video_size1(self):  
        WEIGHTS = [0.7, 0.2, 0.1]
        future_video_sizes = []

        # 修改这里：从当前播放的视频块索引改为上一个下载的视频块索引
        chunk_downloaded = self.get_chunk_counter() - 1 # 获取最后一个下载的块的索引
    
        # 遍历每个比特率
        for bitrate in range(BITRATE_LEVELS):
            weighted_size = 0
            # 计算加权大小
            for i in range(3):
                # 如果当前块加上未来的索引超出了视频大小数组的长度，
                # 我们假设超出的部分大小与最后一个块相同
                next_chunk_index = min(chunk_downloaded + i, self.chunk_num - 1)
                weighted_size += self.video_size[bitrate][next_chunk_index] * WEIGHTS[i]
            future_video_sizes.append(weighted_size)
    
        return future_video_sizes
    def get_weighted_future_video_size2(self, future_chunks, current_bitrate):
        """
        获取下一个待下载块的各个比特率版本的平均大小。
    
        参数:
            future_chunks: 未来的块数 (通常为 1，表示下一个块)
            current_bitrate: 当前的比特率 (不直接使用，用于保持接口一致性)

        返回:
            平均视频块大小 (单位：字节)
        """
        # 获取下一个待下载视频块的各个比特率版本的大小
        chunk_sizes = []
    
        for bitrate in range(len(VIDEO_BIT_RATE)):
            size = self.get_video_size(bitrate)  # 获取某个比特率版本的视频块大小
            if size is not None:
                chunk_sizes.append(size)
    
        if len(chunk_sizes) == 0:
            return 0  # 如果没有块大小信息，则返回 0

        # 计算平均块大小
        average_size = sum(chunk_sizes) / len(chunk_sizes)
    
        return average_size

    def get_play_chunk(self):
        return self.play_timeline / VIDEO_CHUNCK_LEN
    
    def get_remain_video_num(self):
        self.video_chunk_remain = self.chunk_num - self.video_chunk_counter
        return self.video_chunk_remain
    
    def get_chunk_sum(self):
        return self.chunk_num

    def get_chunk_counter(self):
        return self.video_chunk_counter

    def get_buffer_size(self):
        return self.buffer_size
    
    def record_download_bitrate(self, bit_rate):
        if bit_rate < 0 or bit_rate >= BITRATE_LEVELS:
            raise ValueError(f"Invalid bitrate level: {bit_rate}")
    
        # 如果 video_chunk_counter 超出范围，直接跳过
        if self.video_chunk_counter >= len(self.video_size[bit_rate]):
            logging.warning(f"Skipping chunk {self.video_chunk_counter} for bitrate {bit_rate}: out of range")
            return  # 直接跳过这个块
    
        # 正常记录下载的比特率和预加载大小
        self.download_chunk_bitrate.append(bit_rate)
        self.preload_size += self.video_size[bit_rate][self.video_chunk_counter]
    
    def get_downloaded_bitrate(self):
        return self.download_chunk_bitrate
    
    def bandwidth_waste(self, user_ret):
        download_len = len(self.download_chunk_bitrate)
        waste_start_chunk = math.ceil(user_ret.get_ret_duration() / VIDEO_CHUNCK_LEN)
        sum_waste_each_video = 0
        for i in range(waste_start_chunk, download_len):
            download_bitrate = self.download_chunk_bitrate[i]
            download_size = self.video_size[download_bitrate][i]
            sum_waste_each_video += download_size
        return sum_waste_each_video
            
    # download the video, buffer increase.
    def video_download(self, download_len):  # ms
        if self.video_chunk_counter < self.chunk_num:
            self.buffer_size += download_len
            self.video_chunk_counter += 1
            end_of_video = self.video_chunk_counter >= self.chunk_num
            return end_of_video
        else:
        # Handle end of video, e.g., loop or stop downloading
            return True  # Indicating end of video

    # play the video, buffer decrease. Return the remaining buffer, negative number means rebuf
    def video_play(self, play_time):  # ms
        buffer = self.buffer_size - play_time
        self.play_timeline += np.minimum(self.buffer_size, play_time)   # rebuffering time is not included in timeline
        self.buffer_size = np.maximum(self.buffer_size - play_time, 0.0)
        # print(self.buffer_size, play_time, "play_timeline", self.play_timeline)
        return self.play_timeline, buffer


