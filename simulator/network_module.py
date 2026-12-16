# shared by all players
MILLISECONDS_IN_SECOND = 1000.0
PACKET_PAYLOAD_PORTION = 0.95
LINK_RTT = 80  # millisec
PACKET_SIZE = 1500  # bytes
B_IN_MB = 1000000.0
BITS_IN_BYTE = 8.0

class Network:
    def __init__(self, cooked_time, cooked_bw):
        assert len(cooked_time) == len(cooked_bw)
        
        self.cooked_time = cooked_time
        self.cooked_bw = cooked_bw
        
        # self.mahimahi_start_ptr = 1
        self.mahimahi_ptr = 1
        self.last_mahimahi_time = self.cooked_time[self.mahimahi_ptr - 1]
        self.throughputs = []  # 新增属性，用于记录每个视频块的吞吐量

    # calculate the download time of a certain block
    def network_simu(self,video_chunk_size):
        if video_chunk_size is None:
            video_chunk_size = 0
        delay = 0.0  # in ms
        video_chunk_counter_sent = 0  # in bytes

        while True:  # download video chunk over mahimahi
            bw_mbps = max(float(self.cooked_bw[self.mahimahi_ptr]), 0.05)
            throughput = bw_mbps * B_IN_MB / BITS_IN_BYTE  # B/s
            duration = self.cooked_time[self.mahimahi_ptr] - self.last_mahimahi_time  # s
            if duration <= 0.0:
                duration = 0.1

            packet_payload = throughput * duration * PACKET_PAYLOAD_PORTION  # B

            if video_chunk_counter_sent + packet_payload >= video_chunk_size:  # B
                fractional_time = (video_chunk_size - video_chunk_counter_sent) / \
                                  throughput / PACKET_PAYLOAD_PORTION
                delay += max(0.0, fractional_time)    # s
                self.last_mahimahi_time += max(0.0, fractional_time)  # s
                break

            video_chunk_counter_sent += packet_payload  # B
            delay += duration  # s
            self.last_mahimahi_time = self.cooked_time[self.mahimahi_ptr]
            self.mahimahi_ptr += 1

            if self.mahimahi_ptr >= len(self.cooked_bw):
                self.mahimahi_ptr = 1 if len(self.cooked_bw) > 1 else 0
                self.last_mahimahi_time = self.cooked_time[0]

        delay *= MILLISECONDS_IN_SECOND
        delay += LINK_RTT
        effective_delay = max(0.0001, delay)  # 确保有效延迟至少为 0.1ms，避免除以 0
        current_throughput = (video_chunk_size * BITS_IN_BYTE) / effective_delay * MILLISECONDS_IN_SECOND / B_IN_MB  # Mbps
        self.throughputs.append(current_throughput)  # 记录吞吐量
        # print("delay: ", delay)

        return delay  # ms
    def get_recent_throughputs(self, num_blocks=5):
        """
        获取过去num_blocks个视频块的吞吐量。

        :param num_blocks: 要获取的视频块数量
        :return: 一个列表，包含过去num_blocks个视频块的吞吐量
        """
        return self.throughputs[-num_blocks:]
